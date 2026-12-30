import hashlib
import json
import math
import os
import platform
import re
import socket
import ssl
import tempfile
from collections.abc import Awaitable, Callable
from contextlib import nullcontext
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version
from pathlib import Path
from time import perf_counter
from typing import Any, Literal

import anyio
import httpx
import openai
from litellm.exceptions import APIError as LiteLLMAPIError
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from corral.report.logging import logger

# The OpenHands SDK ships as the optional `corral[openhands]` extra, which is
# gated to Python >= 3.12. Wrap the import so an environment without the extra
# gets an actionable install hint instead of a bare ModuleNotFoundError deep in
# the import chain.
try:
    from openhands.sdk import (
        LLM,
        Agent,
        AgentContext,
        LLMConvertibleEvent,
        LocalConversation,
        RegistryEvent,
    )
    from openhands.sdk.agent import base as sdk_agent_base
    from openhands.sdk.conversation.state import ConversationExecutionStatus
    from openhands.sdk.event import (
        ActionEvent,
        MessageEvent,
        ObservationEvent,
        SystemPromptEvent,
    )
    from openhands.sdk.event.conversation_error import ConversationErrorEvent
    from openhands.sdk.llm.exceptions import LLMNoResponseError
    from openhands.sdk.mcp import MCPServer
    from openhands.sdk.mcp.client import MCPClient
    from openhands.sdk.mcp.config import to_fastmcp_mcp_config
    from openhands.sdk.mcp.exceptions import MCPError
    from openhands.sdk.mcp.tool import MCP_TOOL_TIMEOUT_SECONDS, MCPToolExecutor
    from openhands.sdk.mcp.utils import _connect_and_list_tools, log_handler
    from openhands.sdk.tool.builtins import BUILT_IN_TOOLS, FinishAction
    from openhands.tools.preset.default import get_default_tools
except ModuleNotFoundError as exc:  # pragma: no cover - exercised via extras
    raise ModuleNotFoundError(
        "OpenHandsAgent requires the OpenHands SDK and native tools package, "
        "which ship as the optional 'openhands' extra (Python >= 3.12 only). "
        "Install them with "
        "`pip install 'corral[openhands]'`."
    ) from exc
from pydantic import SecretStr

from corral.agents._mcp_timeout import (
    DEFAULT_TOOL_TIMEOUT_S as _DEFAULT_TOOL_TIMEOUT_S,
)
from corral.agents._mcp_timeout import mcp_timeout_prompt
from corral.agents._transcript import StreamingTranscript
from corral.agents.base_agent import BaseAgent, prompt_with_state_history
from corral.agents.schema import (
    SURRENDER_INSTRUCTIONS,
    SURRENDER_SENTINEL,
    AgentOutcome,
    AgentUsage,
)
from corral.agents.session import AgentSession, AgentSessionCapabilities
from corral.agents.usage import usage_field
from corral.agents.utils import (
    ACCOUNT_QUOTA_EXHAUSTED_KEYWORDS,
    RETRYABLE_STATUS_CODES,
    STOP_BENCHMARK_EXCEPTIONS,
    LiteLLMMessage,
    _should_retry,
)

# Name under which the corral MCP server is registered with the OpenHands
# harness (the `mcp_config` table key).
_MCP_SERVER_NAME = "corral"

# Derive the SDK-owned core defaults rather than maintaining a parallel list.
# The environment-acting defaults (terminal/editor/task tracker/browser) come
# from `openhands.tools.preset.default.get_default_tools()` at agent build time.
_INCLUDED_DEFAULT_TOOLS = [tool.__name__ for tool in BUILT_IN_TOOLS]

_OPENHANDS_DEFAULT_EXECUTOR_TIMEOUT_S = float(MCP_TOOL_TIMEOUT_SECONDS)


# LiteLLM maps several provider failures (OpenRouter 500/502/52x, 402, 403, and
# connection failures) to its generic `APIError`, which the SDK never retries.
# The outer status cannot be trusted on its own: LiteLLM assigns 500 to any
# failure that had no HTTP status, including local programming errors. The real
# failure is kept on the implicit exception chain, so it decides instead.
_MAX_ERROR_CHAIN_DEPTH = 16
_PROVIDER_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9 ._-]{0,63}")
# Transport failures after which the same request can succeed: timeouts,
# refused or dropped connections. Other transport errors (unsupported
# protocol, proxy, local protocol misuse) are configuration or client errors.
_TRANSIENT_TRANSPORT_ERRORS = (
    httpx.TimeoutException,
    httpx.ConnectError,
    httpx.ReadError,
    httpx.WriteError,
    httpx.CloseError,
    httpx.RemoteProtocolError,
)


@dataclass(frozen=True)
class _ProviderErrorDiagnosis:
    """Retry decision for a provider error, with log-safe evidence only."""

    retryable: bool
    reason: str
    cause: str | None = None
    status: int | None = None
    provider: str | None = None

    def describe(self, exc: BaseException) -> str:
        """Summarize the decision without messages, bodies, or headers."""
        parts = [type(exc).__name__]
        outer_status = getattr(exc, "status_code", None)
        if isinstance(outer_status, int):
            parts.append(f"status={outer_status}")
        if self.cause is not None:
            parts.append(f"cause={self.cause}")
        if self.status is not None:
            parts.append(f"cause_status={self.status}")
        if self.provider is not None:
            parts.append(f"provider={self.provider}")
        parts.append(f"retryable={self.retryable}")
        return f"{' '.join(parts)} ({self.reason})"


def _next_cause(exc: BaseException) -> BaseException | None:
    """Follow the link Python itself shows in a traceback."""
    if exc.__cause__ is not None:
        return exc.__cause__
    return None if exc.__suppress_context__ else exc.__context__


def _error_chain(exc: BaseException) -> list[BaseException]:
    """Return the exceptions under `exc`, bounded and safe against cycles."""
    chain: list[BaseException] = []
    seen = {id(exc)}
    current = _next_cause(exc)
    while current is not None and id(current) not in seen:
        if len(chain) == _MAX_ERROR_CHAIN_DEPTH:
            break
        seen.add(id(current))
        chain.append(current)
        current = _next_cause(current)
    return chain


def _mentions_account_quota(exc: BaseException) -> bool:
    """Match only explicit quota or credit exhaustion, not rate-limit wording."""
    text = str(exc).lower()
    return any(keyword in text for keyword in ACCOUNT_QUOTA_EXHAUSTED_KEYWORDS)


def _provider_name(response: httpx.Response) -> str | None:
    """Read OpenRouter's `error.metadata.provider_name` when it is well formed."""
    try:
        payload = response.json()
    except (httpx.ResponseNotRead, ValueError):
        return None
    error = payload.get("error") if isinstance(payload, dict) else None
    metadata = error.get("metadata") if isinstance(error, dict) else None
    name = metadata.get("provider_name") if isinstance(metadata, dict) else None
    if isinstance(name, str) and _PROVIDER_NAME.fullmatch(name):
        return name
    return None


def _status_diagnosis(
    exc: BaseException,
    status: int,
    cause: BaseException,
    source: str,
    provider: str | None = None,
) -> _ProviderErrorDiagnosis:
    """Apply Corral's transient-status rule to a verified status."""
    if status == 429 and _mentions_account_quota(exc):
        retryable, reason = False, "account quota exhausted"
    elif status in RETRYABLE_STATUS_CODES or status >= 500:
        retryable, reason = True, f"{source} {status} is transient"
    else:
        retryable, reason = False, f"{source} {status} is permanent"
    return _ProviderErrorDiagnosis(
        retryable, reason, type(cause).__name__, status, provider
    )


def _transport_diagnosis(
    error: httpx.TransportError, underlying: list[BaseException]
) -> _ProviderErrorDiagnosis:
    """Separate network failures from TLS, DNS, and configuration errors."""
    cause = type(error).__name__
    if isinstance(error, httpx.ConnectError):
        for inner in underlying:
            if isinstance(inner, ssl.SSLCertVerificationError):
                return _ProviderErrorDiagnosis(
                    False, "TLS certificate verification failed", cause
                )
            # EAI_AGAIN is a temporary resolver failure; any other resolver
            # error means the configured host name does not resolve.
            if isinstance(inner, socket.gaierror) and inner.errno != socket.EAI_AGAIN:
                return _ProviderErrorDiagnosis(
                    False, "host name did not resolve", cause
                )
    if isinstance(error, _TRANSIENT_TRANSPORT_ERRORS):
        return _ProviderErrorDiagnosis(True, "transient network failure", cause)
    return _ProviderErrorDiagnosis(False, "transport configuration error", cause)


def _link_evidence(
    exc: BaseException, link: BaseException, underlying: list[BaseException]
) -> _ProviderErrorDiagnosis | None:
    """Return what one link of the chain proves about the failure, if anything."""
    if isinstance(link, httpx.HTTPStatusError):
        response = link.response
        return _status_diagnosis(
            exc, response.status_code, link, "HTTP", _provider_name(response)
        )
    # The OpenAI SDK raises status errors `from None`, so the response it
    # carries is the only record of the HTTP status. LiteLLM's subclasses of
    # these errors carry a placeholder response and are excluded.
    if (
        isinstance(link, openai.APIStatusError)
        and type(link).__module__.partition(".")[0] == "openai"
    ):
        return _status_diagnosis(exc, link.response.status_code, link, "HTTP")
    if isinstance(link, httpx.TransportError):
        return _transport_diagnosis(link, underlying)
    # A provider error with a status LiteLLM did not invent: its HTTP handler
    # marks invented ones with `status_code_is_synthesized`
    # (`BaseLLMHTTPHandler._handle_error`); an absent flag counts as invented.
    if (
        isinstance(link, BaseLLMException)
        and getattr(link, "status_code_is_synthesized", True) is False
        and isinstance(link.status_code, int)
    ):
        found = _status_diagnosis(exc, link.status_code, link, "provider")
        # Built from the provider's own error payload, such as an OpenRouter
        # stream error chunk, the status is the evidence. When the error wraps
        # another exception, that exception decides a retry: the wrapper's
        # status may be a placeholder for a local failure, so it can only veto.
        if _next_cause(link) is None or not found.retryable:
            return found
    return None


def _diagnose_generic_api_error(exc: LiteLLMAPIError) -> _ProviderErrorDiagnosis:
    """Decide a generic LiteLLM `APIError` from the failure that caused it.

    Only an HTTP response, a transport failure, or a status the provider
    reported counts as evidence; the outer status LiteLLM copied or invented
    never does. A retry needs every piece of evidence to be transient, so a
    permanent signal anywhere in the chain wins. An error without evidence is
    not retried: an unclassified but transient provider failure then fails
    fast, which is the safer outcome for a failure that may be deterministic.
    """
    chain = _error_chain(exc)
    evidence = [
        found
        for index, link in enumerate(chain)
        if (found := _link_evidence(exc, link, chain[index + 1 :])) is not None
    ]
    if evidence:
        return next((found for found in evidence if not found.retryable), evidence[0])
    if not chain:
        return _ProviderErrorDiagnosis(False, "no underlying cause")
    return _ProviderErrorDiagnosis(
        False, "no provider response or network failure", type(chain[-1]).__name__
    )


def _should_retry_provider_error(exc: BaseException) -> bool:
    """Retry transient provider failures, including generic LiteLLM errors."""
    if isinstance(exc, STOP_BENCHMARK_EXCEPTIONS):
        return False
    if isinstance(exc, LiteLLMAPIError):
        diagnosis = _diagnose_generic_api_error(exc)
        if not diagnosis.retryable:
            logger.bind(
                event="agent.llm_error_not_retried",
                subsystem="agent",
                error_type=type(exc).__name__,
                cause=diagnosis.cause,
                cause_status=diagnosis.status,
                reason=diagnosis.reason,
            ).warning(f"OpenHands LLM error not retried: {diagnosis.describe(exc)}")
        return diagnosis.retryable
    if getattr(exc, "status_code", None) == 429 and _mentions_account_quota(exc):
        return False
    return isinstance(exc, LLMNoResponseError) or _should_retry(exc)


def _describe_retried_error(exc: BaseException) -> str:
    """Summarize an error that is about to be retried."""
    if isinstance(exc, LiteLLMAPIError):
        return _diagnose_generic_api_error(exc).describe(exc)
    return _ProviderErrorDiagnosis(True, "transient error type").describe(exc)


class _RetryingLLM(LLM):
    """Apply Corral's provider classification at the SDK request boundary."""

    def _make_retry_decorator(self):
        """Keep the SDK backoff and callbacks when retrying generic API errors."""
        return retry(
            retry=retry_if_exception(_should_retry_provider_error),
            stop=stop_after_attempt(self.num_retries),
            wait=wait_exponential(
                multiplier=self.retry_multiplier,
                min=self.retry_min_wait,
                max=self.retry_max_wait,
            ),
            before_sleep=self._build_before_sleep(
                self.num_retries, self._retry_listener_fn
            ),
            reraise=True,
        )

    def log_retry_attempt(self, retry_state):
        """Log why Corral retries, in place of the SDK's raw error message.

        The SDK line prints `str(exc)`, which for provider errors includes the
        raw response body. Its `retry_attempt` attribute is kept. The SDK's
        `max_retries` is not: it reads a `max_attempts` attribute that
        tenacity's `stop_after_attempt` does not have, so it never sets it, and
        LiteLLM errors print `max_retries` in their message.
        """
        outcome = retry_state.outcome
        exc = outcome.exception() if outcome is not None else None
        if exc is None:
            return
        exc.retry_attempt = retry_state.attempt_number
        next_action = retry_state.next_action
        wait = f"{next_action.sleep:.0f}s" if next_action is not None else "unknown"
        logger.bind(
            event="agent.llm_retry",
            subsystem="agent",
            attempt=retry_state.attempt_number,
            max_attempts=self.num_retries,
        ).warning(
            f"OpenHands LLM retry {retry_state.attempt_number}/{self.num_retries} "
            f"after {_describe_retried_error(exc)}; waiting {wait}"
        )


def _register_llm_usage(conversation: LocalConversation, llm: LLM) -> None:
    """Count `llm` in the conversation's SDK usage statistics.

    OpenHands SDK 1.35.0 registers only LLMs whose type is exactly `LLM`
    (`AgentBase.get_all_llms`), so it skips `_RetryingLLM`, and its combined
    statistics, which also enforce `max_budget_per_run`, omit the primary
    model's tokens and cost. The SDK registers each usage id once, so this
    does not double-count if a later SDK discovers the subclass itself.
    """
    if llm.usage_id in conversation.llm_registry.list_usage_ids():
        return
    conversation.llm_registry.add(llm)
    conversation.conversation_stats.register_llm(RegistryEvent(llm=llm))


class _TranscriptMCPToolExecutor(MCPToolExecutor):
    """Persist preceding SDK messages before the runtime records this call."""

    def __init__(
        self,
        executor: MCPToolExecutor,
        before_tool: Callable[[], Awaitable[None]],
    ):
        super().__init__(executor.tool_name, executor.client, executor.timeout)
        self.before_tool = before_tool

    async def call_tool(self, action: Any) -> Any:
        await self.before_tool()
        return await super().call_tool(action)


class _TimeoutMCPToolProvider:
    """Apply the fixed SDK wait limit to the MCP client and tool executors.

    OpenHands 1.35.0 does not pass MCPServer.timeout into either the FastMCP
    client or its executors. Use its local-conversation provider hook instead
    of changing SDK globals, so concurrent agents can have different limits.
    """

    def __init__(
        self,
        tool_timeout_s: float,
        native_tool_names: set[str] | None = None,
        before_tool: Callable[[], Awaitable[None]] | None = None,
    ):
        self.tool_timeout_s = tool_timeout_s
        self.native_tool_names = native_tool_names or set()
        self.before_tool = before_tool

    def create_tools(
        self, mcp_config: dict[str, MCPServer], timeout: float = 30.0
    ) -> MCPClient:
        config = to_fastmcp_mcp_config(mcp_config)
        client = MCPClient(
            config,
            timeout=self.tool_timeout_s,
            log_handler=log_handler,
        )
        try:
            # Keep the SDK's connection/listing deadline separate from the
            # potentially much longer simulation deadline. This pinned-SDK
            # helper performs its normal schema conversion and registration.
            client.call_async_from_sync(
                _connect_and_list_tools, timeout=timeout, client=client
            )
            for index, tool in enumerate(client.tools):
                if not isinstance(tool.executor, MCPToolExecutor):
                    raise TypeError(f"Unexpected MCP executor for {tool.name}")
                executor = tool.executor
                executor.timeout = self.tool_timeout_s
                if self.before_tool is not None:
                    executor = _TranscriptMCPToolExecutor(executor, self.before_tool)
                # SDK tool definitions are frozen; replace each definition in
                # the same registry populated by _connect_and_list_tools.
                schema = tool.mcp_tool
                if tool.name in self.native_tool_names:
                    schema = schema.model_copy(
                        update={"name": f"mcp__corral__{tool.name}"}
                    )
                client._tools[index] = tool.model_copy(
                    update={"executor": executor, "mcp_tool": schema}
                )
        except BaseException:
            client.sync_close()
            raise
        return client


# Pinned agent identity, forwarded as `Agent.system_prompt_kwargs["soul_content"]`
# so the system prompt cannot silently inherit a machine-local
# `~/.openhands/SOUL.md`. Keeping the identity fixed makes the benchmarked prompt
# reproducible across machines.
_PINNED_SOUL_CONTENT = "You are OpenHands agent, a helpful AI assistant that can interact with the provided tools to solve tasks."

# Terminal status of a single harness run. Distinguishing these lets the
# benchmark record *why* a run ended instead of collapsing infrastructure
# failures (SDK crashes and MCP transport failures) into a wrong model answer.
HarnessStatus = Literal[
    "success",
    "surrender",
    "max_iterations",
    "tool_failure",
    "sdk_failure",
]


@dataclass
class HarnessRunResult:
    """Structured outcome of one OpenHands harness run.

    `OpenHandsAgent.run_session` maps this provider result onto
    `AgentOutcome` so infrastructure failures are never scored as wrong
    answers.
    """

    status: HarnessStatus
    answer: str | None = None
    error: str | None = None
    num_events: int | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    total_cost_usd: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class _RunState:
    """Mutable scratch owned by one invocation, never by the agent instance."""

    messages: StreamingTranscript = field(
        default_factory=lambda: StreamingTranscript("openhands")
    )
    usage: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    available_tools: list[dict[str, Any]] = field(default_factory=list)
    result: HarnessRunResult | None = None
    tool_started_at: dict[str, float] = field(default_factory=dict)
    native_workspace: str | None = None
    flush_messages: Callable[[], Awaitable[None]] | None = None


class _OpenHandsError(RuntimeError):
    """Raised when the OpenHands harness ends in a non-success state.

    Carries a `subtype` so the caller can map it onto a :data:`HarnessStatus`
    instead of treating every failure the same way.
    """

    def __init__(self, message: str, subtype: str | None = None):
        super().__init__(message)
        self.subtype = subtype


def _sdk_version() -> str | None:
    """Best-effort version of the installed `openhands-sdk` package."""
    try:
        return _pkg_version("openhands-sdk")
    except PackageNotFoundError:  # pragma: no cover - only without the SDK
        return None


def _content_to_text(content: Any) -> str:
    """Flatten an OpenHands message's content for the corral transcript.

    The content is either a plain string or a list of content parts (each of
    which usually exposes a `.text` attribute); anything non-textual is
    stringified so it round-trips through the saved transcript.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            text = getattr(part, "text", None)
            parts.append(text if isinstance(text, str) else str(part))
        return "\n".join(parts)
    return str(content)


def _truncate(text: Any, limit: int = 200) -> str:
    """Collapse whitespace and cap `text` to one readable log line.

    Tool results (e.g. NMR/mass-spectra payloads) can be large JSON blobs, so
    live progress logs must be bounded to stay legible.
    """
    collapsed = " ".join(str(text).split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[:limit].rstrip() + "…"


class OpenHandsAgent(BaseAgent):
    """Agent that delegates solving a task to the OpenHands harness.

    Args:
        model (str): The model the OpenHands harness should use, as a
            LiteLLM-style route (e.g. `"openai/gpt-5.6"`). Passed to the
            harness `LLM` verbatim. Defaults to `"openai/gpt-5.6"`.
        api_key (str, optional): API key for the harness `LLM`. If None, falls
            back to the `LLM_API_KEY` environment variable. Defaults to None.
        api_endpoint (str, optional): Base URL for the harness `LLM` (mapped to
            the SDK `base_url`). Defaults to None.
        temperature (float, optional): Sampling temperature for the harness
            `LLM`. Defaults to 1.0.
        reasoning_effort (str, optional): Reasoning effort forwarded to the
            harness `LLM` (`"low"`, `"medium"`, `"high"`, `"xhigh"`, or
            `"none"`). If None, the OpenHands SDK default (`"high"`) applies and
            the value is left unset on the `LLM`. Defaults to None.
        tool_timeout_s (float, optional): Fixed SDK wait limit for each MCP call,
            applied to HTTP/session reads and the SDK executor. Must be finite
            and positive. Defaults to 10,000 seconds (about 2.8 hours). Tools
            enforce their own execution limits independently.
        system_prompt (str, optional): Instructions appended to the OpenHands
            harness system prompt (via `AgentContext.system_message_suffix`). If
            None, uses the default corral system prompt. Tool-usage and
            final-answer instructions are appended automatically.
        **kwargs: Additional provider configuration retained as provenance.

    `run_session` drives `Conversation.arun()` directly on the scheduler's
    event loop and combines OpenHands' native default tools with the session's
    runtime-provided MCP tool connection.
    """

    tool_transport = "mcp"
    session_capabilities = AgentSessionCapabilities(native_workspace=True)

    def __init__(
        self,
        model: str = "openai/gpt-5.6",
        api_key: str | None = None,
        api_endpoint: str | None = None,
        temperature: float = 1.0,
        reasoning_effort: Literal["low", "medium", "high", "xhigh", "none"]
        | None = None,
        tool_timeout_s: float = _DEFAULT_TOOL_TIMEOUT_S,
        system_prompt: str | None = None,
        user_prompt: str | None = None,
        surrender_prompt: str | None = None,
        **kwargs,
    ):
        removed_limits = {"wall_clock_timeout_s", "interrupt_grace_s"} & kwargs.keys()
        if removed_limits:
            names = ", ".join(sorted(removed_limits))
            raise TypeError(
                f"{names} is no longer supported by OpenHandsAgent; "
                "configure limits in BenchmarkTaskMetadata"
            )
        if user_prompt is None:
            user_prompt = "tool_calling/user_prompt"
        if not math.isfinite(tool_timeout_s) or tool_timeout_s <= 0:
            raise ValueError("tool_timeout_s must be finite and positive")

        super().__init__(
            model=model,
            api_endpoint=api_endpoint,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            surrender_prompt=surrender_prompt,
            temperature=temperature,
            **kwargs,
        )

        # Model string handed to the OpenHands harness itself.
        self.harness_model = model
        self.api_key = api_key
        self.reasoning_effort = reasoning_effort
        self.tool_timeout_s = tool_timeout_s
        self.effective_tool_timeout_s = tool_timeout_s

    def _system_message_suffix(self, enable_surrender: bool) -> str:
        """Compose the suffix appended to the OpenHands harness system prompt.

        This does not *replace* the OpenHands system prompt (that is left to the
        harness so this condition measures the real harness), it augments it via
        `AgentContext.system_message_suffix`.
        """
        final_answer_directive = (
            "When you have solved the task, call the `submit_answer` MCP tool with the complete answer.\n"
            "A plain-text final response does not complete the task."
        )
        suffix = (
            self.system_prompt
            + f"\n\nYou may use OpenHands' built-in tools as well as the provided `{_MCP_SERVER_NAME}` MCP tools.\n"
            "Built-in filesystem and terminal tools start in a fresh per-run workspace; use the MCP tools for task environment data and actions.\n"
            "Task tools may control external systems or real instruments; workspace isolation does not imply those actions are simulated.\n"
            "Follow the task-specific operating instructions.\n"
            + mcp_timeout_prompt(self.tool_timeout_s)
            + final_answer_directive
        )
        if enable_surrender:
            suffix += "\n\n" + (
                self.surrender_prompt.fill({})
                if self.surrender_prompt is not None
                else SURRENDER_INSTRUCTIONS
            )
        return suffix

    def model_parameter_defaults(self) -> dict[str, Any]:
        """Read SDK defaults without constructing an authenticated LLM client."""
        return {"reasoning_effort": LLM.model_fields["reasoning_effort"].default}

    def _make_llm(self) -> Any:
        """Build the OpenHands `LLM` handed to the harness agent."""
        key = self.api_key or os.getenv("LLM_API_KEY")

        llm_kwargs: dict[str, Any] = {
            "usage_id": "corral-openhands",
            "model": self.harness_model,
            "temperature": self.temperature,
            "stream": True,
        }
        # Only set `reasoning_effort` when explicitly requested; leaving it unset
        # defers to the SDK default rather than silently pinning a value.
        if self.reasoning_effort is not None:
            llm_kwargs["reasoning_effort"] = self.reasoning_effort
        if key:
            llm_kwargs["api_key"] = SecretStr(key)
        if self.api_endpoint:
            llm_kwargs["base_url"] = self.api_endpoint
        if "litellm_extra_body" in self.kwargs:
            llm_kwargs["litellm_extra_body"] = self.kwargs["litellm_extra_body"]
        for name in (
            "num_retries",
            "retry_min_wait",
            "retry_max_wait",
            "retry_multiplier",
        ):
            if name in self.kwargs:
                llm_kwargs[name] = self.kwargs[name]
        return _RetryingLLM(**llm_kwargs)

    def _build_agent(
        self,
        llm: Any,
        mcp_url: str,
        enable_surrender: bool,
        mcp_tool_names: set[str] | None = None,
        corral_sandbox: bool = False,
    ) -> Any:
        """Assemble the reproducible OpenHands `Agent` for a run."""
        # SDK 1.35 caches this path before Corral enters the worker filesystem.
        # Resolve it again in the current namespace so the SDK recognizes its
        # built-in prompt registry instead of looking for a removed Jinja file.
        # The registry, prompt contents, and agent defaults remain SDK-owned.
        sdk_agent_base._BUILTIN_PROMPT_DIR = str(
            Path(sdk_agent_base._BUILTIN_PROMPT_DIR).resolve()
        )
        # Shared Docker workspaces retain the complete native preset. The MCP
        # provider namespaces overlapping task tools so both remain available.
        task_tools = mcp_tool_names or set()
        native_tools = [
            tool
            for tool in get_default_tools()
            if corral_sandbox or tool.name not in task_tools
        ]
        return Agent(
            llm=llm,
            # Use the SDK-owned standard preset (terminal, file editor, task
            # tracker, and browser) so Corral follows OpenHands defaults as the
            # SDK evolves. Core Finish/Think tools are included by Agent itself.
            tools=native_tools,
            mcp_config={
                _MCP_SERVER_NAME: MCPServer(
                    url=mcp_url,
                    transport="streamable-http",
                    timeout=self.tool_timeout_s,
                )
            },
            # Augment (do not replace) the OpenHands harness system prompt.
            agent_context=AgentContext(
                # Pin the datetime off: `AgentContext.current_datetime` otherwise
                # defaults to the machine's local wall-clock time and is injected
                # into the system prompt, so two runs of the same task would see
                # different prompts depending on the minute/timezone. `None`
                # omits the datetime block, keeping the benchmarked prompt
                # reproducible across machines. The actual rendered system prompt
                # is additionally hashed from the `SystemPromptEvent` (see
                # `_record_system_prompt_event`) to prove reproducibility.
                current_datetime=None,
                system_message_suffix=self._system_message_suffix(enable_surrender),
            ),
            # Pin the agent identity so the system prompt cannot inherit a
            # machine-local `~/.openhands/SOUL.md` (which OpenHands would
            # otherwise load when `soul_content` is absent), keeping the
            # benchmarked prompt reproducible across machines.
            system_prompt_kwargs={"soul_content": _PINNED_SOUL_CONTENT},
        )

    def _harness_metadata(
        self,
        mcp_url: str,
        verbosity: str,
        tools: list[dict[str, Any]],
        mcp_schema_sha256: str | None,
        iteration_limit: int,
    ) -> dict[str, Any]:
        """Static provenance for the run so the harness stack is reproducible.

        Two schema hashes are recorded and named for what they are: the
        REST/OpenAI function-calling schema the agent fetched, and — when the
        server exposes it — the *MCP* schema (`tools/list`) that OpenHands
        actually receives. They are logically related but not byte-for-byte
        equal, so the MCP hash is the authoritative record of what the harness
        saw.
        """
        rest_tool_schema = json.dumps(
            [t.get("function", {}) for t in tools], sort_keys=True, default=str
        )
        return {
            "model_requested": self.harness_model,
            # None records that the SDK default reasoning effort was left in place.
            "reasoning_effort": self.reasoning_effort,
            "openhands_sdk_version": _sdk_version(),
            "python_version": platform.python_version(),
            "max_iterations_configured": iteration_limit,
            "run_limit_policy": "iterations_only",
            "stuck_detection_enabled": False,
            "streaming_enabled": True,
            "tool_timeout_policy": "fixed_sdk_wait",
            "configured_mcp_timeout_s": self.tool_timeout_s,
            "openhands_executor_timeout_s": self.tool_timeout_s,
            "openhands_default_executor_timeout_s": _OPENHANDS_DEFAULT_EXECUTOR_TIMEOUT_S,
            "effective_tool_timeout_s": self.effective_tool_timeout_s,
            "mcp_url": mcp_url,
            "tool_verbosity": verbosity,
            "included_default_tools": list(_INCLUDED_DEFAULT_TOOLS),
            "sdk_default_tools": [tool.name for tool in get_default_tools()],
            "sdk_internal_tools_policy": "native_defaults",
            "system_prompt_identity_pinned": True,
            "mcp_tools_enabled": sorted(
                t["function"]["name"]
                for t in tools
                if t.get("function", {}).get("name")
            ),
            "rest_openai_tool_schema_sha256": hashlib.sha256(
                rest_tool_schema.encode("utf-8")
            ).hexdigest(),
            "mcp_tool_schema_sha256": mcp_schema_sha256,
        }

    def _normalize_prompt(self, task_guide: Any) -> tuple[str, bool]:
        """Flatten a raw task prompt into the plain-text OpenHands input.

        The initial implementation forwards text; multimodal parts are flattened
        to their text and image parts are dropped with a warning (the corral MCP
        tools, not the prompt, are the intended channel for task data). Returns
        the flattened text and whether any non-text parts were dropped, so the
        run metadata can flag that the harness saw a reduced view of the task.
        """
        if isinstance(task_guide, list):
            dropped_images = any(
                isinstance(p, dict) and p.get("type", "text") != "text"
                for p in task_guide
            )
            if dropped_images:
                logger.warning(
                    "OpenHandsAgent received multimodal prompt content; image "
                    "parts are not forwarded to the OpenHands harness. If the task "
                    "depends on the image and no MCP tool exposes it, the task is "
                    "not faithfully supported by this agent."
                )
            text = "\n".join(
                p.get("text", "") if isinstance(p, dict) else str(p) for p in task_guide
            )
            return text, dropped_images
        return str(task_guide), False

    async def run_session(self, session: AgentSession) -> AgentOutcome:
        """Run OpenHands using the MCP tool connection provided by the runtime."""
        run = _RunState(
            native_workspace=getattr(session, "native_tool_workspace", None)
        )
        iteration_limit = session.iteration_limit
        tools = [dict(tool) for tool in session.tools]
        run.available_tools = tools
        prompt, dropped_images = self._normalize_prompt(session.prompt)
        prompt = prompt_with_state_history(prompt, session.messages)
        run.messages.append(dict(LiteLLMMessage(role="user", content=prompt)))
        task_id = str(getattr(session, "task_id", session.execution_id))

        mcp_url = session.tool_connection.mcp_url
        run.metadata = self._harness_metadata(
            mcp_url,
            "full",
            tools,
            mcp_schema_sha256=None,
            iteration_limit=iteration_limit,
        )
        run.metadata["dropped_image_parts"] = dropped_images
        run.metadata["workspace_access"] = (
            "docker_unrestricted"
            if getattr(session, "native_sandbox_disabled", False)
            else "corral_sandbox"
            if run.native_workspace
            else "isolated_sdk_workspace_and_mcp"
        )
        if run.native_workspace is not None:
            prompt += (
                f"\nNative tools and Corral MCP tools share the task workspace at {run.native_workspace}.\n"
                + (
                    "Native commands run inside the Docker container."
                    if getattr(session, "native_sandbox_disabled", False)
                    else "Corral provides the execution sandbox."
                )
            )
        # Keep a conservative fallback for adapters/tests that do not expose
        # SDK metrics. The real OpenHands path replaces this with the count
        # of per-completion token-usage records in `_record_usage`.
        run.metadata["sdk_turns"] = 1
        run.messages.start(session)
        run.flush_messages = run.messages.flush
        try:
            await self._execute_harness(
                task_id=task_id,
                prompt=prompt,
                mcp_url=mcp_url,
                enable_surrender=session.surrender_allowed,
                iteration_limit=iteration_limit,
                run=run,
            )
        finally:
            with anyio.CancelScope(shield=True):
                await run.messages.flush()
        usage = self._usage(
            run.usage,
            llm_calls=int(run.metadata.get("sdk_turns", 0) or 0),
        )
        result = run.result
        if result is None:
            return AgentOutcome(
                status="harness_failure",
                error="OpenHands returned no structured result",
                usage=usage,
                metadata=dict(run.metadata),
            )
        metadata = {
            **dict(result.metadata),
            "harness_status": result.status,
        }
        submission = session.submission
        if submission is not None:
            if session.submission_status == "surrendered":
                return AgentOutcome(
                    status="surrendered", usage=usage, metadata=metadata
                )
            return AgentOutcome(
                status="completed",
                answer=submission,
                usage=usage,
                metadata=metadata,
            )
        if result.status in {"success", "surrender"}:
            return AgentOutcome(
                status="protocol_failure",
                error="OpenHands finished without calling submit_answer",
                usage=usage,
                metadata=metadata,
            )
        status_map = {
            "max_iterations": "iteration_limit",
            "tool_failure": "tool_failure",
            "sdk_failure": "harness_failure",
        }
        return AgentOutcome(
            status=status_map[result.status],
            error=result.error or "OpenHands harness failed",
            usage=usage,
            metadata=metadata,
        )

    async def _execute_harness(
        self,
        *,
        task_id: str,
        prompt: str,
        mcp_url: str,
        enable_surrender: bool,
        iteration_limit: int,
        run: _RunState,
    ) -> str:
        """Drive the harness and retain its terminal text for diagnostics.

        Owns the per-episode working directory and maps a drive failure to a
        precise terminal status via :meth:`_harness_failure_answer`. Completion
        still requires the session's `submit_answer` MCP tool.
        """
        try:
            with (
                nullcontext(run.native_workspace)
                if run.native_workspace is not None
                else tempfile.TemporaryDirectory(prefix="corral-openhands-")
            ) as cwd:
                final_answer = await self._execute_openhands(
                    prompt=prompt,
                    mcp_url=mcp_url,
                    cwd=cwd,
                    enable_surrender=enable_surrender,
                    iteration_limit=iteration_limit,
                    run=run,
                )
        except Exception as e:  # surface as infra failure, not a model answer
            return self._harness_failure_answer(e, run)

        return self._finalize_answer(final_answer, task_id, enable_surrender, run)

    def _harness_failure_answer(self, exc: Exception, run: _RunState) -> str:
        """Map a harness-drive exception onto a `_fail` answer string.

        A typed :class:`_OpenHandsError` carries the precise terminal subtype
        (tool_failure / max_iterations / sdk_failure); any
        other exception is classified into a tool-vs-SDK failure so a broken
        benchmark run is never scored as a wrong answer.
        """
        if isinstance(exc, _OpenHandsError):
            status_map: dict[str, HarnessStatus] = {
                "tool_failure": "tool_failure",
                "max_iterations": "max_iterations",
                "sdk_failure": "sdk_failure",
            }
            return self._fail(
                run,
                status_map.get(exc.subtype or "", "sdk_failure"),
                str(exc),
                exc,
            )
        return self._fail(run, self._classify_error(exc), str(exc), exc)

    def _finalize_answer(
        self,
        final_answer: str,
        task_id: str,
        enable_surrender: bool,
        run: _RunState,
    ) -> str:
        """Normalize the harness output into diagnostic terminal text.

        This post-processing belongs to the single session adapter entry point.
        """
        final_answer = final_answer.strip()

        # Surrender only on an *exact* sentinel answer, so the marker appearing
        # inside a longer response is not mistaken for giving up.
        if (
            enable_surrender
            and final_answer.casefold() == SURRENDER_SENTINEL.casefold()
        ):
            logger.debug(f"Agent retiring from task {task_id}")
            run.result = self._result(run, "surrender", answer=SURRENDER_SENTINEL)
            return SURRENDER_SENTINEL

        if not final_answer:
            error = "OpenHands completed without a FinishAction message"
            run.messages.append(
                LiteLLMMessage(
                    role="assistant",
                    content=f"Error: {error}.",
                    name="openhands-error",
                )
            )
            run.result = self._result(run, "sdk_failure", error=error)
            return f"Error solving the task: {error}"

        # Ensure the harness terminal text is in the transcript exactly once. The
        # harness's final message is usually already recorded, so only append when
        # it differs (ignoring surrounding whitespace).
        last_content = run.messages[-1].get("content") if run.messages else None
        already_recorded = (
            isinstance(last_content, str) and last_content.strip() == final_answer
        )
        if not already_recorded:
            run.messages.append(LiteLLMMessage(role="assistant", content=final_answer))
        run.result = self._result(run, "success", answer=final_answer)
        return final_answer

    async def _execute_openhands(
        self,
        *,
        prompt: str,
        mcp_url: str,
        cwd: str,
        enable_surrender: bool,
        iteration_limit: int,
        run: _RunState,
    ) -> str:
        """Drive the OpenHands conversation to completion and return its answer.

        Owns the full conversation lifecycle: builds the per-run agent, drives
        it until completion or the iteration limit, records usage/transcript,
        validates the runtime tool set and terminal state, extracts the terminal
        `FinishAction` message, and always closes the conversation.
        """
        events: list[Any] = []

        def on_event(event: Any) -> None:
            events.append(event)
            # Live progress first, so the run is observable even if transcript
            # recording of an event fails.
            self._log_event(event)
            try:
                with run.messages.event(event):
                    self._record_event(event, run)
            except Exception:
                logger.debug(
                    "Could not record OpenHands event into transcript",
                    exc_info=True,
                )

        llm = self._make_llm()
        agent = self._build_agent(
            llm,
            mcp_url,
            enable_surrender=enable_surrender,
            mcp_tool_names={
                tool["function"]["name"]
                for tool in run.available_tools
                if tool.get("function", {}).get("name")
            },
            corral_sandbox=run.native_workspace is not None,
        )
        # The generic Conversation factory in SDK 1.35.0 does not expose the
        # provider hook. This adapter always uses a local workspace.
        conversation = LocalConversation(
            agent=agent,
            mcp_tool_provider=_TimeoutMCPToolProvider(
                self.tool_timeout_s,
                {tool.name for tool in get_default_tools()}
                if run.native_workspace
                else None,
                before_tool=run.flush_messages,
            ),
            callbacks=[on_event],
            # OpenHands deliberately falls back to a blocking response when
            # streaming is enabled without a token callback. A no-op callback
            # keeps the SDK on its streaming transport while completed events
            # continue to be recorded through `on_event` above.
            token_callbacks=[lambda _chunk: None],
            workspace=cwd,
            max_iteration_per_run=iteration_limit,
            # The configured iteration count is the only agent-run limit. Tool
            # and transport timeouts remain local safeguards for one operation;
            # there is no wall-clock or stuck-detector cutoff for the run.
            stuck_detection=False,
            persistence_dir=None,
            # Silence the SDK's full-screen console visualizer; `on_event`
            # emits concise per-event progress lines via `_log_event` instead,
            # so the run stays observable without the TUI noise.
            visualizer=None,
        )

        try:
            _register_llm_usage(conversation, llm)
            conversation.send_message(prompt)
            await conversation.arun()
            # Fail loudly on a capability leak or a non-clean terminal state
            # (including max-iterations, which OpenHands does not raise for) so
            # it is recorded precisely instead of as a generic no-answer
            # `sdk_failure`.
            self._verify_runtime_tools(conversation, run)
            self._require_clean_completion(conversation, events)
        finally:
            self._record_usage(llm, run)
            run.metadata["num_events"] = len(events)
            try:
                conversation.close()
            except Exception:
                logger.warning("Failed to close OpenHands conversation", exc_info=True)

        return self._extract_finish_message(events)

    def _log_event(self, event: Any) -> None:
        """Emit one concise loguru line for a meaningful OpenHands event.

        The SDK's own console visualizer is disabled (`visualizer=None`) to
        avoid its full-screen TUI, which otherwise leaves the harness a black
        box while it runs — the only visible signal is the server-side MCP log.
        This surfaces the key beats (the agent's reasoning, each tool call and
        its result, run errors, and the final answer) as single lines so a run
        is observable. Best-effort: live logging must never break a run.
        """
        try:
            if isinstance(event, ActionEvent):
                action = getattr(event, "action", None)
                if isinstance(action, FinishAction):
                    message = (getattr(action, "message", "") or "").strip()
                    logger.bind(
                        event="agent.finished",
                        subsystem="agent",
                        result=_truncate(message),
                    ).debug("OpenHands finished")
                    return
                thought = _content_to_text(getattr(event, "thought", "") or "").strip()
                if thought:
                    logger.bind(
                        event="agent.thinking",
                        subsystem="agent",
                        reasoning=_truncate(thought),
                    ).debug("OpenHands reasoning")
                tool_name = getattr(event, "tool_name", "") or "?"
                args = _truncate(json.dumps(self._action_arguments(event), default=str))
                logger.bind(
                    event="agent.tool_call",
                    subsystem="agent",
                    tool_name=tool_name,
                    arguments=args,
                ).debug("OpenHands tool call")
            elif isinstance(event, ObservationEvent):
                observation = getattr(event, "observation", None)
                is_error = bool(getattr(event, "error", None)) or bool(
                    getattr(observation, "is_error", False)
                )
                tool_name = getattr(event, "tool_name", "") or "tool"
                text = _truncate(self._event_text(event))
                if is_error:
                    logger.bind(
                        event="agent.tool_failed",
                        subsystem="agent",
                        tool_name=tool_name,
                        error_message=text,
                    ).warning("OpenHands tool failed")
                else:
                    logger.bind(
                        event="agent.tool_result",
                        subsystem="agent",
                        tool_name=tool_name,
                        result=text,
                    ).debug("OpenHands tool result")
            elif isinstance(event, ConversationErrorEvent):
                code = getattr(event, "code", None)
                detail = getattr(event, "detail", None) or ""
                logger.bind(
                    event="agent.run_error",
                    subsystem="agent",
                    error_type=str(code or "ConversationError"),
                    error_message=_truncate(detail),
                ).warning("OpenHands run error")
        except Exception:
            logger.debug("Could not log OpenHands event", exc_info=True)

    def _record_event(self, event: Any, run: _RunState) -> None:
        """Fold one OpenHands event into the inspectable corral transcript.

        Structured tool calls and their observations are preserved (name,
        call id, arguments, result, error flag) rather than collapsed to
        role+content, so tool-level trace analysis stays possible — matching
        the Codex/Claude Code transcripts.
        """
        if isinstance(event, ActionEvent):
            self._record_action_event(event, run)
        elif isinstance(event, ObservationEvent):
            self._record_observation_event(event, run)
        elif isinstance(event, SystemPromptEvent):
            self._record_system_prompt_event(event, run)
        elif isinstance(event, MessageEvent):
            self._record_message_event(event, run)
        elif isinstance(event, LLMConvertibleEvent):
            # Any other convertible event: keep its text, skipping the initial
            # user prompt (already seeded as the first transcript message).
            self._record_generic_event(event, run)

    def _record_action_event(self, event: Any, run: _RunState) -> None:
        """Record the model's reasoning and structured tool call."""
        # The terminal `FinishAction` carries the final answer, which is
        # appended exactly once by `_finalize_answer`; recording it here as a
        # nameless tool call would only duplicate it.
        if isinstance(getattr(event, "action", None), FinishAction):
            return
        call_id = getattr(event, "tool_call_id", "") or ""
        run.tool_started_at[call_id] = perf_counter()
        thought = _content_to_text(getattr(event, "thought", "") or "")
        if thought:
            run.messages.append(
                LiteLLMMessage(role="assistant", content=thought, name="thinking")
            )
        run.messages.append(
            {
                "role": "assistant",
                "content": "",
                **(
                    {"sdk_native": True}
                    if run.native_workspace
                    and getattr(event, "tool_name", "")
                    in {tool.name for tool in get_default_tools()}
                    else {}
                ),
                "tool_calls": [
                    {
                        "id": getattr(event, "tool_call_id", "") or "",
                        "function": {
                            "name": getattr(event, "tool_name", "") or "",
                            "arguments": json.dumps(
                                self._action_arguments(event), default=str
                            ),
                        },
                    }
                ],
            }
        )

    def _record_system_prompt_event(self, event: Any, run: _RunState) -> None:
        """Record the actual rendered system prompt for reproducibility.

        Hashing the *rendered* prompt OpenHands built — not just the pinned
        soul/suffix — captures every input the model saw, so two runs of the
        same task are demonstrably identical. `dropped`/`dynamic_context` is
        flagged so any machine-dependent block (e.g. runtime info or secrets)
        that would break reproducibility is visible in the run provenance rather
        than silently changing the prompt.
        """
        prompt = getattr(event, "system_prompt", None)
        text = getattr(prompt, "text", None)
        if isinstance(text, str):
            run.metadata["system_prompt_sha256"] = hashlib.sha256(
                text.encode("utf-8")
            ).hexdigest()
            run.metadata["system_prompt_has_dynamic_context"] = (
                getattr(event, "dynamic_context", None) is not None
            )
        # Keep the system prompt itself in the transcript, at the *front*. The
        # task prompt is pre-seeded as `messages[0]` before the harness runs, but
        # the system message precedes it in the real conversation (OpenHands
        # emits the `SystemPromptEvent` as its first event), so insert it ahead of
        # the seeded prompt rather than appending — otherwise the saved transcript
        # records the system message second, out of order.
        message = event.to_llm_message()
        run.messages.insert(
            0,
            LiteLLMMessage(
                role=getattr(message, "role", "system"),
                content=_content_to_text(getattr(message, "content", "")),
            ),
        )

    def _record_observation_event(self, event: Any, run: _RunState) -> None:
        """Record an MCP tool result as a `tool`-role transcript message.

        The error flag reads the observation's `is_error` field: OpenHands
        `Observation`s (including `MCPToolObservation`, built with
        `is_error=result.isError`) expose the failure flag there, not as an
        `error` attribute, so a failed MCP call is recorded — and counted — as an
        error instead of silently passing as success.
        """
        observation = getattr(event, "observation", None)
        is_error = bool(getattr(event, "error", None)) or bool(
            getattr(observation, "is_error", False)
        )
        if is_error:
            run.metadata["tool_errors"] = run.metadata.get("tool_errors", 0) + 1
        tool_name = getattr(event, "tool_name", "") or ""
        call_id = getattr(event, "tool_call_id", "") or ""
        started_at = run.tool_started_at.pop(call_id, None)
        duration_ms = (
            None if started_at is None else (perf_counter() - started_at) * 1000
        )
        run.messages.append(
            {
                "role": "tool",
                "tool_call_id": getattr(event, "tool_call_id", "") or "",
                "content": self._event_text(event),
                # Name the result after the actual tool, not a generic
                # "tool_result", so tool-level analysis stays possible.
                "name": tool_name or "tool_result",
                "is_error": is_error,
                "duration_ms": duration_ms,
            }
        )

    def _record_message_event(self, event: Any, run: _RunState) -> None:
        """Record an assistant message (skipping echoed user messages)."""
        self._record_generic_event(event, run)

    def _record_generic_event(self, event: Any, run: _RunState) -> None:
        """Record any convertible event as a role+content transcript message."""
        message = event.to_llm_message()
        if getattr(message, "role", None) == "user":
            return
        run.messages.append(
            LiteLLMMessage(
                role=getattr(message, "role", "assistant"),
                content=_content_to_text(getattr(message, "content", "")),
            )
        )

    @staticmethod
    def _action_arguments(event: Any) -> Any:
        """Best-effort structured arguments of a tool-call action.

        Dynamically-created MCP tools wrap the caller's arguments in
        `MCPToolAction.data`, so return that verbatim: the transcript then
        records the arguments actually sent to the tool (e.g. `{"query": ...}`)
        rather than the SDK action envelope (`{"kind": ..., "data": {...}}`).
        Non-MCP actions fall back to a `model_dump()` with the non-argument
        envelope keys (`kind`/`summary`) stripped.
        """
        action = getattr(event, "action", None)
        if action is None:
            return {}
        data = getattr(action, "data", None)
        if isinstance(data, dict):
            return data
        dump = getattr(action, "model_dump", None)
        if callable(dump):
            try:
                payload = dump(mode="json")
            except Exception:
                return {"repr": str(action)}
            if isinstance(payload, dict):
                return {
                    key: value
                    for key, value in payload.items()
                    if key not in {"kind", "summary"}
                }
            return payload
        return {"repr": str(action)}

    @staticmethod
    def _event_text(event: Any) -> str:
        """Flatten a convertible event's message content to text."""
        try:
            message = event.to_llm_message()
            return _content_to_text(getattr(message, "content", ""))
        except Exception:
            return _content_to_text(getattr(event, "observation", ""))

    def _verify_runtime_tools(self, conversation: Any, run: _RunState) -> None:
        """Record the runtime tools and require every task MCP capability.

        Native OpenHands tools are intentionally allowed by default, including
        the concrete tools expanded from tool sets such as the browser preset.
        The invariant retained here is that none of the task-scoped MCP tools
        disappeared while the SDK assembled that native tool set.
        """
        runtime = self._runtime_tool_names(conversation)
        if runtime is None:
            return  # tools not introspectable (e.g. a stubbed conversation)
        run.metadata["runtime_tools"] = sorted(runtime)
        corral_tools = {
            (
                f"mcp__corral__{t['function']['name']}"
                if run.native_workspace
                and t["function"]["name"] in {tool.name for tool in get_default_tools()}
                else t["function"]["name"]
            )
            for t in run.available_tools
            if t.get("function", {}).get("name")
        }
        missing = corral_tools - runtime
        if missing:
            raise _OpenHandsError(
                f"OpenHands did not initialize task MCP tools {sorted(missing)}; "
                f"runtime tools were {sorted(runtime)}",
                subtype="sdk_failure",
            )

    @staticmethod
    def _runtime_tool_names(conversation: Any) -> set[str] | None:
        """Return the runtime tool-name set, or None if not introspectable."""
        state = getattr(conversation, "state", None)
        agent = getattr(state, "agent", None) if state is not None else None
        if agent is None:
            return None
        try:
            tools_map = agent.tools_map
        except Exception:
            return None
        if not isinstance(tools_map, dict):
            return None
        return {str(name) for name in tools_map}

    def _require_clean_completion(self, conversation: Any, events: list[Any]) -> None:
        """Reject a non-clean terminal state that OpenHands does not raise for.

        Reaching `max_iteration_per_run` returns normally, transitions the
        conversation to ERROR, and emits
        `ConversationErrorEvent(code="MaxIterationsReached")`. Without this
        check it would look like a completion with no `FinishAction` and be
        misreported as a generic `sdk_failure`.
        """
        errors = [e for e in events if isinstance(e, ConversationErrorEvent)]
        latest = errors[-1] if errors else None
        if latest is not None:
            code = getattr(latest, "code", None)
            detail = getattr(latest, "detail", None) or code or "OpenHands run error"
            if code == "MaxIterationsReached":
                raise _OpenHandsError(str(detail), subtype="max_iterations")
            raise _OpenHandsError(
                f"{code}: {detail}",
                subtype=self._classify_error_code(code, detail),
            )

        status = self._execution_status(conversation)
        if status is not None and status != ConversationExecutionStatus.FINISHED:
            raise _OpenHandsError(
                f"OpenHands ended with unexpected execution status {status!r}",
                subtype="sdk_failure",
            )

    @staticmethod
    def _execution_status(conversation: Any) -> Any:
        """Return `conversation.state.execution_status`, or None if absent."""
        state = getattr(conversation, "state", None)
        return getattr(state, "execution_status", None) if state is not None else None

    @staticmethod
    def _classify_error_code(code: Any, detail: Any) -> HarnessStatus:
        """Map a `ConversationErrorEvent` code onto a terminal status.

        MCP/tool-execution failures are `tool_failure` (the corral endpoint
        failed); everything else is a generic `sdk_failure`. Deliberately
        narrower than "any mention of `connect`": a bare connection-error string
        also matches unrelated LLM-provider or proxy failures, which are not the
        corral tool surface and should stay `sdk_failure`.
        """
        text = f"{code} {detail}".casefold()
        if "mcp" in text or "tool execution" in text:
            return "tool_failure"
        return "sdk_failure"

    def _extract_finish_message(self, events: list[Any]) -> str:
        """Return the message from the most recent terminal `FinishAction`."""
        for event in reversed(events):
            if isinstance(event, ActionEvent) and isinstance(
                getattr(event, "action", None), FinishAction
            ):
                message = getattr(event.action, "message", "") or ""
                return message.strip()
        return ""

    def _record_usage(self, llm: Any, run: _RunState) -> None:
        """Map the OpenHands `LLM` metrics onto the base token-usage schema."""
        metrics = getattr(llm, "metrics", None)
        if metrics is None:
            return
        token_usages = getattr(metrics, "token_usages", None)
        if isinstance(token_usages, list):
            # OpenHands records one TokenUsage for every completion call. Treat
            # each SDK turn as one comparable LLM call, matching Claude's
            # `num_turns` and Codex's single `thread.turn(...)` accounting.
            run.metadata["sdk_turns"] = len(token_usages)
        normalized = self._usage(metrics)
        run.usage = {
            "input_tokens": normalized.input_tokens,
            "output_tokens": normalized.output_tokens,
            "reasoning_tokens": normalized.reasoning_tokens,
            "total_tokens": normalized.input_tokens + normalized.output_tokens,
        }
        cost = getattr(metrics, "accumulated_cost", None)
        if cost is not None:
            run.metadata["total_cost_usd"] = cost

    def _usage(
        self,
        raw_usage: Any,
        *,
        llm_calls: int = 0,
    ) -> AgentUsage:
        """Extract aggregate token counts from an OpenHands metrics object."""
        token_metrics = usage_field(raw_usage, "accumulated_token_usage", None)
        token_metrics = raw_usage if token_metrics is None else token_metrics
        return super()._usage(
            {
                "input_tokens": usage_field(
                    token_metrics,
                    "input_tokens",
                    usage_field(token_metrics, "prompt_tokens", 0),
                ),
                "output_tokens": usage_field(
                    token_metrics,
                    "output_tokens",
                    usage_field(token_metrics, "completion_tokens", 0),
                ),
                "reasoning_tokens": usage_field(
                    token_metrics,
                    "reasoning_tokens",
                    0,
                ),
            },
            llm_calls=llm_calls,
        )

    @staticmethod
    def _classify_error(exc: BaseException) -> HarnessStatus:
        """Classify an unexpected harness exception into a terminal status.

        MCP/tool failures are reported as `tool_failure` (the corral endpoint
        failed), everything else as a generic `sdk_failure`, so a broken
        benchmark run is not scored as a wrong model answer. Typed `MCPError`s
        are authoritative; the string fallback is deliberately restricted to
        MCP/tool-execution evidence, because a bare "connect" also matches
        unrelated LLM-provider or proxy connection errors.
        """
        if isinstance(exc, MCPError):
            return "tool_failure"
        text = f"{type(exc).__name__}: {exc}".casefold()
        if "mcp" in text or "tool execution" in text:
            return "tool_failure"
        return "sdk_failure"

    def _result(
        self,
        run: _RunState,
        status: HarnessStatus,
        *,
        answer: str | None = None,
        error: str | None = None,
    ) -> HarnessRunResult:
        """Build a `HarnessRunResult` from the current run scratch state."""
        return HarnessRunResult(
            status=status,
            answer=answer,
            error=error,
            num_events=run.metadata.get("num_events"),
            usage=dict(run.usage),
            total_cost_usd=run.metadata.get("total_cost_usd"),
            metadata=dict(run.metadata),
        )

    def _fail(
        self,
        run: _RunState,
        status: HarnessStatus,
        error: str,
        exc: BaseException,
    ) -> str:
        """Record an infrastructure failure and return an error answer string."""
        run.messages.append(
            LiteLLMMessage(
                role="assistant",
                content=f"Error running OpenHands harness: {exc}",
                name="openhands-error",
            )
        )
        run.result = self._result(run, status, error=error)
        return f"Error solving the task: {error}"
