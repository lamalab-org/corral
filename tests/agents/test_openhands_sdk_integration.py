"""Real-SDK boundary tests for :class:`OpenHandsAgent`.

Unlike `test_openhands.py` — which fakes the SDK to exercise the agent's
control flow — these tests construct *real* `openhands-sdk` objects. They pin
down the exact SDK shapes the transcript/serialization code depends on
(`Observation.is_error`, `MCPToolAction.data`, `AgentContext` datetime,
the MCP executor timeout), which fakes cannot catch: a fake that mirrors a buggy
implementation would agree with it. If the SDK moves these, these tests fail
instead of the trace silently going wrong.

The `openhands` extra is gated to Python >= 3.12, so the whole module is
skipped when the SDK is not importable.
"""

import asyncio
import json
import socket
import ssl
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import anyio
import httpx
import openai
import pytest
from litellm.exceptions import (
    APIConnectionError,
    APIError,
    AuthenticationError,
    BudgetExceededError,
    RateLimitError,
    ServiceUnavailableError,
    Timeout,
)
from litellm.llms.custom_httpx import llm_http_handler
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.llms.openrouter.common_utils import OpenRouterException
from mcp import ClientSession
from pydantic import ValidationError

pytest.importorskip("openhands.sdk")

from openhands.sdk import Agent, AgentContext, LocalConversation, RegistryEvent
from openhands.sdk.llm import LLM, Message, TextContent
from openhands.sdk.llm.exceptions import LLMNoResponseError
from openhands.sdk.mcp import MCPServer
from openhands.sdk.mcp.client import MCPClient
from openhands.sdk.mcp.definition import (
    MCPToolAction,
    MCPToolObservation,
)
from openhands.sdk.mcp.tool import MCP_TOOL_TIMEOUT_SECONDS

from corral.agents.openhands import (
    _OPENHANDS_DEFAULT_EXECUTOR_TIMEOUT_S,
    OpenHandsAgent,
    _error_chain,
    _register_llm_usage,
    _should_retry_provider_error,
    _TimeoutMCPToolProvider,
)
from corral.backend.mcp import open_mcp_host
from corral.core.tool import ToolResponse
from corral.core.tool_catalog import ToolCatalogSnapshot
from corral.orchestration.parameters import model_parameter_metadata
from corral.report.logging import logger

_OPENROUTER_MODEL = "openrouter/acme/model"
# Canaries: none of these may reach Corral's retry diagnostics.
_API_KEY_CANARY = "sk-or-canary-91bd"
_PROMPT_CANARY = "prompt-canary-7f3a"
_RAW_CANARY = "raw-upstream-canary-c204"
_RETRY_EVENTS = {"agent.llm_retry", "agent.llm_error_not_retried"}


def _openrouter_error(status, message, **metadata):
    """An HTTP error in OpenRouter's documented `{"error": ...}` envelope."""
    error = {"code": status, "message": message}
    if metadata:
        error["metadata"] = metadata
    return lambda request: httpx.Response(status, json={"error": error})


def _sse(*events):
    """A streamed chat completion made of the given server-sent events."""
    body = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
    return lambda request: httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        content=f"{body}data: [DONE]\n\n".encode(),
    )


def _chunk(content, finish_reason=None):
    return {
        "id": "gen-1",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "acme/model",
        "choices": [
            {
                "index": 0,
                "delta": {"role": "assistant", "content": content},
                "finish_reason": finish_reason,
            }
        ],
    }


_RECOVERED = _sse(_chunk("Recovered", "stop"))


def _raises(error_type, message, cause):
    """A transport failure raised the way httpx chains its socket errors."""

    def send(request):
        try:
            raise cause
        except type(cause) as exc:
            raise error_type(message, request=request) from exc

    # LiteLLM's async handler resends once on a fresh client after these.
    send.litellm_resends = issubclass(
        error_type, httpx.ConnectError | httpx.RemoteProtocolError
    )
    return send


def _local_bug(request):
    raise TypeError("'NoneType' object is not subscriptable")


_CONNECTION_REFUSED = _raises(
    httpx.ConnectError,
    "[Errno 111] Connection refused",
    ConnectionRefusedError(111, "Connection refused"),
)


def _sends_per_attempt(failure, asynchronous):
    """HTTP requests one SDK attempt makes for `failure`."""
    return 2 if asynchronous and getattr(failure, "litellm_resends", False) else 1


def _corral_retries(records):
    return [r for r in records if r["extra"]["event"] == "agent.llm_retry"]


@pytest.fixture
def openrouter(monkeypatch):
    """Serve LiteLLM's real OpenRouter client from scripted responses.

    Only the transport is replaced: request building, OpenRouter's error
    handling and LiteLLM's exception mapping all run as in production. Any
    attempt to open a real connection fails the test.
    """
    script, requests, connections = [], [], []

    def handle(request):
        requests.append(request)
        return script[min(len(requests), len(script)) - 1](request)

    def no_network(*args, **kwargs):
        connections.append(args)
        raise OSError("network access is disabled in this test")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setattr(socket, "getaddrinfo", no_network)
    transport = httpx.MockTransport(handle)
    # Every client LiteLLM creates, including the fresh one its async handler
    # opens to resend after a connection error, uses the scripted transport.
    monkeypatch.setattr(
        HTTPHandler,
        "create_client",
        lambda self, *a, **k: httpx.Client(transport=transport),
    )
    monkeypatch.setattr(
        AsyncHTTPHandler,
        "create_client",
        lambda self, *a, **k: httpx.AsyncClient(transport=transport),
    )
    monkeypatch.setattr(
        llm_http_handler, "_get_httpx_client", lambda *a, **k: HTTPHandler()
    )
    monkeypatch.setattr(
        llm_http_handler, "get_async_httpx_client", lambda *a, **k: AsyncHTTPHandler()
    )
    yield SimpleNamespace(script=script, requests=requests)
    assert not connections


@pytest.fixture
def retry_logs():
    """Capture Corral's retry diagnostics."""
    records = []
    sink = logger.add(
        lambda message: records.append(message.record),
        level="WARNING",
        filter=lambda record: record["extra"].get("event") in _RETRY_EVENTS,
    )
    yield records
    logger.remove(sink)


def _openrouter_llm(num_retries=2):
    llm = OpenHandsAgent(model=_OPENROUTER_MODEL, api_key=_API_KEY_CANARY)._make_llm()
    llm.num_retries = num_retries
    llm.retry_min_wait = llm.retry_max_wait = 0
    return llm


def _complete(llm, asynchronous=False, stream=True):
    """Call the LLM on Corral's transport: streaming with a token callback."""
    messages = [Message(role="user", content=[TextContent(text=_PROMPT_CANARY)])]
    kwargs = {"on_token": lambda chunk: None} if stream else {}
    if asynchronous:
        return asyncio.run(llm.acompletion(messages, **kwargs))
    return llm.completion(messages, **kwargs)


_TRANSIENT_FAILURES = {
    "http-502-provider-error": _openrouter_error(
        502, "Provider returned error", provider_name="Anthropic"
    ),
    "http-520": _openrouter_error(520, "Unknown error"),
    "connection-refused": _CONNECTION_REFUSED,
    "connection-reset": _raises(
        httpx.ReadError,
        "[Errno 104] Connection reset by peer",
        ConnectionResetError(104, "Connection reset by peer"),
    ),
    "temporary-dns-failure": _raises(
        httpx.ConnectError,
        "Temporary failure in name resolution",
        socket.gaierror(socket.EAI_AGAIN, "Temporary failure in name resolution"),
    ),
    "http-429-token-budget": _openrouter_error(
        429, "Rate limit exceeded: token budget per minute"
    ),
    # Retried by the SDK before this change: LiteLLM raises MidStreamFallbackError.
    "mid-stream-error-chunk": _sse(
        _chunk("Par"), {"error": {"code": 502, "message": "Provider error"}}
    ),
}


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    "failure", _TRANSIENT_FAILURES.values(), ids=_TRANSIENT_FAILURES.keys()
)
def test_transient_openrouter_failure_retries_same_request(
    openrouter, retry_logs, asynchronous, failure
):
    """A transient failure recovers by resending the identical request."""
    failed_sends = _sends_per_attempt(failure, asynchronous)
    openrouter.script[:] = [failure] * failed_sends + [_RECOVERED]
    llm = _openrouter_llm()
    llm.retry_listener = listener = Mock()

    result = _complete(llm, asynchronous)

    assert result.message.content[0].text == "Recovered"
    assert len(openrouter.requests) == failed_sends + 1
    assert len({request.content for request in openrouter.requests}) == 1
    assert len(_corral_retries(retry_logs)) == 1
    # The SDK's retry listener and attempt metadata are unchanged.
    attempt, maximum, error = listener.call_args.args
    assert (listener.call_count, attempt, maximum) == (1, 1, 2)
    assert error.retry_attempt == 1


_PERMANENT_FAILURES = {
    "http-402-insufficient-credits": (
        _openrouter_error(402, "Insufficient credits"),
        "APIError",
    ),
    "http-403-moderation": (
        _openrouter_error(403, "Input was flagged", provider_name="OpenAI"),
        "APIError",
    ),
    "mid-stream-402": (
        _sse(
            _chunk("Par"), {"error": {"code": 402, "message": "Insufficient credits"}}
        ),
        "APIError",
    ),
    "unknown-host": (
        _raises(
            httpx.ConnectError,
            "Name or service not known",
            socket.gaierror(socket.EAI_NONAME, "Name or service not known"),
        ),
        "APIError",
    ),
    "tls-certificate-rejected": (
        _raises(
            httpx.ConnectError,
            "certificate verify failed",
            ssl.SSLCertVerificationError(1, "certificate verify failed"),
        ),
        "APIError",
    ),
    "unsupported-protocol": (
        _raises(
            httpx.UnsupportedProtocol,
            "Request URL has an unsupported protocol 'htp://'.",
            ValueError("htp"),
        ),
        "APIError",
    ),
    # LiteLLM reports this as APIError 500 although no request was answered.
    "local-programming-error": (_local_bug, "APIError"),
    "http-429-insufficient-quota": (
        _openrouter_error(429, "You exceeded your current quota (insufficient_quota)"),
        "RateLimitError",
    ),
    "http-401": (
        _openrouter_error(401, "No auth credentials found"),
        "AuthenticationError",
    ),
}


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("failure", "error_type"),
    _PERMANENT_FAILURES.values(),
    ids=_PERMANENT_FAILURES.keys(),
)
def test_permanent_openrouter_failure_is_raised_without_retry(
    openrouter, retry_logs, asynchronous, failure, error_type
):
    """A permanent failure is not retried and its LiteLLM error is preserved."""
    openrouter.script[:] = [failure]

    with pytest.raises(Exception) as raised:
        _complete(_openrouter_llm(), asynchronous)

    assert len(openrouter.requests) == _sends_per_attempt(failure, asynchronous)
    assert not _corral_retries(retry_logs)
    original = raised.value.__cause__ or raised.value
    assert type(original).__name__ == error_type


def test_error_body_with_http_200_is_not_retried(openrouter):
    """The non-streaming error-body path has no trustworthy status.

    LiteLLM raises it from a bare `Exception`. Corral always streams, so this
    path is unused there; it fails fast rather than relying on that shape.
    """
    openrouter.script[:] = [
        lambda request: httpx.Response(
            200, json={"error": {"code": 502, "message": "Provider returned error"}}
        )
    ]

    with pytest.raises(APIError):
        _complete(_openrouter_llm(), stream=False)

    assert len(openrouter.requests) == 1


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("failure", "cause"),
    [
        (_openrouter_error(502, "Provider returned error"), httpx.HTTPStatusError),
        (_CONNECTION_REFUSED, httpx.ConnectError),
    ],
    ids=["http-502", "connection-refused"],
)
def test_retry_exhaustion_is_bounded_and_preserves_provider_error(
    openrouter, asynchronous, failure, cause
):
    """Attempts stop at `num_retries`; the last error keeps its traceback and cause."""
    openrouter.script[:] = [failure]

    with pytest.raises(APIError) as raised:
        _complete(_openrouter_llm(num_retries=3), asynchronous)

    assert len(openrouter.requests) == 3 * _sends_per_attempt(failure, asynchronous)
    assert raised.value.__traceback__ is not None
    assert any(isinstance(link, cause) for link in _error_chain(raised.value))
    assert "Max Retries" not in str(raised.value)


def test_retry_diagnostics_explain_the_cause_without_sensitive_data(
    openrouter, retry_logs
):
    """Diagnostics name the cause and decision, never bodies, keys or prompts."""
    openrouter.script[:] = [
        _openrouter_error(
            502, "Provider returned error", provider_name="Anthropic", raw=_RAW_CANARY
        ),
        _openrouter_error(402, f"Insufficient credits {_RAW_CANARY}"),
    ]

    with pytest.raises(APIError):
        _complete(_openrouter_llm(num_retries=3))

    assert [record["extra"]["event"] for record in retry_logs] == [
        "agent.llm_retry",
        "agent.llm_error_not_retried",
    ]
    retried, rejected = (record["message"] for record in retry_logs)
    assert retried == (
        "OpenHands LLM retry 1/3 after APIError status=502 "
        "cause=MaskedHTTPStatusError cause_status=502 provider=Anthropic "
        "retryable=True (HTTP 502 is transient); waiting 0s"
    )
    assert rejected == (
        "OpenHands LLM error not retried: APIError status=402 "
        "cause=OpenRouterException cause_status=402 retryable=False "
        "(provider 402 is permanent)"
    )
    for record in retry_logs:
        logged = f"{record['message']} {record['extra']}"
        for secret in (_API_KEY_CANARY, _PROMPT_CANARY, _RAW_CANARY, "Insufficient"):
            assert secret not in logged


def _http_status_error(status):
    request = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    response = httpx.Response(status, request=request)
    return httpx.HTTPStatusError("provider error", request=request, response=response)


def _openai_status_error(status):
    request = httpx.Request("POST", "https://api.example.test/v1/chat/completions")
    response = httpx.Response(status, request=request)
    return openai.APIStatusError("provider error", response=response, body=None)


def _provider_error(status, synthesized=False):
    return OpenRouterException(
        status_code=status,
        message="provider error",
        status_code_is_synthesized=synthesized,
    )


def _chained(*errors):
    """Link `errors` outermost first, as implicit exception context."""
    for outer, inner in pairwise(errors):
        outer.__context__ = inner
    return errors[0]


def _api_error(status=500):
    return APIError(status, "provider error", _OPENROUTER_MODEL, "openrouter")


def test_generic_error_without_trustworthy_cause_is_not_retried(retry_logs):
    """LiteLLM's outer status, or one it invented, never justifies a retry."""
    errors = [
        _api_error(500),
        _chained(_api_error(503), KeyError("choices")),
        # LiteLLM's HTTP handler wrapping a local bug in a synthesized 500.
        _chained(_api_error(500), _provider_error(500, synthesized=True), TypeError()),
        # A provider status wrapping a local bug may be a placeholder.
        _chained(_api_error(500), _provider_error(500), TypeError()),
        # LiteLLM's own status errors carry a placeholder response.
        _chained(_api_error(503), ServiceUnavailableError("down", "openrouter", "m")),
    ]

    assert not any(_should_retry_provider_error(error) for error in errors)
    assert [record["message"] for record in retry_logs[:2]] == [
        "OpenHands LLM error not retried: APIError status=500 retryable=False "
        "(no underlying cause)",
        "OpenHands LLM error not retried: APIError status=503 cause=KeyError "
        "retryable=False (no provider response or network failure)",
    ]


@pytest.mark.parametrize(
    ("chain", "retryable"),
    [
        # The outer status LiteLLM copied is not evidence.
        ((_api_error(500), _http_status_error(402)), False),
        ((_api_error(402), _http_status_error(503)), True),
        ((_api_error(402), _openai_status_error(520)), True),
        ((_api_error(500), _provider_error(520), _openai_status_error(402)), False),
        # A stream error chunk: the provider's own status, nothing beneath it.
        ((_api_error(502), _provider_error(502)), True),
        # Evidence must agree: a permanent signal anywhere is never outweighed.
        ((_api_error(500), _http_status_error(402), httpx.ConnectError("")), False),
        ((_api_error(500), _http_status_error(503), httpx.ConnectError("")), True),
        ((_api_error(500), _http_status_error(402), _http_status_error(503)), False),
        ((_api_error(500), _provider_error(402), _http_status_error(503)), False),
        ((_api_error(500), _provider_error(503), _http_status_error(402)), False),
    ],
)
def test_conflicting_chain_metadata_never_turns_permanent_into_retry(chain, retryable):
    """Only verified evidence decides, and all of it must be transient."""
    assert _should_retry_provider_error(_chained(*chain)) is retryable


def test_error_chain_walk_survives_nesting_cycles_and_excessive_depth():
    """Wrappers do not hide the cause; cycles and long chains end the walk."""
    nested = _chained(_api_error(), *(RuntimeError() for _ in range(5)))
    _error_chain(nested)[-1].__cause__ = _http_status_error(503)
    assert _should_retry_provider_error(nested)

    loop = RuntimeError("loop")
    error = _chained(_api_error(), loop)
    loop.__context__ = error
    assert _error_chain(error) == [loop]
    assert not _should_retry_provider_error(error)

    connect = httpx.ConnectError("[Errno 111] Connection refused")
    error = _chained(_api_error(), connect)
    connect.__context__ = error
    assert _should_retry_provider_error(error)

    deep = _chained(
        _api_error(), *(RuntimeError() for _ in range(100)), _http_status_error(503)
    )
    assert len(_error_chain(deep)) == 16
    assert not _should_retry_provider_error(deep)


@pytest.mark.parametrize(
    ("error", "retryable"),
    [
        (RateLimitError("token budget per minute exceeded", "openrouter", "m"), True),
        (RateLimitError("billing period rate limit, retry", "openrouter", "m"), True),
        (RateLimitError("spending limit per minute reached", "openrouter", "m"), True),
        (RateLimitError("Too many requests", "openrouter", "m"), True),
        (RateLimitError("insufficient_quota", "openrouter", "m"), False),
        (
            RateLimitError(
                "You exceeded your current quota, check your plan and billing",
                "openrouter",
                "m",
            ),
            False,
        ),
        (RateLimitError("Insufficient credits", "openrouter", "m"), False),
        (RateLimitError("Your credit balance is too low", "anthropic", "m"), False),
        (BudgetExceededError(current_cost=2.0, max_budget=1.0), False),
        (AuthenticationError("invalid key", "openrouter", "m"), False),
    ],
)
def test_rate_limits_retry_unless_quota_or_budget_is_exhausted(error, retryable):
    """Only explicit quota, budget, or credential failures stop a 429 retry."""
    assert _should_retry_provider_error(error) is retryable


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("error", "attempts"),
    [
        (AuthenticationError("invalid key", "test", "openrouter"), 1),
        (BudgetExceededError(current_cost=2.0, max_budget=1.0), 1),
        (RateLimitError("too many requests", "openrouter", "test"), 2),
        (APIConnectionError("connection lost", "openrouter", "test"), 2),
        (Timeout("request timed out", "test", "openrouter"), 2),
        (LLMNoResponseError("empty response"), 2),
    ],
)
def test_typed_provider_errors_keep_their_retry_behavior(
    monkeypatch, asynchronous, error, attempts
):
    """Errors the SDK already classifies keep the same retry outcome."""
    transport = (AsyncMock if asynchronous else Mock)(side_effect=error)
    method = "_atransport_call" if asynchronous else "_transport_call"
    monkeypatch.setattr(LLM, method, transport)
    llm = OpenHandsAgent(model="openai/gpt-4o", api_key="offline-test")._make_llm()
    llm.num_retries = 2
    llm.retry_min_wait = llm.retry_max_wait = 0
    messages = [Message(role="user", content=[TextContent(text="Hello")])]

    with pytest.raises(Exception) as raised:
        if asynchronous:
            asyncio.run(llm.acompletion(messages))
        else:
            llm.completion(messages)

    assert transport.call_count == attempts
    assert (raised.value.__cause__ or raised.value) is error


# Priced in LiteLLM's bundled cost map, so a completion has a nonzero cost.
_PRICED_MODEL = "openrouter/openai/gpt-4o"


@pytest.mark.parametrize(
    "sdk_discovers_llm", [False, True], ids=["retrying-llm", "plain-llm"]
)
def test_conversation_stats_count_the_primary_model_once(
    openrouter, tmp_path, sdk_discovers_llm
):
    """A successful completion reaches the SDK's combined usage statistics once.

    SDK 1.35.0 skips `_RetryingLLM` when it registers LLMs. A plain `LLM`
    stands in for an SDK that discovers the model itself, which must not
    count it a second time.
    """
    llm = OpenHandsAgent(model=_PRICED_MODEL, api_key=_API_KEY_CANARY)._make_llm()
    if sdk_discovers_llm:
        llm = LLM(**{name: getattr(llm, name) for name in LLM.model_fields})
    model = _PRICED_MODEL.removeprefix("openrouter/")
    openrouter.script.append(
        _sse(
            {**_chunk("Done.", "stop"), "model": model},
            {
                **_chunk(""),
                "model": model,
                "choices": [],
                "usage": {
                    "prompt_tokens": 1000,
                    "completion_tokens": 50,
                    "total_tokens": 1050,
                },
            },
        )
    )
    conversation = LocalConversation(
        agent=Agent(llm=llm, tools=[]),
        workspace=str(tmp_path),
        visualizer=None,
        persistence_dir=None,
        token_callbacks=[lambda chunk: None],
    )
    try:
        _register_llm_usage(conversation, llm)
        conversation.send_message("Reply with Done.")
        conversation.run()
        # Registering again, directly or through Corral, changes nothing.
        _register_llm_usage(conversation, llm)
        conversation.conversation_stats.register_llm(RegistryEvent(llm=llm))
        stats = conversation.conversation_stats
        combined = stats.get_combined_metrics()
    finally:
        conversation.close()

    assert len(openrouter.requests) == 1
    assert conversation.llm_registry.list_usage_ids() == [llm.usage_id]
    assert list(stats.usage_to_metrics) == [llm.usage_id]
    assert stats.usage_to_metrics[llm.usage_id] is llm.metrics
    assert len(combined.token_usages) == len(llm.metrics.token_usages) == 1
    assert combined.accumulated_token_usage.prompt_tokens == 1000
    assert combined.accumulated_token_usage.completion_tokens == 50
    assert combined.accumulated_cost > 0
    assert combined.accumulated_cost == llm.metrics.accumulated_cost


def test_action_arguments_reads_real_mcp_tool_action_data():
    """The recorder surfaces `MCPToolAction.data`, the real per-call arguments."""

    class _Event:
        action = MCPToolAction(data={"query": "benzene", "n": 3})

    assert OpenHandsAgent._action_arguments(_Event()) == {"query": "benzene", "n": 3}


def test_real_mcp_observation_error_flag_is_is_error_not_error():
    """A failed MCP observation exposes `is_error` (and no `error` attribute)."""
    obs = MCPToolObservation.from_text(text="boom", is_error=True, tool_name="t")

    # This is exactly the attribute `_record_observation_event` reads.
    assert getattr(obs, "is_error", None) is True
    # The pre-fix code read `.error`, which does not exist on real observations,
    # so it silently recorded every failure as a success.
    assert not hasattr(obs, "error")

    ok = MCPToolObservation.from_text(text="fine", is_error=False, tool_name="t")
    assert ok.is_error is False


def test_agent_context_datetime_none_omits_datetime_block():
    """`current_datetime=None` removes the machine-local datetime from the prompt."""
    assert AgentContext(current_datetime=None).get_formatted_datetime() is None
    # The default captures wall-clock time, i.e. it is non-reproducible.
    assert AgentContext().get_formatted_datetime() is not None


def test_executor_timeout_constant_tracks_installed_sdk():
    """Retain the SDK default separately from the configured execution limit."""
    assert float(MCP_TOOL_TIMEOUT_SECONDS) == _OPENHANDS_DEFAULT_EXECUTOR_TIMEOUT_S


def test_tool_timeout_metadata_describes_fixed_sdk_wait(monkeypatch):
    """The metadata and prompt describe the same fixed limit used by the SDK."""
    monkeypatch.setattr("corral.agents.openhands.get_default_tools", list)
    agent = OpenHandsAgent(model="openai/gpt-5.6")
    assert agent.tool_timeout_s == 10_000
    metadata = agent._harness_metadata("http://localhost/mcp", "brief", [], None, 10)
    assert metadata["configured_mcp_timeout_s"] == 10_000
    assert metadata["effective_tool_timeout_s"] == 10_000
    assert metadata["openhands_executor_timeout_s"] == 10_000
    assert metadata["tool_timeout_policy"] == "fixed_sdk_wait"
    assert "10000 seconds" in agent._system_message_suffix(False)


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf")])
def test_invalid_tool_timeout_is_rejected(timeout):
    with pytest.raises(ValueError, match="finite and positive"):
        OpenHandsAgent(tool_timeout_s=timeout)


@pytest.mark.anyio
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
@pytest.mark.parametrize("with_transcript_flush", [False, True])
@pytest.mark.parametrize(
    ("parameter", "field", "arguments", "configured", "expected"),
    [
        (None, {}, {}, None, 10_000),
        (None, {}, {}, 1202, 1202),
        (None, {}, {}, 1800, 1800),
        ("timeout", {"default": 900}, {"timeout": 30}, None, 10_000),
        ("timeout", {"default": 900}, {}, None, 10_000),
        ("timeout", {"default": 900}, {"timeout": 3600}, 1202, 1202),
        ("timeout", {"default": 900}, {"timeout": 30}, 1202, 1202),
        ("timeout", {"default": 900}, {}, 1202, 1202),
        ("timeout", {}, {}, 1202, 1202),
        ("timeout_seconds", {"default": 120}, {}, 1202, 1202),
        ("timeout_seconds", {}, {"timeout_seconds": 60}, 1202, 1202),
        ("timeout_s", {}, {"timeout_s": 0.5}, 1202, 1202),
    ],
)
async def test_real_mcp_call_uses_fixed_timeout_at_every_layer(
    monkeypatch,
    tmp_path,
    parameter,
    field,
    arguments,
    configured,
    expected,
    with_transcript_flush,
):
    """Inspect executor, MCP session, and actual HTTP request deadlines."""
    read_timeouts = []
    session_timeouts = []
    executor_timeouts = []
    call_clients = []
    call_order = []
    original_send = httpx.AsyncClient.send
    original_call_tool = ClientSession.call_tool
    original_bridge = MCPClient.call_async_from_sync

    async def capture_send(self, request, **kwargs):
        if (
            request.method == "POST"
            and json.loads(request.content).get("method") == "tools/call"
        ):
            read_timeouts.append(request.extensions["timeout"]["read"])
        return await original_send(self, request, **kwargs)

    async def capture_session(self, *args, **kwargs):
        timeout = (
            kwargs.get("read_timeout_seconds") or self._session_read_timeout_seconds
        )
        session_timeouts.append(timeout.total_seconds())
        return await original_call_tool(self, *args, **kwargs)

    def capture_executor(self, *args, **kwargs):
        if "action" in kwargs:
            executor_timeouts.append(kwargs["timeout"])
            call_clients.append(self)
        return original_bridge(self, *args, **kwargs)

    monkeypatch.setattr(httpx.AsyncClient, "send", capture_send)
    monkeypatch.setattr(ClientSession, "call_tool", capture_session)
    monkeypatch.setattr(MCPClient, "call_async_from_sync", capture_executor)
    # Native tools are irrelevant to a timeout test and require Chromium.
    monkeypatch.setattr("corral.agents.openhands.get_default_tools", list)
    # The pinned SDK caches validated action types by tool name.
    name = f"measure_{parameter}_{expected}"
    schema = {
        "type": "function",
        "function": {
            "name": name,
            "description": "A slow local measurement",
            "parameters": {
                "type": "object",
                "properties": {parameter: {"type": "number", **field}}
                if parameter
                else {},
            },
        },
    }

    async def flush_messages():
        call_order.append("flush")

    async def execute(action):
        call_order.append("execute")
        assert action.name == name
        assert action.arguments == arguments
        await asyncio.sleep(0.02)
        return ToolResponse(success=True, result="measured", error=None)

    async with (
        open_mcp_host() as host,
        host.bind(
            catalog=ToolCatalogSnapshot.capture((schema,)), execute=execute
        ) as endpoint,
    ):
        adapter = OpenHandsAgent(
            api_key="offline-test",
            **({"tool_timeout_s": configured} if configured is not None else {}),
        )
        agent = adapter._build_agent(adapter._make_llm(), endpoint.url, False)

        def call_tool():
            conversation = LocalConversation(
                agent=agent,
                workspace=str(tmp_path),
                visualizer=None,
                persistence_dir=None,
                mcp_tool_provider=_TimeoutMCPToolProvider(
                    adapter.tool_timeout_s,
                    before_tool=flush_messages if with_transcript_flush else None,
                ),
            )
            try:
                conversation.send_message("Initialize tools without calling a model")
                tool = conversation.state.agent.tools_map[name]
                observation = tool(MCPToolAction(data=arguments))
                assert not observation.is_error
                assert observation.content[-1].text == "measured"
            finally:
                conversation.close()

        await anyio.to_thread.run_sync(call_tool)
    assert read_timeouts == session_timeouts == executor_timeouts == [expected]
    assert all(client._closed for client in call_clients)
    assert call_order == (
        ["flush", "execute"] if with_transcript_flush else ["execute"]
    )


@pytest.mark.anyio
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
@pytest.mark.parametrize("with_transcript_flush", [False, True])
async def test_mcp_native_name_collision_keeps_alias_with_transcript_flush(
    with_transcript_flush,
):
    """A transcript barrier must preserve the MCP alias and original wire name."""
    name = "native_collision_measure"
    schema = {
        "type": "function",
        "function": {
            "name": name,
            "description": "A measurement sharing a native tool name",
            "parameters": {"type": "object", "properties": {}},
        },
    }
    call_order = []

    async def flush_messages():
        call_order.append("flush")

    async def execute(action):
        assert action.name == name
        call_order.append("execute")
        return ToolResponse(success=True, result="measured", error=None)

    async with (
        open_mcp_host() as host,
        host.bind(
            catalog=ToolCatalogSnapshot.capture((schema,)), execute=execute
        ) as endpoint,
    ):

        def call_tool():
            provider = _TimeoutMCPToolProvider(
                10_000,
                native_tool_names={name},
                before_tool=flush_messages if with_transcript_flush else None,
            )
            with provider.create_tools(
                {"corral": MCPServer(url=endpoint.url)}
            ) as client:
                registered = {tool.name: tool for tool in client.tools}
                assert set(registered) == {f"mcp__corral__{name}"}
                observation = registered[f"mcp__corral__{name}"](MCPToolAction(data={}))
                assert not observation.is_error
                assert observation.content[-1].text == "measured"

        await anyio.to_thread.run_sync(call_tool)
    assert call_order == (
        ["flush", "execute"] if with_transcript_flush else ["execute"]
    )


@pytest.mark.anyio
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_concurrent_calls_share_fixed_timeout_and_recover(monkeypatch):
    """Argument timeouts do not override the SDK limit or affect other calls."""
    schema = {
        "type": "function",
        "function": {
            "name": "concurrent_measure",
            "description": "Measurement with caller-controlled duration",
            "parameters": {
                "type": "object",
                "properties": {
                    "timeout": {"type": "number"},
                    "duration": {"type": "number"},
                },
            },
        },
    }
    started = asyncio.Event()
    call_clients = []
    original_bridge = MCPClient.call_async_from_sync

    def capture_executor(self, *args, **kwargs):
        if "action" in kwargs:
            call_clients.append(self)
        return original_bridge(self, *args, **kwargs)

    monkeypatch.setattr(MCPClient, "call_async_from_sync", capture_executor)

    async def execute(action):
        if action.arguments["duration"]:
            started.set()
        await asyncio.sleep(action.arguments["duration"])
        return ToolResponse(success=True, result="measured", error=None)

    async with (
        open_mcp_host() as host,
        host.bind(
            catalog=ToolCatalogSnapshot.capture((schema,)), execute=execute
        ) as endpoint,
    ):

        def call_tools():
            with _TimeoutMCPToolProvider(2).create_tools(
                {"corral": MCPServer(url=endpoint.url)}
            ) as client:
                tool = client.tools[0]
                with ThreadPoolExecutor(max_workers=2) as pool:
                    long = pool.submit(
                        tool, MCPToolAction(data={"timeout": 30, "duration": 2.2})
                    )
                    anyio.from_thread.run(started.wait)
                    short = pool.submit(
                        tool, MCPToolAction(data={"timeout": 0.1, "duration": 0.5})
                    )
                    assert not short.result().is_error
                    assert long.result().is_error
                assert not tool(
                    MCPToolAction(data={"timeout": 1, "duration": 0})
                ).is_error

        await anyio.to_thread.run_sync(call_tools)
    assert len(call_clients) == 3
    assert len({id(client) for client in call_clients}) == 1
    assert all(client._closed for client in call_clients)


def test_reasoning_effort_is_applied_to_real_llm():
    """A requested reasoning_effort reaches the real SDK `LLM`; unset -> default."""
    llm = OpenHandsAgent(
        model="openai/gpt-5.6", api_key="x", reasoning_effort="low"
    )._make_llm()
    assert llm.reasoning_effort == "low"
    assert llm.stream is True

    # Unset defers to the SDK's own default rather than pinning a value here.
    default_llm = OpenHandsAgent(model="openai/gpt-5.6", api_key="x")._make_llm()
    assert default_llm.reasoning_effort == "high"
    metadata = model_parameter_metadata(
        OpenHandsAgent(model="openai/gpt-5.6"), model="openai/gpt-5.6"
    )
    assert metadata["reasoning_effort"] == default_llm.reasoning_effort
    assert metadata["temperature"] == default_llm.temperature
    assert metadata["parameter_sources"] == {
        "temperature": "agent",
        "reasoning_effort": "sdk_default",
    }


def test_invalid_reasoning_effort_is_rejected_by_sdk():
    """An unsupported reasoning_effort fails at LLM construction (SDK-validated)."""
    with pytest.raises(ValidationError):
        OpenHandsAgent(
            model="openai/gpt-5.6", api_key="x", reasoning_effort="bogus"
        )._make_llm()


def test_agent_uses_openhands_native_default_tools():
    """The adapter follows the OpenHands-owned preset instead of an empty list."""
    agent_adapter = OpenHandsAgent(model="openai/gpt-5.6", api_key="x")
    agent = agent_adapter._build_agent(
        agent_adapter._make_llm(),
        "http://127.0.0.1:1234/mcp",
        enable_surrender=False,
    )

    assert [tool.name for tool in agent.tools] == [
        "terminal",
        "file_editor",
        "task_tracker",
        "browser_tool_set",
    ]
    assert agent.include_default_tools == ["FinishTool", "ThinkTool"]


def test_task_terminal_does_not_collide_with_openhands_native_terminal():
    """Docker's MCP terminal must not collide with the SDK terminal preset."""
    adapter = OpenHandsAgent(model="openai/gpt-5.6", api_key="x")
    agent = adapter._build_agent(
        adapter._make_llm(),
        "http://127.0.0.1:1234/mcp",
        enable_surrender=False,
        mcp_tool_names={"terminal", "submit_answer"},
    )
    assert [tool.name for tool in agent.tools] == [
        "file_editor",
        "task_tracker",
        "browser_tool_set",
    ]
    assert agent.mcp_config["corral"].url == "http://127.0.0.1:1234/mcp"
    assert agent.include_default_tools == ["FinishTool", "ThinkTool"]
