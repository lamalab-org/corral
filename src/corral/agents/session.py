"""Agent sessions bound to trusted authors and filtered execution contexts."""

from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
import threading
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable
from uuid import NAMESPACE_URL, uuid4, uuid5

import anyio

from corral.agents._transcript import event_clock
from corral.agents.hooks import AgentHooks, HookContext, HookPoint
from corral.agents.schema import AgentOutcome, AgentUsage
from corral.agents.usage import usage_from_mapping
from corral.core.actors import ActorRef
from corral.core.commit import Commit, CommitRequest
from corral.core.context import AgentContext, AgentContextResolver
from corral.core.events import (
    AgentCompleted,
    AgentSpawned,
    AgentStarted,
    AgentStateUpdated,
    AgentTurnRecorded,
    ContextImported,
    ParallelGroupCompleted,
    RuntimeUpdate,
    SubmissionAccepted,
    TaskConfigured,
    ToolCompleted,
    ToolFailed,
    ToolStarted,
    UsageDelta,
    WorkspaceDelta,
)
from corral.core.state import ExecutionState, UsageState
from corral.core.tool import ToolConnection, ToolResponse
from corral.core.tool_catalog import ToolCatalogSnapshot
from corral.core.transition import (
    ToolEffects,
    ToolRecoveryPending,
    environment_operations,
    execute_action,
    is_surrender_answer,
    propose_action,
    surrender_enabled,
)
from corral.core.workspace import WorkspaceState
from corral.observability import record_commit_safely
from corral.persistence import CommitConflictError
from corral.persistence.artifacts import iter_blob_refs
from corral.runtime import permissions
from corral.runtime.evaluation_awareness import prepend_evaluation_notice

if TYPE_CHECKING:
    from collections.abc import Iterator

    from pydantic import JsonValue

    from corral.backend.mcp import MCPHost
    from corral.core.action import Action
    from corral.core.environment import Environment
    from corral.observability import ObservationContext, Observer
    from corral.persistence import CommitStore

_HOOK_STATE_NAMESPACE = "hooks"


@runtime_checkable
class Agent(Protocol):
    async def run_session(self, session: AgentSession) -> AgentOutcome: ...


INSPECT_SUBAGENT_TOOL_NAME = "inspect_subagent"


@dataclass(frozen=True, slots=True)
class AgentSessionCapabilities:
    """Opt-in model-facing capabilities supplied by the session runtime."""

    inspect_subagents: bool = False
    native_workspace: bool = False
    local_native_workspace: bool = False

    def to_metadata(self) -> dict[str, bool]:
        return {
            "inspect_subagents": self.inspect_subagents,
            **({"native_workspace": True} if self.native_workspace else {}),
            **({"local_native_workspace": True} if self.local_native_workspace else {}),
        }

    @classmethod
    def from_value(cls, value: object) -> AgentSessionCapabilities:
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        if isinstance(value, Mapping):
            unknown = set(value) - {
                "inspect_subagents",
                "native_workspace",
                "local_native_workspace",
            }
            if unknown:
                raise ValueError(
                    f"unknown AgentSession capabilities: {sorted(unknown)}"
                )
            enabled = value.get("inspect_subagents", False)
            if not isinstance(enabled, bool):
                raise TypeError("inspect_subagents capability must be a boolean")
            native_workspace = value.get("native_workspace", False)
            if not isinstance(native_workspace, bool):
                raise TypeError("native_workspace capability must be a boolean")
            local_native_workspace = value.get("local_native_workspace", False)
            if not isinstance(local_native_workspace, bool):
                raise TypeError("local_native_workspace capability must be a boolean")
            return cls(
                inspect_subagents=enabled,
                native_workspace=native_workspace,
                local_native_workspace=local_native_workspace,
            )
        raise TypeError(
            "session_capabilities must be AgentSessionCapabilities or a mapping"
        )


def agent_session_capabilities(agent: Agent | None) -> AgentSessionCapabilities:
    """Resolve the declarative capabilities requested by an agent class."""
    return AgentSessionCapabilities.from_value(
        None if agent is None else getattr(agent, "session_capabilities", None)
    )


def inspect_subagent_tool() -> dict[str, Any]:
    """Return the model-facing schema for authorized child-run inspection."""
    return {
        "type": "function",
        "function": {
            "name": INSPECT_SUBAGENT_TOOL_NAME,
            "description": (
                "Inspect the conversation and tool activity of a child or descendant subagent that this agent is authorized to inspect.\n"
                "Use this only when the normal subagent result needs investigation."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "child_run_id": {
                        "type": "string",
                        "description": "The child run identifier returned by delegation.",
                    },
                    "include_commits": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "Include recent authored commit records when permitted; "
                            "unavailable in Docker workers."
                        ),
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 100,
                        "default": 25,
                        "description": (
                            "Maximum recent messages, actions, invocations, and "
                            "optional commits to return."
                        ),
                    },
                },
                "required": ["child_run_id"],
                "additionalProperties": False,
            },
        },
    }


@dataclass(frozen=True, slots=True)
class SubagentTrace:
    context: AgentContext
    commits: tuple[Commit, ...]


def _json_value(value: Any) -> JsonValue:
    return json.loads(json.dumps(value, allow_nan=False, default=str))


class AgentSession:
    """Authorized view and append capability for one concrete agent run."""

    def __init__(
        self,
        environment: Environment,
        state: ExecutionState,
        *,
        actor: ActorRef,
        state_store: CommitStore,
        branch_id: str = "main",
        runtime_actor: ActorRef | None = None,
        last_score: Mapping[str, Any] | None = None,
        previous_state: ExecutionState | None = None,
        max_iterations: int | None = None,
        observer: Observer | None = None,
        observation_context: ObservationContext | None = None,
        hooks: AgentHooks | None = None,
        agent: Agent | None = None,
        require_submission: bool = True,
        capabilities: AgentSessionCapabilities | Mapping[str, Any] | None = None,
        mcp_host: MCPHost | None = None,
    ) -> None:
        if actor.kind != "agent":
            raise ValueError("AgentSession must be bound to an agent ActorRef")
        if state.execution_id != (state_store.execution_id or state.execution_id):
            raise ValueError("session projection and commit store execution differ")
        self.environment = environment
        self.mcp_host = mcp_host
        self.execution_id = state.execution_id
        self.execution_workspace = environment.workspace_path
        self.actor = actor
        self.runtime_actor = runtime_actor or ActorRef(
            kind="runtime",
            actor_id="corral",
            run_id=f"runtime:{self.execution_id}",
        )
        self.state_store = state_store
        self.branch_id = branch_id
        self._bound_store = state_store.bind(
            actor, branch_id=branch_id, execution_id=self.execution_id
        )
        self.observer = observer
        self.observation_context = observation_context
        self._hooks = hooks
        self._hook_agent = agent
        self._require_submission = require_submission
        requested_capabilities = (
            agent_session_capabilities(agent)
            if capabilities is None
            else AgentSessionCapabilities.from_value(capabilities)
        )
        projected_run = state.agent_runs.get(actor.run_id)
        projected_capabilities = (
            None
            if projected_run is None
            else projected_run.metadata.get("session_capabilities")
        )
        if projected_capabilities is None:
            self.capabilities = requested_capabilities
        else:
            persisted_capabilities = AgentSessionCapabilities.from_value(
                projected_capabilities
            )
            if (
                capabilities is not None or agent is not None
            ) and persisted_capabilities != requested_capabilities:
                raise ValueError(
                    "session capabilities differ from the registered agent run"
                )
            self.capabilities = persisted_capabilities
        if not environment.current_task.allow_previous_attempt_context:
            previous_state = None
            last_score = None
        self.previous_state = previous_state
        self._last_score = _json_value(last_score) if last_score is not None else None
        self._max_iterations = max_iterations
        self._delegated_iteration_limit: ContextVar[int | None] = ContextVar(
            f"corral_delegate_budget_{id(self)}", default=None
        )
        self._checkpoint_owner = self
        self._checkpoint_lock = anyio.Lock()
        self._action_lock = anyio.Lock()
        self._record_lock = anyio.Lock()
        self._event_index: int | None = None
        self._tool_connection: ContextVar[ToolConnection | None] = ContextVar(
            f"corral_tool_connection_{id(self)}", default=None
        )
        self._resolver = AgentContextResolver()
        self.state = state
        self._last_observed_hash = state.through_commit_hash
        self._context = self._resolver.for_agent(state, actor.run_id)
        self._initial_message_count = len(self._context.messages)
        self._tool_catalog = environment.validate_state_tool_catalog(state)
        self._subagent_tasks: dict[str, asyncio.Task[AgentOutcome]] = {}
        self._subagent_outcomes: dict[str, AgentOutcome] = {}
        self._observed_subagents: set[str] = set()

    async def _notify(self, commit: Commit) -> None:
        if self.observer is None:
            return

        record_commit_safely(
            self.observer,
            commit,
            context=self.observation_context,
        )

    async def _refresh(self, *, observed_hash: str | None = None) -> ExecutionState:
        self.state = await self.state_store.materialize(self.branch_id)
        if observed_hash is not None:
            self._last_observed_hash = observed_hash
        self._context = self._resolver.for_agent(self.state, self.actor.run_id)
        return self.state

    async def _append_agent(self, event: Any, request_id: str) -> Commit:
        # SDK callbacks and MCP proposals share this writer. Only persistence
        # is serialized; tool executions can still overlap.
        async with self._record_lock:
            return await self._append_agent_ordered(event, request_id)

    async def _append_agent_ordered(self, event: Any, request_id: str) -> Commit:
        occurred_at = None
        if isinstance(event, AgentTurnRecorded):
            if self._event_index is None:
                # Metadata-only SDK lifecycle events also consume indexes.
                # Recover from the ledger, including those absent from history.
                history = await self.state_store.trace_commits(
                    self.actor.run_id, branch_id=self.branch_id
                )
                self._event_index = (
                    max(
                        (
                            commit.event.metadata.get("chronology", {}).get(
                                "event_index", -1
                            )
                            for commit in history
                            if isinstance(commit.event, AgentTurnRecorded)
                        ),
                        default=-1,
                    )
                    + 1
                )
            clock = dict(
                event.messages[0].get("chronology", {})
                if event.messages
                else event.metadata.get("chronology", {})
            )
            if not clock:
                clock = event_clock()
            clock.update(event_index=self._event_index, agent_run_id=self.actor.run_id)
            self._event_index += 1
            occurred_at = datetime.fromisoformat(clock["occurred_at"])
            event = AgentTurnRecorded.model_validate(
                {
                    **event.model_dump(mode="json"),
                    "messages": tuple(
                        {
                            **message,
                            "chronology": {
                                **clock,
                                **message.get("chronology", {}),
                                "event_index": clock["event_index"],
                                "agent_run_id": self.actor.run_id,
                            },
                        }
                        for message in event.messages
                    ),
                    "metadata": {**event.metadata, "chronology": clock},
                }
            )
        commit = await self._bound_store.append(
            CommitRequest(
                request_id=request_id,
                execution_id=self.execution_id,
                branch_id=self.branch_id,
                based_on_hash=self._last_observed_hash,
                author=self.actor,
                event=event,
                occurred_at=occurred_at,
            )
        )
        await self._notify(commit)
        await self._refresh(observed_hash=commit.hash)
        return commit

    async def _append_runtime(
        self,
        event: Any,
        request_id: str,
        *,
        based_on_hash: str | None = None,
    ) -> Commit:
        clock = event_clock()
        commit = await self.state_store.bind(
            self.runtime_actor,
            branch_id=self.branch_id,
            execution_id=self.execution_id,
        ).append(
            CommitRequest(
                request_id=request_id,
                execution_id=self.execution_id,
                branch_id=self.branch_id,
                based_on_hash=based_on_hash or self._last_observed_hash,
                author=self.runtime_actor,
                event=event,
                occurred_at=datetime.fromisoformat(clock["occurred_at"]),
            )
        )
        await self._notify(commit)
        return commit

    @property
    def context(self) -> AgentContext:
        return self._context

    @property
    def messages(self) -> tuple[Mapping[str, JsonValue], ...]:
        return self._context.messages

    @property
    def examples(self) -> tuple[Any, ...]:
        raw = self.state.task.scaffold.get("examples") or ()
        return tuple(raw) if isinstance(raw, list | tuple) else (raw,)

    @property
    def iteration_limit(self) -> int:
        delegated = self._delegated_iteration_limit.get()
        if delegated is not None:
            return delegated
        if self._max_iterations is None:
            raise RuntimeError("AgentSession has no max_iterations budget")
        if self._max_iterations < 1:
            raise ValueError("AgentSession max_iterations must be at least 1")
        return self._max_iterations

    @property
    def prompt(self) -> str | list[dict[str, Any]]:
        prompt = self.state.task.metadata.get("prompt")
        resolved = (
            prompt
            if isinstance(prompt, str | list)
            else self.environment.get_task_prompt(self.state)
        )
        if self.state.task.scaffold.get("evaluation_awareness", "off") == "on":
            resolved = prepend_evaluation_notice(resolved, self.iteration_limit)
        handoff = self._context.agent_run.handoff
        if handoff is None:
            return resolved
        handoff_text = handoff if isinstance(handoff, str) else json.dumps(handoff)
        if isinstance(resolved, str):
            return f"{resolved}\n\nSubagent handoff:\n{handoff_text}"
        return [
            *resolved,
            {"role": "user", "content": f"Subagent handoff:\n{handoff_text}"},
        ]

    @property
    def task_id(self) -> str:
        value = self.state.task.metadata.get("id")
        return value if isinstance(value, str) and value else self.execution_id

    @property
    def tool_catalog(self) -> ToolCatalogSnapshot:
        """The environment catalog plus this session's enabled actions."""
        if not self.capabilities.inspect_subagents:
            return self._tool_catalog
        tools = list(self._tool_catalog.detached_tools())
        names = {str(tool.get("function", {}).get("name", "")) for tool in tools}
        if INSPECT_SUBAGENT_TOOL_NAME in names:
            raise ValueError(
                f"{INSPECT_SUBAGENT_TOOL_NAME!r} is reserved for AgentSession"
            )
        tools.append(inspect_subagent_tool())
        return ToolCatalogSnapshot.capture(tools)

    @property
    def tools(self) -> tuple[dict[str, Any], ...]:
        return self.tool_catalog.detached_tools()

    @property
    def tool_connection(self) -> ToolConnection:
        """Access details supplied by the runtime for the current invocation."""
        return self._tool_connection.get() or ToolConnection()

    @contextmanager
    def bind_tool_connection(self, connection: ToolConnection) -> Iterator[None]:
        """Bind runtime access details without owning transport resources.

        Context-local binding lets delegates share the session while using
        different transports, and restores the caller's connection on exit.
        """
        token = self._tool_connection.set(connection)
        try:
            yield
        finally:
            self._tool_connection.reset(token)

    @property
    def workspace(self) -> str | None:
        return self.execution_workspace

    @property
    def native_sandbox_disabled(self) -> bool:
        """Explicit Docker ablation policy; local execution keeps SDK defaults."""
        return permissions.guardrails_disabled()

    @property
    def native_tool_workspace(self) -> str | None:
        """Shared task workspace for native tools under the launch policy."""
        if (
            permissions.enabled()
            or self.native_sandbox_disabled
            or self.capabilities.local_native_workspace
        ) and self.capabilities.native_workspace:
            return self.workspace
        return None

    async def execute_denario_code(self, *, arguments: dict) -> dict:
        """Run the SDK executor in the trial workspace under the launch policy."""
        from corral.agents.denario._executor import (
            DenarioCodeExecutor,
            execute_local_code,
        )

        workspace = self.native_tool_workspace
        if workspace is None:
            raise PermissionError("Denario code execution requires a native workspace")
        if not permissions.enabled():
            return await execute_local_code(workspace, arguments)
        cancel = threading.Event()
        worker = asyncio.create_task(
            asyncio.to_thread(
                permissions.run_worker,
                "tool",
                (DenarioCodeExecutor, arguments),
                workspace,
                workspace_access="read_write",
                share_workspace_outputs=True,
                cancel=cancel,
            )
        )
        try:
            return (await asyncio.shield(worker))["content"]
        except asyncio.CancelledError:
            cancel.set()
            with anyio.CancelScope(shield=True):
                await asyncio.gather(worker, return_exceptions=True)
            raise

    async def _capture_native_workspace(self) -> None:
        """Checkpoint direct SDK writes without scheduling them for replay."""
        if self.native_tool_workspace is None:
            return
        async with self._action_lock:
            await self._refresh()
            # Submission already captured the final workspace through its MCP
            # action. Buffered SDK transcripts can arrive after that boundary.
            if self.state.is_terminal:
                return
            previous = self.state.workspace
            workspace = await anyio.to_thread.run_sync(
                lambda: self.environment.capture_workspace(previous)
            )
            if (
                workspace.files == previous.files
                and workspace.artifacts == previous.artifacts
            ):
                return
            commit = await self._append_runtime(
                TaskConfigured(
                    status="Native SDK workspace changes captured",
                    workspace_delta=WorkspaceDelta.from_workspace(workspace),
                    expected_workspace_revision=previous.revision,
                ),
                f"agent:{self.actor.run_id}:native-workspace:{uuid4()}",
            )
            await self._refresh(observed_hash=commit.hash)

    @property
    def previous_evaluation(self) -> Mapping[str, Any] | None:
        return dict(self._last_score) if isinstance(self._last_score, Mapping) else None

    @property
    def model_name(self) -> str | None:
        value = self.state.task.model.get("name")
        return value if isinstance(value, str) else None

    @property
    def previous_commit_hash(self) -> str | None:
        return (
            self.previous_state.through_commit_hash
            if self.previous_state is not None
            else None
        )

    @property
    def previous_messages(self) -> tuple[Mapping[str, JsonValue], ...]:
        """The same agent's prior conversation, without the prior projection."""
        if self.previous_state is None:
            return ()
        run = next(
            (
                candidate
                for candidate in self.previous_state.agent_runs.values()
                if candidate.actor_id == self.actor.actor_id
            ),
            None,
        )
        if run is None:
            return ()
        return self.previous_state.conversations.get(run.run_id, ())

    def _run_state(
        self, state: ExecutionState, *, previous: bool
    ) -> Mapping[str, Mapping[str, JsonValue]] | None:
        run = state.agent_runs.get(self.actor.run_id)
        if run is None and previous:
            run = next(
                (
                    candidate
                    for candidate in state.agent_runs.values()
                    if candidate.actor_id == self.actor.actor_id
                ),
                None,
            )
        return None if run is None else run.algorithm_state

    def get_agent_state(
        self, namespace: str, *, previous: bool = False
    ) -> Mapping[str, JsonValue] | None:
        if not namespace:
            raise ValueError("agent-state namespace cannot be empty")
        source = self.previous_state if previous else self.state
        if source is None:
            return None
        namespaces = self._run_state(source, previous=previous)
        value = None if namespaces is None else namespaces.get(namespace)
        return dict(value) if isinstance(value, Mapping) else None

    async def set_agent_state(self, namespace: str, value: Mapping[str, Any]) -> None:
        if not namespace:
            raise ValueError("agent-state namespace cannot be empty")
        detached = _json_value(value)
        if not isinstance(detached, Mapping):
            raise TypeError("agent-state namespace must be a JSON object")
        await self._append_agent(
            AgentStateUpdated(namespace=namespace, value=detached),
            f"agent:{self.actor.run_id}:state:{namespace}:{uuid4()}",
        )

    @property
    def surrender_allowed(self) -> bool:
        return surrender_enabled(self.state)

    @property
    def submission(self) -> str | None:
        return self.state.submission

    @property
    def submission_status(self) -> str | None:
        return self.state.runtime.status if self.state.submission is not None else None

    async def record_messages(
        self,
        raw_messages: Sequence[Mapping[str, Any]],
        *,
        usage: Mapping[str, Any] | None = None,
        llm_calls: int = 1,
    ) -> None:
        """Commit provider messages, retaining tools executed by the SDK.

        Corral tools already have authored action/result commits. SDK tools
        remain transcript-only so recovery never tries to execute them.
        """
        messages: list[Mapping[str, JsonValue]] = []
        native_calls = {
            call["id"]: call["function"]["name"]
            for message in self.messages
            if message.get("sdk_native")
            for call in message.get("tool_calls", ())
        }
        task_tools = {tool["function"]["name"] for tool in self.tools}
        native_results = {
            message.get("tool_call_id")
            for message in self.messages
            if message.get("sdk_native") and message.get("role") == "tool"
        }

        async def record_sdk_lifecycle(message):
            clock = message.get("chronology")
            if not clock:
                return
            # Keep MCP SDK identity/timing without duplicating runtime tool
            # calls in the conversation or charging their usage twice.
            lifecycle = {
                key: value
                for key, value in message.items()
                if key
                in {
                    "tool_calls",
                    "tool_call_id",
                    "name",
                    "is_error",
                    "runtime_action_id",
                }
            }
            await self._append_agent(
                AgentTurnRecorded(
                    metadata={
                        "chronology": clock,
                        "sdk_tool_event": _json_value(lifecycle),
                    }
                ),
                f"agent:{self.actor.run_id}:sdk-event:{uuid4()}",
            )

        for raw in raw_messages:
            message = dict(raw)
            if message.get("tool_calls"):
                calls = [
                    call
                    for call in message["tool_calls"]
                    if message.get("sdk_native")
                    or (
                        call["function"]["name"] not in task_tools
                        and not call["function"]["name"].startswith("mcp__corral__")
                    )
                ]
                echoed = [call for call in message["tool_calls"] if call not in calls]
                if echoed:
                    await record_sdk_lifecycle({**message, "tool_calls": echoed})
                if message.get("chronology", {}).get("sdk"):
                    calls = [call for call in calls if call["id"] not in native_calls]
                if not calls:
                    continue
                message.update(tool_calls=calls, sdk_native=True)
                native_calls.update(
                    (call["id"], call["function"]["name"]) for call in calls
                )
            elif message.get("role") == "tool":
                if (
                    message.get("chronology", {}).get("sdk")
                    and message.get("tool_call_id") in native_results
                ):
                    continue
                name = native_calls.get(message.get("tool_call_id"))
                if name is None:
                    await record_sdk_lifecycle(message)
                    continue
                message.update(name=name, sdk_native=True)
                native_results.add(message.get("tool_call_id"))
            elif message.get("content") is None and not message.get("name"):
                continue
            detached = _json_value(message)
            if not isinstance(detached, Mapping):
                raise TypeError("a provider transcript message must be a JSON object")
            messages.append(detached)
        if not messages and usage is None:
            return
        normalized = usage_from_mapping(
            usage,
            llm_calls=llm_calls if usage is not None else 0,
        )
        # Keep native call/result boundaries visible to streaming observers.
        batches = (
            [(message,) for message in messages]
            if any(message.get("sdk_native") for message in messages)
            else [tuple(messages)]
        )
        for index, batch in enumerate(batches):
            await self._append_agent(
                AgentTurnRecorded(
                    messages=batch,
                    usage_delta=UsageDelta(
                        input_tokens=normalized.input_tokens if index == 0 else 0,
                        output_tokens=normalized.output_tokens if index == 0 else 0,
                        reasoning_tokens=normalized.reasoning_tokens
                        if index == 0
                        else 0,
                        llm_calls=normalized.llm_calls if index == 0 else 0,
                        tool_calls=sum(len(m.get("tool_calls", ())) for m in batch),
                    ),
                ),
                f"agent:{self.actor.run_id}:turn:{uuid4()}",
            )
        if any(m.get("sdk_native") and m.get("role") == "tool" for m in messages):
            await self._capture_native_workspace()

    async def record_message(
        self,
        raw: Mapping[str, Any],
        *,
        usage: Mapping[str, Any] | None = None,
        llm_calls: int = 1,
    ) -> None:
        await self.record_messages((raw,), usage=usage, llm_calls=llm_calls)

    async def run_hooks(
        self,
        hook_point: HookPoint | str,
        *,
        agent: Agent | None = None,
        hooks: AgentHooks | None = None,
        data: Mapping[str, Any] | None = None,
    ) -> HookContext:
        point = (
            hook_point if isinstance(hook_point, HookPoint) else HookPoint(hook_point)
        )
        selected_agent = agent or self._hook_agent
        if selected_agent is None:
            raise ValueError("running session hooks requires an agent")
        selected_hooks = self._hooks if hooks is None else hooks
        if selected_hooks is not None and not isinstance(selected_hooks, AgentHooks):
            raise TypeError("agent hooks must be an AgentHooks instance")
        stored = self.get_agent_state(_HOOK_STATE_NAMESPACE)
        raw_metadata = stored.get("metadata") if stored is not None else None
        metadata = dict(raw_metadata) if isinstance(raw_metadata, Mapping) else {}
        context = HookContext(
            session=self,
            agent=selected_agent,
            hook_point=point,
            data=dict(data or {}),
            metadata=metadata,
        )
        if selected_hooks is None or not selected_hooks.has_hooks(point):
            return context
        previous_metadata = dict(metadata)
        await selected_hooks.run(point, context)
        if context.metadata != previous_metadata:
            await self.set_agent_state(
                _HOOK_STATE_NAMESPACE,
                {"schema_version": 1, "metadata": context.metadata},
            )
        return context

    async def _inspect_subagent_effects(
        self, arguments: Mapping[str, JsonValue]
    ) -> ToolEffects:
        if not self.capabilities.inspect_subagents:
            return ToolEffects(
                observation="inspect_subagent is not enabled for this agent",
                status="invalid_tool",
            )
        unknown = set(arguments) - {"child_run_id", "include_commits", "limit"}
        child_run_id = arguments.get("child_run_id")
        include_commits = arguments.get("include_commits", False)
        limit = arguments.get("limit", 25)
        if unknown:
            return ToolEffects(
                observation=f"unexpected argument(s): {', '.join(sorted(unknown))}",
                status="invalid_args",
            )
        if not isinstance(child_run_id, str) or not child_run_id:
            return ToolEffects(
                observation="child_run_id must be a non-empty string",
                status="invalid_args",
            )
        if not isinstance(include_commits, bool):
            return ToolEffects(
                observation="include_commits must be a boolean",
                status="invalid_args",
            )
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= 100
        ):
            return ToolEffects(
                observation="limit must be an integer between 1 and 100",
                status="invalid_args",
            )
        try:
            trace = await self.inspect_subagent(child_run_id)
        except (PermissionError, ValueError) as exc:
            return ToolEffects(observation=str(exc), status="execution_error")

        context = trace.context
        messages = list(context.messages)
        actions = list(context.actions)
        invocations = list(context.tool_invocations)
        observation: dict[str, JsonValue] = {
            "child_run_id": child_run_id,
            "through_commit_hash": context.through_commit_hash,
            "agent_run": context.agent_run.model_dump(mode="json"),
            "messages": [dict(message) for message in messages[-limit:]],
            "actions": [action.model_dump(mode="json") for action in actions[-limit:]],
            "tool_invocations": [
                invocation.model_dump(mode="json")
                for invocation in invocations[-limit:]
            ],
            "available": {
                "messages": len(messages),
                "actions": len(actions),
                "tool_invocations": len(invocations),
                "commits": len(trace.commits),
            },
        }
        if include_commits:
            # ToolCompleted commits carry private environment operations. Keep
            # them controller-side even when an agent asks for its child's trace.
            observation["commits"] = (
                []
                if permissions.enabled()
                else [
                    commit.model_dump(mode="json") for commit in trace.commits[-limit:]
                ]
            )
        return ToolEffects(observation=observation, status="success")

    async def _run_tool(
        self,
        action: Action,
        *,
        proposal_hash: str,
    ) -> ToolResponse:
        invocation_id = str(
            uuid5(NAMESPACE_URL, f"corral:tool:{self.execution_id}:{action.id}")
        )
        current = await self.state_store.materialize(self.branch_id)
        existing = current.tool_invocations.get(invocation_id)
        if existing is not None and existing.status in {"completed", "failed"}:
            content = (
                existing.observation
                if existing.status == "completed"
                else existing.error
            )
            rendered = content if isinstance(content, str) else json.dumps(content)
            return ToolResponse(
                success=existing.status == "completed",
                result=rendered if existing.status == "completed" else None,
                error=rendered if existing.status == "failed" else None,
            )
        if existing is None:
            started = await self._append_runtime(
                ToolStarted(
                    action_id=action.id,
                    invocation_id=invocation_id,
                    requested_by_run_id=self.actor.run_id,
                    tool_name=action.name,
                ),
                f"tool:{invocation_id}:started",
                based_on_hash=proposal_hash,
            )
            based_on = started.hash
        else:
            based_on = existing.started_commit_hash

        execution_state = await self.state_store.materialize(self.branch_id, based_on)
        trusted = execution_state.actions[action.id].action
        tool_actor = ActorRef(
            kind="tool",
            actor_id=trusted.name,
            run_id=invocation_id,
        )

        async def fail(error: Exception) -> ToolResponse:
            observed = event_clock()
            failed = await self.state_store.bind(
                tool_actor,
                branch_id=self.branch_id,
                execution_id=self.execution_id,
            ).append(
                CommitRequest(
                    request_id=f"tool:{invocation_id}:failed",
                    execution_id=self.execution_id,
                    branch_id=self.branch_id,
                    based_on_hash=based_on,
                    author=tool_actor,
                    occurred_at=datetime.fromisoformat(observed["occurred_at"]),
                    event=ToolFailed(
                        action_id=trusted.id,
                        invocation_id=invocation_id,
                        requested_by_run_id=self.actor.run_id,
                        error=str(error),
                        error_type=type(error).__name__,
                    ),
                )
            )
            await self._notify(failed)
            await self._refresh(observed_hash=failed.hash)
            return ToolResponse(success=False, result=None, error=str(error))

        if trusted.name == INSPECT_SUBAGENT_TOOL_NAME:
            effects = await self._inspect_subagent_effects(trusted.arguments)
        elif trusted.is_submission and not self._require_submission:
            effects = ToolEffects(
                observation="subagents cannot submit the parent execution",
                status="execution_error",
            )
        else:
            try:
                work = asyncio.create_task(
                    anyio.to_thread.run_sync(
                        lambda: execute_action(
                            self.environment, execution_state, trusted
                        )
                    )
                )
                try:
                    effects = await asyncio.shield(work)
                except asyncio.CancelledError:
                    # Raw asyncio cancellation bypasses AnyIO's thread shield.
                    # Do not release this session while the tool can mutate it.
                    with anyio.CancelScope(shield=True):
                        await asyncio.gather(work, return_exceptions=True)
                    raise
            except ToolRecoveryPending:
                # Keep ToolStarted durable and let the runner resume this same
                # invocation. Neither ToolFailed nor ToolCompleted is valid yet.
                head = await self.state_store.head(self.branch_id)
                assert head is not None
                await self._refresh(observed_hash=head.hash)
                raise
            except Exception as exc:
                return await fail(exc)
        observed = event_clock()
        try:
            completed = await self.state_store.bind(
                tool_actor,
                branch_id=self.branch_id,
                execution_id=self.execution_id,
            ).append(
                CommitRequest(
                    request_id=f"tool:{invocation_id}:completed",
                    execution_id=self.execution_id,
                    branch_id=self.branch_id,
                    based_on_hash=based_on,
                    author=tool_actor,
                    occurred_at=datetime.fromisoformat(observed["occurred_at"]),
                    event=ToolCompleted(
                        action_id=trusted.id,
                        invocation_id=invocation_id,
                        requested_by_run_id=self.actor.run_id,
                        observation=effects.observation,
                        status=effects.status,
                        environment_operations=effects.environment_operations,
                        workspace_delta=effects.workspace_delta,
                        usage_delta=effects.usage_delta,
                        runtime_update=effects.runtime_update,
                        expected_environment_revision=effects.expected_environment_revision,
                        expected_workspace_revision=effects.expected_workspace_revision,
                        duration_ms=effects.duration_ms,
                    ),
                ),
            )
        except CommitConflictError as exc:
            return await fail(exc)
        await self._notify(completed)

        if trusted.is_submission and effects.success:
            answer = trusted.arguments["answer"]
            assert isinstance(answer, str)
            surrendered = self.surrender_allowed and is_surrender_answer(
                self.state, answer
            )
            accepted = await self._append_runtime(
                SubmissionAccepted(
                    action_id=trusted.id,
                    requested_by_run_id=self.actor.run_id,
                    answer=answer,
                    surrendered=surrendered,
                ),
                f"submission:{trusted.id}:accepted",
                based_on_hash=completed.hash,
            )
            completion_hash = accepted.hash
        else:
            completion_hash = completed.hash
        await self._refresh(observed_hash=completion_hash)
        rendered = (
            effects.observation
            if isinstance(effects.observation, str)
            else json.dumps(effects.observation, ensure_ascii=False)
        )
        return ToolResponse(
            success=effects.success,
            result=rendered if effects.success else None,
            error=None if effects.success else rendered,
        )

    async def execute(
        self,
        action: Action,
        *,
        usage: Mapping[str, Any] | None = None,
    ) -> ToolResponse:
        results = await self.execute_many((action,), usage=usage)
        return results[0]

    async def execute_many(
        self,
        actions: Sequence[Action],
        *,
        usage: Mapping[str, Any] | None = None,
    ) -> tuple[ToolResponse, ...]:
        if not actions:
            return ()
        if len(actions) > 1 and any(action.is_submission for action in actions):
            raise ValueError("submit_answer cannot run in a parallel action group")
        async with self._action_lock:
            if self.state.is_terminal:
                failure = ToolResponse(
                    success=False,
                    result=None,
                    error="the session is terminal; no further actions can run",
                )
                return tuple(failure for _ in actions)
            requested_ids = {action.id for action in actions}
            if any(
                pending.requested_by_run_id == self.actor.run_id
                and pending.status in {"pending", "running"}
                and pending.action.id not in requested_ids
                for pending in self.state.actions.values()
            ):
                raise ToolRecoveryPending(
                    "Resume pending actions before proposing new work"
                )
            group_id = str(uuid4()) if len(actions) > 1 else None
            normalized = usage_from_mapping(
                usage,
                llm_calls=1 if usage is not None else 0,
            )
            turn_usage = UsageDelta(
                input_tokens=normalized.input_tokens,
                output_tokens=normalized.output_tokens,
                reasoning_tokens=normalized.reasoning_tokens,
                llm_calls=normalized.llm_calls,
            )
            event = (
                propose_action(actions[0], usage_delta=turn_usage)
                if len(actions) == 1
                else AgentTurnRecorded(
                    messages=(
                        {
                            "role": "assistant",
                            "content": next(
                                (
                                    action.content
                                    for action in actions
                                    if action.content is not None
                                ),
                                None,
                            ),
                            "tool_calls": [action.to_tool_call() for action in actions],
                        },
                    ),
                    actions=tuple(actions),
                    parallel_group_id=group_id,
                    usage_delta=turn_usage,
                )
            )
            proposal = await self._append_agent(
                event,
                f"agent:{self.actor.run_id}:actions:{','.join(action.id for action in actions)}",
            )
            trusted_actions = tuple(
                self.state.actions[action.id].action for action in actions
            )
            if len(trusted_actions) == 1:
                results = (
                    await self._run_tool(
                        trusted_actions[0], proposal_hash=proposal.hash
                    ),
                )
            else:
                results = tuple(
                    await asyncio.gather(
                        *(
                            self._run_tool(action, proposal_hash=proposal.hash)
                            for action in trusted_actions
                        )
                    )
                )
                head = await self.state_store.head(self.branch_id)
                assert head is not None
                assert group_id is not None
                grouped = await self._append_runtime(
                    ParallelGroupCompleted(
                        group_id=group_id,
                        action_ids=tuple(action.id for action in trusted_actions),
                    ),
                    f"parallel:{group_id}:completed",
                    based_on_hash=head.hash,
                )
                await self._refresh(observed_hash=grouped.hash)
            return results

    async def resume_pending_actions(self) -> tuple[ToolResponse, ...]:
        await self._refresh(observed_hash=self._last_observed_hash)
        pending = tuple(
            action_state.action
            for action_state in self.state.actions.values()
            if action_state.requested_by_run_id == self.actor.run_id
            and action_state.status in {"pending", "running"}
        )
        if not pending:
            raise ValueError("the agent has no pending actions to resume")
        return tuple(
            await asyncio.gather(
                *(
                    self._run_tool(
                        action,
                        proposal_hash=self.state.through_commit_hash,
                    )
                    for action in pending
                )
            )
        )

    async def run_delegate(
        self, agent: Agent, *, max_iterations: int | None = None
    ) -> AgentOutcome:
        if not isinstance(agent, Agent):
            raise TypeError("a delegate must implement run_session(AgentSession)")
        limit = self.iteration_limit if max_iterations is None else max_iterations
        if limit < 1:
            raise ValueError("a delegate max_iterations budget must be at least 1")
        token = self._delegated_iteration_limit.set(limit)
        try:
            return await _run_bound_agent(agent, self)
        finally:
            self._delegated_iteration_limit.reset(token)

    async def spawn_subagent(
        self,
        agent: Agent,
        *,
        handoff: JsonValue,
        actor_id: str | None = None,
        max_iterations: int | None = None,
    ) -> str:
        if not isinstance(agent, Agent):
            raise TypeError("a subagent must implement run_session(AgentSession)")
        child_run_id = f"agent-run-{uuid4()}"
        child_actor_id = actor_id or type(agent).__name__
        child_capabilities = agent_session_capabilities(agent)
        child_metadata: Mapping[str, JsonValue] = {
            "session_capabilities": child_capabilities.to_metadata()
        }
        cutoff = self._last_observed_hash
        spawned = await self._append_agent(
            AgentSpawned(
                child_run_id=child_run_id,
                child_actor_id=child_actor_id,
                context_cutoff_hash=cutoff,
                handoff=handoff,
                metadata=child_metadata,
            ),
            f"agent:{self.actor.run_id}:spawn:{child_run_id}",
        )
        started = await self._append_runtime(
            AgentStarted(
                agent_run_id=child_run_id,
                agent_id=child_actor_id,
                parent_run_id=self.actor.run_id,
                context_cutoff_hash=cutoff,
                handoff=handoff,
                metadata=child_metadata,
            ),
            f"agent:{child_run_id}:started",
            based_on_hash=spawned.hash,
        )
        child_actor = ActorRef(
            kind="agent",
            actor_id=child_actor_id,
            run_id=child_run_id,
            parent_run_id=self.actor.run_id,
        )
        child_state = await self.state_store.materialize(self.branch_id)
        child = AgentSession(
            self.environment,
            child_state,
            actor=child_actor,
            state_store=self.state_store,
            branch_id=self.branch_id,
            runtime_actor=self.runtime_actor,
            max_iterations=max_iterations or self.iteration_limit,
            observer=self.observer,
            observation_context=self.observation_context,
            hooks=getattr(agent, "hooks", None),
            agent=agent,
            require_submission=False,
            capabilities=child_capabilities,
            mcp_host=self.mcp_host,
        )
        child._last_observed_hash = started.hash

        async def run_child() -> AgentOutcome:
            try:
                outcome = await _run_bound_agent(agent, child)
                await child._finish_subagents()
                terminal = AgentCompleted(
                    agent_run_id=child_run_id,
                    status=outcome.status,
                    result_summary={
                        "answer": outcome.answer,
                        "error": outcome.error,
                    },
                    trace_head=child._last_observed_hash,
                    usage_delta=_agent_usage_delta(
                        outcome,
                        child.state.usage_by_run.get(child_run_id),
                    ),
                    metadata=outcome.metadata,
                )
                await child._append_agent(terminal, f"agent:{child_run_id}:completed")
                self._subagent_outcomes[child_run_id] = outcome
                return outcome
            except BaseException as exc:
                terminal = AgentCompleted(
                    agent_run_id=child_run_id,
                    status="failed",
                    result_summary={"error": str(exc)},
                    trace_head=child._last_observed_hash,
                )
                with anyio.CancelScope(shield=True):
                    await child._finish_subagents(cancel=True)
                    await child._append_runtime(
                        terminal,
                        f"agent:{child_run_id}:failed",
                        based_on_hash=child._last_observed_hash,
                    )
                raise

        self._subagent_tasks[child_run_id] = asyncio.create_task(run_child())
        return child_run_id

    async def _finish_subagents(self, *, cancel: bool = False) -> None:
        tasks = dict(self._subagent_tasks)
        if cancel:
            with anyio.CancelScope(shield=True):
                for task in tasks.values():
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks.values(), return_exceptions=True)
        elif tasks:
            # The owner cancels and awaits children in its cleanup path.
            # Shield this wait so cancellation cannot interrupt their cleanup.
            results = await asyncio.shield(
                asyncio.gather(*tasks.values(), return_exceptions=True)
            )
            for run_id, result in zip(tasks, results, strict=True):
                # Explicit waiters already received these errors and may have
                # recovered. Cleanup only propagates unobserved failures.
                if (
                    isinstance(result, BaseException)
                    and run_id not in self._observed_subagents
                ):
                    raise result

    async def list_subagents(self) -> tuple[str, ...]:
        state = await self._refresh()
        self._last_observed_hash = state.through_commit_hash
        run = state.agent_runs.get(self.actor.run_id)
        return () if run is None else run.child_run_ids

    async def wait_for_subagent(self, child_run_id: str) -> AgentOutcome:
        if child_run_id not in await self.list_subagents():
            raise PermissionError("the selected run is not a direct child")
        task = self._subagent_tasks.get(child_run_id)
        if task is not None:
            try:
                return await task
            finally:
                if task.done():
                    self._observed_subagents.add(child_run_id)
                state = await self._refresh()
                self._last_observed_hash = state.through_commit_hash
        outcome = self._subagent_outcomes.get(child_run_id)
        if outcome is not None:
            return outcome
        state = await self.state_store.materialize(self.branch_id)
        run = state.agent_runs[child_run_id]
        if run.status in {"created", "running"}:
            raise RuntimeError("subagent is still running in another worker")
        summary = run.result_summary if isinstance(run.result_summary, Mapping) else {}
        if run.status == "completed":
            answer = summary.get("answer")
            if not isinstance(answer, str):
                raise RuntimeError("completed subagent has no durable answer")
            return AgentOutcome(
                status="completed", answer=answer, metadata=run.metadata
            )
        if run.status == "surrendered":
            return AgentOutcome(status="surrendered", metadata=run.metadata)
        status = (
            run.status
            if run.status
            in {
                "iteration_limit",
                "timeout",
                "budget_exhausted",
                "cancelled",
                "tool_failure",
                "protocol_failure",
                "harness_failure",
                "agent_failure",
            }
            else "agent_failure"
        )
        error = summary.get("error")
        return AgentOutcome(
            status=status,
            error=error if isinstance(error, str) and error else "subagent failed",
            metadata=run.metadata,
        )

    async def inspect_subagent(self, child_run_id: str) -> SubagentTrace:
        if child_run_id == self.actor.run_id:
            raise PermissionError("an agent cannot inspect itself as a subagent")
        state = await self.state_store.materialize(self.branch_id)
        self._last_observed_hash = state.through_commit_hash
        context = self._resolver.inspect(
            state,
            requester_run_id=self.actor.run_id,
            target_run_id=child_run_id,
        )
        trace_method = getattr(self.state_store, "trace_commits", None)
        commits = (
            ()
            if trace_method is None
            else await trace_method(child_run_id, branch_id=self.branch_id)
        )
        return SubagentTrace(context=context, commits=commits)

    async def import_subagent_context(
        self,
        child_run_id: str,
        *,
        representation: JsonValue | None = None,
        source_commit_ids: Sequence[str] | None = None,
    ) -> Commit:
        trace = await self.inspect_subagent(child_run_id)
        selected_ids = tuple(
            source_commit_ids or (commit.hash for commit in trace.commits)
        )
        if representation is None:
            representation = trace.context.agent_run.result_summary
        return await self._append_agent(
            ContextImported(
                source_run_id=child_run_id,
                source_commit_ids=selected_ids,
                representation=representation,
            ),
            f"agent:{self.actor.run_id}:import:{child_run_id}:{uuid4()}",
        )

    async def fork_branch(
        self, *, branch_id: str | None = None, workspace_parent: str | None = None
    ) -> AgentSession:
        """Fork state into a separate workspace, optionally nested under its owner."""
        selected = branch_id or f"experiment-{uuid4()}"
        node_workspace = None
        if workspace_parent is not None:
            if self.workspace is None:
                raise ValueError("node branches require a workspace")
            node_workspace = await anyio.to_thread.run_sync(
                permissions.create_node_workspace, workspace_parent, self.workspace
            )
        await self.state_store.create_branch(
            branch_id=selected,
            from_hash=self._last_observed_hash,
            execution_id=self.execution_id,
        )
        environment = self.environment.for_task(
            f"{self.execution_id}:{selected}",
            **({"workspace_path": node_workspace} if node_workspace else {}),
        )
        if (
            getattr(self.environment.tools.get("terminal"), "worker_operation", None)
            == "terminal"
        ):
            from corral.workspace import (
                AbsoluteWorkspaceFilesystem,
                build_terminal_tool,
            )

            rebound_terminal = build_terminal_tool(
                AbsoluteWorkspaceFilesystem(environment.workspace_path)
            )
            if original_terminal := environment.tools.get("terminal"):
                rebound_terminal.description = original_terminal.description
            environment.tools["terminal"] = rebound_terminal
        branch_state = await self.state_store.materialize(selected)
        if node_workspace is None:
            await anyio.to_thread.run_sync(
                environment.prepare_workspace, branch_state.workspace
            )
        branch = AgentSession(
            environment,
            branch_state,
            actor=self.actor,
            state_store=self.state_store,
            branch_id=selected,
            runtime_actor=self.runtime_actor,
            previous_state=self.previous_state,
            max_iterations=self._max_iterations,
            observer=self.observer,
            observation_context=self.observation_context,
            hooks=self._hooks,
            agent=self._hook_agent,
            mcp_host=self.mcp_host,
        )
        branch._checkpoint_owner = self._checkpoint_owner
        if node_workspace is not None:
            workspace = await environment.workspace_manager.snapshot(
                node_workspace, previous=branch_state.workspace
            )
            commit = await branch._append_runtime(
                TaskConfigured(
                    status="Node workspace prepared",
                    workspace_delta=WorkspaceDelta.from_workspace(workspace),
                    expected_workspace_revision=branch_state.workspace.revision,
                ),
                f"branch:{selected}:workspace",
            )
            await branch._refresh(observed_hash=commit.hash)
        return branch

    async def checkpoint_environment(self) -> None:
        """Commit controller-owned shared resources before saving a checkpoint."""
        current = await self._refresh()
        captured = await anyio.to_thread.run_sync(
            self.environment.capture_environment, current.environment.values
        )
        operations = environment_operations(
            current.environment.values,
            self.environment.normalize_public_paths(captured),
        )
        if operations:
            commit = await self._append_runtime(
                TaskConfigured(
                    status="Environment checkpoint saved",
                    environment_operations=operations,
                    expected_environment_revision=current.environment.revision,
                ),
                f"environment-checkpoint:{uuid4()}",
            )
            await self._refresh(observed_hash=commit.hash)

    async def checkpoint_branch(self) -> dict[str, Any]:
        """Save branch state without exposing private environment values to workers.

        The opaque blob and public workspace manifest are both retained in agent
        bookkeeping so continuation imports the snapshot and its file bytes.
        """
        await self.checkpoint_environment()
        state = await self.state_store.materialize(self.branch_id)
        payload = {
            "environment": state.environment.values,
            "workspace": state.workspace.model_dump(mode="json"),
        }
        blob = await self.environment.workspace_manager.artifact_store.put_bytes(
            json.dumps(payload).encode()
        )
        owner = self._checkpoint_owner
        async with owner._checkpoint_lock:
            current = await owner._refresh()
            refs = set(current.runtime.metadata.get("branch_checkpoints", ()))
            refs.add(blob.blob_ref)
            commit = await owner._append_runtime(
                TaskConfigured(
                    status="Branch checkpoint saved",
                    runtime_update=RuntimeUpdate(
                        metadata={"branch_checkpoints": sorted(refs)}
                    ),
                ),
                f"branch-checkpoint:{uuid4()}",
            )
            await owner._refresh(observed_hash=commit.hash)
        return {
            "blob_ref": blob.blob_ref,
            "workspace": payload["workspace"],
            "environment_artifacts": [
                {"blob_ref": ref}
                for ref in sorted(set(iter_blob_refs(payload["environment"])))
            ],
        }

    async def restore_branch_state(self, *, checkpoint: Mapping[str, Any]) -> None:
        """Restore a saved branch in its assigned controller-owned workspace."""
        if "blob_ref" in checkpoint:
            payload = await self.environment.workspace_manager.artifact_store.get_bytes(
                checkpoint["blob_ref"]
            )
            checkpoint = json.loads(payload)
        # Historical local checkpoints stored their environment inline.
        saved_workspace = WorkspaceState.model_validate(checkpoint["workspace"])
        destination = self.workspace
        if destination is None:
            raise ValueError("branch checkpoint requires a workspace")
        # Materialize all bytes before replacing the branch's physical files or
        # publishing its logical state. Node directories are absent from the
        # main trial snapshot and must be restored separately.
        with tempfile.TemporaryDirectory(dir=Path(destination).parent) as temporary:
            staged = Path(temporary) / "workspace"
            await self.environment.workspace_manager.materialize(
                saved_workspace, staged
            )
            for entry in Path(destination).iterdir():
                if entry.is_dir() and not entry.is_symlink():
                    shutil.rmtree(entry)
                else:
                    entry.unlink()
            permissions.copy_workspace(staged, destination)

        current = await self._refresh()
        restored = WorkspaceState.model_validate(
            {**saved_workspace.model_dump(mode="json"), "id": current.workspace.id}
        )
        commit = await self._append_runtime(
            TaskConfigured(
                status="Branch checkpoint restored",
                environment_operations=environment_operations(
                    current.environment.values, checkpoint["environment"]
                ),
                workspace_delta=WorkspaceDelta.from_workspace(restored),
                expected_environment_revision=current.environment.revision,
                expected_workspace_revision=current.workspace.revision,
            ),
            f"branch:{self.branch_id}:restored:{uuid4()}",
        )
        await self._refresh(observed_hash=commit.hash)

    async def promote_artifacts(self, *, source_workspace: str) -> list[str]:
        """Copy a selected node's files into this agent's canonical workspace."""
        if self.workspace is None:
            raise ValueError("artifact promotion requires a workspace")
        source = Path(source_workspace)
        nodes = Path(self.workspace) / permissions.NODE_WORKSPACE_DIR
        if source.parent != nodes or ".." in source.parts:
            raise PermissionError(
                "only this workspace's node artifacts may be promoted"
            )
        return await anyio.to_thread.run_sync(
            permissions.copy_workspace, source, self.workspace
        )

    def final_messages(self) -> tuple[Mapping[str, JsonValue], ...]:
        return self.messages[self._initial_message_count :]


@dataclass(frozen=True, slots=True)
class AgentSessionOutcome:
    outcome: AgentOutcome
    state: ExecutionState
    final_commit: Commit
    messages: tuple[Mapping[str, JsonValue], ...]


def _normalize_outcome(result: AgentOutcome) -> AgentOutcome:
    metadata = _json_value(result.metadata)
    if not isinstance(metadata, Mapping):
        raise TypeError("session outcome metadata must be JSON objects")
    return AgentOutcome(
        status=result.status,
        answer=result.answer,
        error=result.error,
        usage=AgentUsage(
            input_tokens=result.usage.input_tokens,
            output_tokens=result.usage.output_tokens,
            reasoning_tokens=result.usage.reasoning_tokens,
            llm_calls=result.usage.llm_calls,
        ),
        metadata=metadata,
    )


def _agent_usage_delta(
    result: AgentOutcome,
    already_recorded: UsageState | None = None,
) -> UsageDelta:
    recorded = already_recorded or UsageState()
    return UsageDelta(
        input_tokens=max(0, result.usage.input_tokens - recorded.input_tokens),
        output_tokens=max(0, result.usage.output_tokens - recorded.output_tokens),
        reasoning_tokens=max(
            0, result.usage.reasoning_tokens - recorded.reasoning_tokens
        ),
        llm_calls=max(0, result.usage.llm_calls - recorded.llm_calls),
        agent_steps=1,
    )


def _enforce_tool_submission(
    result: AgentOutcome, interface: AgentSession
) -> AgentOutcome:
    if not interface._require_submission:
        return result
    submission = interface.submission
    if submission is None:
        if result.status not in {"completed", "surrendered"}:
            return result
        return AgentOutcome(
            status="protocol_failure",
            error=f"agent returned {result.status!r} without calling submit_answer",
            usage=result.usage,
            metadata=result.metadata,
        )
    expected_status = (
        "surrendered" if interface.submission_status == "surrendered" else "completed"
    )
    expected_answer = None if expected_status == "surrendered" else submission
    if result.status == expected_status and result.answer == expected_answer:
        return result
    return AgentOutcome(
        status=expected_status,
        answer=expected_answer,
        usage=result.usage,
        metadata={
            **dict(result.metadata),
            "reported_outcome": {
                "status": result.status,
                "answer": result.answer,
                "error": result.error,
            },
        },
    )


async def _run_agent_with_tools(agent: Agent, session: AgentSession) -> AgentOutcome:
    """Borrow the execution host for the duration of this invocation."""

    async def invoke() -> AgentOutcome:
        if permissions.enabled():
            from corral.runtime.agent_worker import (  # - broker imports session
                run_agent,
            )

            return await run_agent(agent, session)
        return await agent.run_session(session)

    transport = getattr(agent, "tool_transport", "python")
    if transport == "python":
        with session.bind_tool_connection(ToolConnection()):
            return await invoke()
    if transport == "mcp":
        if session.mcp_host is None:
            raise RuntimeError(
                "MCP agents require an execution-owned host; run through TaskRuntime "
                "or pass mcp_host from a caller-owned open_mcp_host() context"
            )

        async def execute(action: Action) -> ToolResponse:
            # The URL is available after registration. Include it in callback
            # context as well as the invocation context captured by the host.
            with session.bind_tool_connection(connection):
                return await session.execute(action)

        async with session.mcp_host.bind(
            catalog=session.tool_catalog,
            execute=execute,
            name=f"corral-{session.execution_id}-{session.actor.run_id}",
        ) as connection:
            with session.bind_tool_connection(connection):
                return await invoke()
    raise ValueError(
        f"Unsupported agent tool_transport {transport!r}; expected 'python' or 'mcp'"
    )


async def _run_bound_agent(agent: Agent, interface: AgentSession) -> AgentOutcome:
    if permissions.enabled():
        result = await _run_agent_with_tools(agent, interface)
        return _enforce_tool_submission(_normalize_outcome(result), interface)
    return await _run_agent_lifecycle(
        agent, interface, lambda: _run_agent_with_tools(agent, interface)
    )


async def _run_agent_lifecycle(
    agent: Agent, interface: AgentSession, invoke
) -> AgentOutcome:
    """Run lifecycle hooks in the same identity as the agent implementation."""
    raw_hooks = getattr(agent, "hooks", None)
    hooks = AgentHooks() if raw_hooks is None else raw_hooks
    if not isinstance(hooks, AgentHooks):
        raise TypeError("agent hooks must be an AgentHooks instance")
    try:
        before_task = await interface.run_hooks(
            HookPoint.BEFORE_TASK, agent=agent, hooks=hooks
        )
        if interface.submission is not None:
            result = AgentOutcome(
                status=(
                    "surrendered"
                    if interface.submission_status == "surrendered"
                    else "completed"
                ),
                answer=(
                    None
                    if interface.submission_status == "surrendered"
                    else interface.submission
                ),
            )
        elif not before_task.should_continue:
            result = AgentOutcome(
                status="cancelled",
                error="agent session cancelled by a before-task hook",
            )
        else:
            result = await invoke()
        if not isinstance(result, AgentOutcome):
            raise TypeError("Agent.run_session() must return AgentOutcome")
        result = _enforce_tool_submission(_normalize_outcome(result), interface)
    except BaseException as exc:
        await interface.run_hooks(
            HookPoint.AFTER_TASK,
            agent=agent,
            hooks=hooks,
            data={
                "status": "raised",
                "answer": None,
                "error": f"{type(exc).__name__}: {exc}",
            },
        )
        raise
    await interface.run_hooks(
        HookPoint.AFTER_TASK,
        agent=agent,
        hooks=hooks,
        data={"status": result.status, "answer": result.answer, "error": result.error},
    )
    return result


async def run_agent_session(
    agent: Agent,
    environment: Environment,
    state: ExecutionState,
    *,
    actor: ActorRef,
    state_store: CommitStore,
    branch_id: str = "main",
    runtime_actor: ActorRef | None = None,
    last_score: Mapping[str, Any] | None = None,
    previous_state: ExecutionState | None = None,
    max_iterations: int,
    observer: Observer | None = None,
    observation_context: ObservationContext | None = None,
    mcp_host: MCPHost | None = None,
) -> AgentSessionOutcome:
    """Run an agent, borrowing a caller-owned host if it or its children use MCP."""
    await anyio.to_thread.run_sync(environment.prepare_workspace, state.workspace)
    interface = AgentSession(
        environment,
        state,
        actor=actor,
        state_store=state_store,
        branch_id=branch_id,
        runtime_actor=runtime_actor,
        last_score=last_score,
        previous_state=previous_state,
        max_iterations=max_iterations,
        observer=observer,
        observation_context=observation_context,
        hooks=getattr(agent, "hooks", None),
        agent=agent,
        mcp_host=mcp_host,
    )
    try:
        result = await _run_bound_agent(agent, interface)
        await interface._finish_subagents()
        await interface._capture_native_workspace()
        # SDK/MCP adapters may turn a raised tool exception into an agent
        # outcome. Do not close the agent or execution while its tool still
        # needs recovery, even when an adapter swallowed the suspension.
        head = await state_store.head(branch_id)
        assert head is not None
        await interface._refresh(observed_hash=head.hash)
        if any(
            action.requested_by_run_id == actor.run_id
            and action.status in {"pending", "running"}
            for action in interface.state.actions.values()
        ):
            raise ToolRecoveryPending("The agent has pending tool work to recover")
        completed = await interface._append_agent(
            AgentCompleted(
                agent_run_id=actor.run_id,
                status=result.status,
                result_summary={"answer": result.answer, "error": result.error},
                trace_head=interface._last_observed_hash,
                usage_delta=_agent_usage_delta(
                    result,
                    interface.state.usage_by_run.get(actor.run_id),
                ),
                metadata=result.metadata,
            ),
            f"agent:{actor.run_id}:completed",
        )
        return AgentSessionOutcome(
            outcome=result,
            state=interface.state,
            final_commit=completed,
            messages=interface.final_messages(),
        )
    finally:
        await interface._finish_subagents(cancel=True)


__all__ = [
    "INSPECT_SUBAGENT_TOOL_NAME",
    "Agent",
    "AgentSession",
    "AgentSessionCapabilities",
    "AgentSessionOutcome",
    "SubagentTrace",
    "ToolResponse",
    "agent_session_capabilities",
    "inspect_subagent_tool",
    "run_agent_session",
]
