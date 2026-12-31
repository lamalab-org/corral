"""A narrow session broker for unprivileged native and SDK agent workers."""

from __future__ import annotations

import asyncio
import base64
import json
import secrets
import socket
import struct
import threading
from copy import copy
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import anyio
from pydantic import TypeAdapter

from corral.agents.schema import AgentOutcome
from corral.agents.session import AgentSession, AgentSessionCapabilities, SubagentTrace
from corral.core.action import Action
from corral.core.actors import ActorRef
from corral.core.tool import ToolConnection, ToolResponse
from corral.runtime import permissions


def _max_message() -> int:
    """Session-channel ceiling.

    A snapshot carries the environment state, so an environment with large REPL
    checkpoints needs this raised; `$CORRAL_MAX_WORKER_RESPONSE_BYTES`
    configures it and the worker response channel together.
    """
    return permissions.max_worker_response_bytes()


_METHODS = frozenset(
    {
        "execute",
        "execute_many",
        "execute_denario_code",
        "record_message",
        "record_messages",
        "review_epistemic",
        "get_agent_state",
        "set_agent_state",
        "run_delegate",
        "spawn_subagent",
        "list_subagents",
        "wait_for_subagent",
        "inspect_subagent",
        "import_subagent_context",
        "fork_branch",
        "checkpoint_environment",
        "checkpoint_branch",
        "restore_branch_state",
        "promote_artifacts",
        "shutdown_jobs",
    }
)
_RETURNS = {
    "execute": ToolResponse,
    "execute_many": tuple[ToolResponse, ...],
    "run_delegate": AgentOutcome,
    "wait_for_subagent": AgentOutcome,
    "inspect_subagent": SubagentTrace,
}
_ARGUMENTS = {
    "execute": ("action",),
    "execute_many": ("actions",),
    "record_message": ("raw",),
    "record_messages": ("raw_messages",),
    "set_agent_state": ("namespace", "value"),
    "run_delegate": ("agent",),
    "spawn_subagent": ("agent",),
    "wait_for_subagent": ("child_run_id",),
    "inspect_subagent": ("child_run_id",),
    "import_subagent_context": ("child_run_id",),
}


def _json(value: Any) -> Any:
    # Immutable projection containers are list/dict subclasses, not Pydantic schemas.
    return TypeAdapter(Any).dump_python(value, mode="json")


_HEAVY_EPISTEMIC_REPORT_KEYS = frozenset(
    {"raw_response", "raw_explanation_response", "graph"}
)


def _trim_snapshot_messages(messages: Any) -> Any:
    """Drop bulky controller-only epistemic report blobs from worker IPC snapshots."""
    if not isinstance(messages, list):
        return messages
    trimmed = []
    for msg in messages:
        if (
            isinstance(msg, dict)
            and isinstance(msg.get("metadata"), dict)
            and isinstance(msg["metadata"].get("epistemic_report"), dict)
        ):
            report = msg["metadata"]["epistemic_report"]
            compact_report = {
                k: v for k, v in report.items() if k not in _HEAVY_EPISTEMIC_REPORT_KEYS
            }
            trimmed.append(
                {
                    **msg,
                    "metadata": {
                        **msg["metadata"],
                        "epistemic_report": compact_report,
                    },
                }
            )
        else:
            trimmed.append(msg)
    return trimmed


def _snapshot(session: AgentSession) -> dict[str, Any]:
    fields = (
        "execution_id",
        "execution_workspace",
        "workspace",
        "native_tool_workspace",
        "branch_id",
        "actor",
        "messages",
        "examples",
        "iteration_limit",
        "prompt",
        "task_id",
        "tools",
        "tool_connection",
        "model_name",
        "previous_messages",
        "previous_commit_hash",
        "surrender_allowed",
        "submission",
        "submission_status",
        "capabilities",
        "_require_submission",
    )
    snapshot = {name: _json(getattr(session, name)) for name in fields}
    snapshot["messages"] = _trim_snapshot_messages(snapshot.get("messages"))
    snapshot["previous_messages"] = _trim_snapshot_messages(
        snapshot.get("previous_messages")
    )
    # Controller materialization names are capabilities, not public context.
    # SDK agents receive their assigned task mount; other agents retain their
    # private scratch mount. Neither receives a controller-side physical path.
    if snapshot.get("workspace") is not None:
        snapshot["workspace"] = "/workspace"
    if snapshot.get("execution_workspace") is not None:
        snapshot["execution_workspace"] = "/workspace"
    if snapshot.get("native_tool_workspace") is not None:
        snapshot["native_tool_workspace"] = "/workspace"
    # Evaluation records can contain private scoring inputs and diagnostics.
    # Reflexion needs only the public score and attempt identifier.
    evaluation = session.previous_evaluation
    snapshot["previous_evaluation"] = (
        None
        if evaluation is None
        else {
            key: value
            for key, value in evaluation.items()
            if (key == "score" and isinstance(value, int | float))
            or (key == "trial_id" and isinstance(value, str))
        }
    )
    return snapshot


@dataclass
class _DelegatedAgent:
    """Opaque worker data; the trusted broker NEVER unpickles this payload."""

    blob: str
    tool_transport: str
    session_capabilities: dict[str, bool]

    async def run_session(self, session: AgentSession) -> AgentOutcome:
        return await run_agent(self, session)


class RemoteSession:
    """The public session API, with all durable operations brokered as JSON."""

    def __init__(
        self, host: str, port: int, token: str, handle: str, snapshot: dict[str, Any]
    ):
        self._endpoint = (host, port)
        self._token = token
        self._handle = handle
        self._update(snapshot)
        self._initial_message_count = len(self.messages)
        self.environment = SimpleNamespace(
            shutdown_jobs=lambda: self._sync_call("shutdown_jobs", {})
        )

    def _update(self, snapshot: dict[str, Any]) -> None:
        models = {
            "actor": ActorRef,
            "tool_connection": ToolConnection,
            "capabilities": AgentSessionCapabilities,
        }
        for name, value in snapshot.items():
            decoded = (
                TypeAdapter(models[name]).validate_python(value)
                if name in models and value is not None
                else value
            )
            setattr(self, name, decoded)

    def __getattr__(self, name: str) -> Any:
        if name not in _METHODS:
            raise AttributeError(name)

        async def call(*args: Any, **kwargs: Any) -> Any:
            names = _ARGUMENTS.get(name, ())
            if len(args) > len(names):
                raise TypeError(f"too many positional arguments to {name}")
            arguments = {**dict(zip(names[: len(args)], args, strict=True)), **kwargs}
            if "agent" in arguments:
                agent = arguments["agent"]
                arguments["agent"] = {
                    "blob": base64.b64encode(permissions.serialize(agent)).decode(),
                    "tool_transport": getattr(agent, "tool_transport", "python"),
                    "session_capabilities": AgentSessionCapabilities.from_value(
                        getattr(agent, "session_capabilities", None)
                    ).to_metadata(),
                }
                if name == "spawn_subagent":
                    arguments.setdefault("actor_id", type(agent).__name__)
            arguments = {key: _json(value) for key, value in arguments.items()}
            return await anyio.to_thread.run_sync(
                lambda: self._sync_call(name, arguments)
            )

        return call

    @staticmethod
    def _read(stream: socket.socket, count: int) -> bytes:
        chunks = bytearray()
        while len(chunks) < count:
            data = stream.recv(count - len(chunks))
            if not data:
                raise RuntimeError("session broker disconnected")
            chunks.extend(data)
        return bytes(chunks)

    def _request(self, method: str, arguments: dict[str, Any]) -> bytes:
        request = json.dumps(
            {
                "token": self._token,
                "handle": self._handle,
                "method": method,
                "arguments": arguments,
            }
        ).encode()
        if len(request) > _max_message():
            raise ValueError("session request is too large")
        return struct.pack("!I", len(request)) + request

    def _sync_call(self, method: str, arguments: dict[str, Any]) -> Any:
        request = self._request(method, arguments)
        with socket.create_connection(self._endpoint) as stream:
            stream.sendall(request)
            length = struct.unpack("!I", self._read(stream, 4))[0]
            if length > _max_message():
                raise RuntimeError("session response is too large")
            response = json.loads(self._read(stream, length))
        return self._result(method, response)

    async def _async_call(self, method: str, arguments: dict[str, Any]) -> Any:
        request = self._request(method, arguments)
        reader, writer = await asyncio.open_connection(*self._endpoint)
        try:
            writer.write(request)
            await writer.drain()
            length = struct.unpack("!I", await reader.readexactly(4))[0]
            if length > _max_message():
                raise RuntimeError("session response is too large")
            return self._result(method, json.loads(await reader.readexactly(length)))
        finally:
            writer.close()
            await writer.wait_closed()

    async def execute_denario_code(self, *, arguments: dict) -> dict:
        # Keep the remote call cancellable while the native block runs.
        return await self._async_call("execute_denario_code", {"arguments": arguments})

    async def review_epistemic(self, observed: list[dict], *, submission: bool) -> dict:
        return await self._async_call(
            "review_epistemic", {"observed": observed, "submission": submission}
        )

    def _result(self, method: str, response: dict) -> Any:
        if not response["ok"]:
            raise RuntimeError(response["error"])
        self._update(response["snapshot"])
        value = response["result"]
        if method == "fork_branch":
            return RemoteSession(
                *self._endpoint, self._token, value["handle"], value["snapshot"]
            )
        if method in _RETURNS:
            return TypeAdapter(_RETURNS[method]).validate_python(value)
        return value

    def get_agent_state(self, namespace: str, *, previous: bool = False) -> Any:
        """Read only this agent's bookkeeping, never an execution projection."""
        return self._sync_call(
            "get_agent_state", {"namespace": namespace, "previous": previous}
        )

    def _workspace_reference(self) -> str:
        """Return an opaque broker capability, never a controller path."""
        return f"corral-branch:{self._handle}"

    run_hooks = AgentSession.run_hooks

    def final_messages(self) -> tuple[dict[str, Any], ...]:
        return tuple(self.messages[self._initial_message_count :])


async def run_agent(agent: Any, session: AgentSession) -> AgentOutcome:
    """Keep implementations unchanged while moving their process off root."""
    from corral.agents.epistemic import EpistemicAgent
    from corral.epistemic_analysis.annotators.local import (
        GraphAnnotator,
        LocalMotifAnnotator,
    )
    from corral.epistemic_analysis.live_checks import live_checks

    workspace = session.workspace
    if not workspace:
        raise RuntimeError("Docker agents require an assigned workspace")
    from corral.epistemic_analysis.annotators.submission import SubmissionReviewer

    controller_annotator = None
    if type(agent) is EpistemicAgent and type(agent.annotator) in {
        LocalMotifAnnotator,
        GraphAnnotator,
        SubmissionReviewer,
    }:
        controller_annotator = copy(agent.annotator)
        controller_annotator.artifact_root = (
            permissions.controller_directory() / "annotations"
        )
        controller_annotator.controller_relay_root = Path("/corral-private")
        # Keep provider configuration and controller paths out of the worker payload.
        agent = copy(agent)
        agent.annotator = None
    snapshot = _snapshot(session)
    token = secrets.token_hex(32)
    handle = secrets.token_hex(16)
    sessions = {handle: session}
    tasks: set[asyncio.Task[Any]] = set()
    # References are capabilities: workers must not restore a JSON file they
    # authored as if it were a trusted snapshot of hidden environment state.

    async def serve(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        tasks.add(task)
        try:
            await reply(reader, writer)
        finally:
            writer.close()
            await writer.wait_closed()
            tasks.discard(task)

    async def reply(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            length = struct.unpack("!I", await reader.readexactly(4))[0]
            if length > _max_message():
                raise ValueError("session request is too large")
            request = json.loads(await reader.readexactly(length))
            if not secrets.compare_digest(request["token"], token):
                raise PermissionError("invalid session capability")
            selected = sessions[request["handle"]]
            method = request["method"]
            if method not in _METHODS:
                raise PermissionError("session operation is not permitted")
            arguments = request["arguments"]
            if method == "fork_branch":
                supplied_parent = arguments.get("workspace_parent")
                if supplied_parent not in {None, "/workspace", workspace}:
                    raise PermissionError(
                        "node workspaces must belong to the calling agent"
                    )
                arguments["workspace_parent"] = workspace
            elif method == "restore_branch_state":
                checkpoint = arguments.get("checkpoint", {})
                checkpoint_refs = session.state.runtime.metadata.get(
                    "branch_checkpoints", ()
                )
                if checkpoint.get("blob_ref") not in checkpoint_refs:
                    raise PermissionError(
                        "branch restoration requires an issued checkpoint"
                    )
            elif method == "promote_artifacts":
                reference = arguments.get("source_workspace")
                prefix = "corral-branch:"
                if not isinstance(reference, str) or not reference.startswith(prefix):
                    raise PermissionError(
                        "artifact promotion requires an opaque branch capability"
                    )
                source_handle = reference.removeprefix(prefix)
                source_session = sessions.get(source_handle)
                if source_session is None or source_session.workspace is None:
                    raise PermissionError("unknown branch workspace capability")
                arguments["source_workspace"] = source_session.workspace
            if method == "execute":
                arguments["action"] = TypeAdapter(Action).validate_python(
                    arguments["action"]
                )
            elif method == "execute_many":
                arguments["actions"] = TypeAdapter(tuple[Action, ...]).validate_python(
                    arguments["actions"]
                )
            elif method in {"run_delegate", "spawn_subagent"}:
                supplied = arguments["agent"]
                arguments["agent"] = _DelegatedAgent(
                    blob=supplied["blob"],
                    tool_transport=supplied["tool_transport"],
                    session_capabilities=AgentSessionCapabilities.from_value(
                        supplied["session_capabilities"]
                    ).to_metadata(),
                )
            if method == "get_agent_state":
                result = selected.get_agent_state(**arguments)
            elif method == "review_epistemic":
                if controller_annotator is None or selected is not session:
                    raise PermissionError(
                        "epistemic review is not available to this agent"
                    )
                observed = arguments["observed"]
                submission = arguments["submission"]
                if not isinstance(observed, list) or type(submission) is not bool:
                    raise ValueError("invalid epistemic review request")
                from corral.epistemic_analysis.annotators.local import (
                    epistemic_session_scope,
                )

                with epistemic_session_scope(session.execution_id):
                    report = await controller_annotator.annotate(
                        observed,
                        task=session.prompt,
                        checks=live_checks(submission=submission),
                        available_tools=session.tools if submission else None,
                    )
                result = report.to_dict()
            elif method == "shutdown_jobs":
                await anyio.to_thread.run_sync(selected.environment.shutdown_jobs)
                result = None
            else:
                result = await getattr(selected, method)(**arguments)
            if method == "fork_branch":
                branch_handle = secrets.token_hex(16)
                sessions[branch_handle] = result
                result = {"handle": branch_handle, "snapshot": _snapshot(result)}
            elif method == "inspect_subagent":
                # Raw commits contain hidden environment updates and artifact
                # references. Only the child's public conversation may cross.
                result = _json(result)
                result["context"]["task"] = {}
                result["commits"] = []
            elif method == "import_subagent_context":
                result = result.hash
            response = {
                "ok": True,
                "result": _json(result),
                "snapshot": _snapshot(selected),
            }
        except Exception as exc:
            response = {"ok": False, "error": str(exc)}
        data = json.dumps(response).encode()
        if len(data) > _max_message():
            detail = (
                f"session response is {len(data):,} bytes, over the "
                f"{_max_message():,} byte limit; raise "
                "$CORRAL_MAX_WORKER_RESPONSE_BYTES"
            )
            data = json.dumps({"ok": False, "error": detail}).encode()
        writer.write(struct.pack("!I", len(data)) + data)
        await writer.drain()

    server = await asyncio.start_server(serve, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    cancelled = threading.Event()
    worker = asyncio.create_task(
        anyio.to_thread.run_sync(
            lambda: permissions.run_worker(
                "agent",
                (agent, ("127.0.0.1", port, token, handle, snapshot)),
                workspace,
                cancel=cancelled,
                workspace_access=(
                    "read_write"
                    if session.native_tool_workspace is not None
                    else "scratch"
                ),
            ),
        )
    )
    try:
        result = await asyncio.shield(worker)
        return TypeAdapter(AgentOutcome).validate_python(result)
    finally:
        cancelled.set()
        # Complete identity cleanup before the controller releases this session
        # or returns checkpoint ownership to the host user.
        with anyio.CancelScope(shield=True):
            await asyncio.gather(worker, return_exceptions=True)
        server.close()
        for task in tuple(tasks):
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await server.wait_closed()
        for selected in sessions.values():
            if selected is not session:
                await anyio.to_thread.run_sync(selected.environment.shutdown_jobs)
