"""Trusted bootstrap. No model-controlled callable runs before dropping UID."""

# Optional agent imports must occur only in agent bootstraps.

from __future__ import annotations

import asyncio
import base64
import importlib
import os
import sys
from contextlib import suppress
from pathlib import Path

import cloudpickle
from pydantic import TypeAdapter

from corral.runtime._worker_filesystem import (
    bind_bootstrap_parent,
    enter_workspace,
    isolate_network,
)
from corral.runtime.permissions import (
    DENIED,
    drop_privileges,
    framed_reply,
    private_controller_types,
    set_bulk_channel,
)
from corral.runtime.service_channel import set_channel


def main() -> None:
    request, descriptor, bulk_descriptor, *rest = sys.argv[1:]
    service = int(rest[0]) if rest else -1
    # This file is written by the root controller in its private directory.
    with Path(request).open("rb") as stream:
        (
            kind,
            payload,
            uid,
            gid,
            workspace,
            workspace_fd,
            workspace_access,
            resource_mounts,
        ) = cloudpickle.load(stream)
    Path(request).unlink()
    output = os.fdopen(int(descriptor), "wb")
    os.set_inheritable(output.fileno(), False)
    # Bulk payloads leave on their own descriptor. Like the reply channel it is
    # a bare pipe, so it crosses unshare and chroot without any shared path.
    bulk = int(bulk_descriptor)
    os.set_inheritable(bulk, False)

    # The managed Retro launcher opts in to a read-only libpq profile. Load
    # trusted task code before isolation, but create files as the worker UID.
    catalog_password = None
    if (
        kind in {"agent", "terminal", "denario_code"}
        and os.environ.get("RETRO_DB_SERVICE") == "retro"
    ):
        from retrosynthesis import catalog_profile

        catalog_password = catalog_profile.reader_password()
        del os.environ["RETRO_DB_PASSWORD"]

    if kind == "agent":
        from corral.agents.ai_scientist.prompts import load_prompt
        from corral.agents.session import _run_agent_lifecycle
        from corral.runtime.agent_worker import RemoteSession, _DelegatedAgent

        for template in (
            Path(__file__)
            .parents[1]
            .joinpath("agents/ai_scientist/prompts")
            .glob("*.md")
        ):
            load_prompt(template.stem)

        agent, connection = payload
        if isinstance(agent, _DelegatedAgent):
            # Only trusted, installed agent modules may be preloaded as root.
            # The opaque delegate pickle is decoded AFTER the identity change.
            for path in Path(__file__).parents[1].joinpath("agents").rglob("*.py"):
                parts = (
                    path.relative_to(Path(__file__).parents[2]).with_suffix("").parts
                )
                module = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
                with suppress(ImportError):
                    importlib.import_module(module)
        session = RemoteSession(*connection)
    elif kind == "tool":
        tool, arguments = payload
    elif kind == "denario_code":
        # Bind the native executor here so generic tools cannot opt into the
        # managed catalog by supplying a tool name or an executor argument.
        from corral.agents.denario._executor import DenarioCodeExecutor

        tool = DenarioCodeExecutor
        arguments = payload
    elif kind == "terminal":
        from corral.workspace import AbsoluteWorkspaceFilesystem, build_terminal_tool

        tool = build_terminal_tool(AbsoluteWorkspaceFilesystem("/workspace"))
        arguments = payload
    elif kind == "workspace_tool":
        from corral.workspace import AbsoluteWorkspaceFilesystem, build_workspace_tools

        name, arguments = payload
        tools = build_workspace_tools(
            AbsoluteWorkspaceFilesystem(
                "/workspace",
                resource_paths={
                    public: public for _, public in resource_mounts.values()
                },
            )
        )
        try:
            tool = tools[name]
        except KeyError as exc:
            raise ValueError(f"unknown workspace operation: {name!r}") from exc
    else:
        raise ValueError("unknown restricted worker kind")
    private_controller_types()
    # Imported runtimes may have started threads. Fork a single-threaded child
    # so none can retain the original filesystem context across unshare/chroot.
    sys.stdout.flush()
    sys.stderr.flush()
    parent_pid = os.getpid()
    child = os.fork()
    if child:
        output.close()
        os.close(bulk)
        _, status = os.waitpid(child, 0)
        code = os.waitstatus_to_exitcode(status)
        os._exit(code if code >= 0 else 128 - code)
    bind_bootstrap_parent(parent_pid)
    if kind == "tool" and getattr(tool, "network_access", "allowed") == "none":
        isolate_network()
    scratch = enter_workspace(
        workspace,
        Path(request).parent / "root",
        uid,
        gid,
        keep_fds={
            0,
            1,
            2,
            output.fileno(),
            bulk,
            *((service,) if service >= 0 else ()),
        },
        workspace_fd=workspace_fd,
        workspace_access=workspace_access,
        resource_mounts=resource_mounts,
    )
    # Erase controller-only path capabilities before model-controlled code can
    # inspect this frame. The mount namespace now provides the complete view.
    workspace = "/workspace"
    workspace_fd = -1
    resource_mounts = {}
    request = "/.corral-request"
    drop_privileges(
        uid,
        gid,
        workspace,
        scratch=scratch,
        preserve_environment=kind == "agent",
    )
    # Linux clears the parent-death signal when credentials change.
    bind_bootstrap_parent(parent_pid)
    if catalog_password is not None:
        catalog_profile.install_catalog_profile(Path(scratch), catalog_password)
        del catalog_password
    set_bulk_channel(bulk)
    set_channel(service if service >= 0 else None)
    try:
        if kind == "agent":
            if isinstance(agent, _DelegatedAgent):
                agent = cloudpickle.loads(base64.b64decode(agent.blob))
            session._hook_agent = agent
            session._hooks = getattr(agent, "hooks", None)
            result = asyncio.run(
                _run_agent_lifecycle(agent, session, lambda: agent.run_session(session))
            )
        else:
            result = tool.execute(**arguments)
            from corral.core.transition import ToolExecutionResult

            if isinstance(result, ToolExecutionResult):
                raise PermissionError(
                    "restricted tools cannot replace private task state"
                )
            result = {"content": result}
        response = {
            "ok": True,
            "result": TypeAdapter(type(result)).dump_python(result, mode="json"),
        }
    except PermissionError as exc:
        response = {"ok": False, "error": f"{DENIED}: {exc.filename or exc}"}
    except Exception as exc:
        response = {"ok": False, "error": str(exc)}
    with output:
        output.write(framed_reply(response))


if __name__ == "__main__":
    main()
