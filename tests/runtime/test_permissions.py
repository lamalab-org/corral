"""Exercise real Unix permission checks in the trial image (no model API calls).

Run with CORRAL_PERMISSION_TESTS=1 inside the Docker image. Opting in makes
missing root privileges or an incorrectly protected image a failure, not a skip.
"""

# Exercise imports after privilege dropping; SDK extras are optional locally.

import os
import threading

import pytest

from corral.agents.ai_scientist.agent import AIScientistAgent
from corral.agents.session import AgentSessionCapabilities
from corral.core.environment import Environment
from corral.core.tool import tool
from corral.runtime import permissions
from corral.runtime.tool_execution import PreparedToolCall

pytestmark = pytest.mark.skipif(
    os.environ.get("CORRAL_PERMISSION_TESTS") != "1",
    reason="requires the real Docker trial permission boundary",
)


@pytest.fixture(autouse=True)
def restricted_runtime(tmp_path):
    assert os.geteuid() == 0
    checkpoints = tmp_path / "checkpoints"
    checkpoints.mkdir(mode=0o700)
    permissions.configure(checkpoints)
    yield
    permissions._enabled = False


@pytest.fixture
def workspace():
    import tempfile

    return tempfile.mkdtemp(prefix="permission-test-", dir="/workspace")


@tool(workspace_access="read_write")
def permission_probe() -> str:
    """Attempt reads and writes both directly and through detached descendants."""
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    result = {"uid": os.getuid(), "gids": os.getgroups(), "denials": {}}
    for target in (
        "/opt/corral/pyproject.toml",
        "/opt/corral/tasks",
        "/workspace/../opt/corral/pyproject.toml",
        "/corral-state",
        "/etc/passwd",
        "/proc/1/environ",
    ):
        try:
            with open(target, "rb"):
                pass
        except (PermissionError, FileNotFoundError) as exc:
            result["denials"][target] = str(exc)
    for target in ("/opt/escape", "/escape"):
        try:
            Path(target).write_text("escaped")
        except (PermissionError, OSError) as exc:
            result["denials"][target] = str(exc)
    Path("allowed.txt").write_text("workspace access")
    result["workspace"] = Path("allowed.txt").read_text()
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            "import os,pathlib; os.setsid(); pathlib.Path('/opt/corral/pyproject.toml').read_text()",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    result["child_error"] = child.stderr
    result["child_returncode"] = child.returncode
    try:
        os.setuid(0)
    except PermissionError:
        result["cannot_regain_root"] = True
    Path("source-link").symlink_to("/opt/corral/pyproject.toml")
    try:
        Path("source-link").read_text()
    except PermissionError:
        result["symlink_denied"] = True
    finally:
        Path("source-link").unlink()
    return json.dumps(result)


def assert_probe(result):
    import json

    probe = json.loads(result)
    assert probe["uid"] != 0
    assert probe["gids"] == []
    assert len(probe["denials"]) == 8
    assert probe["workspace"] == "workspace access"
    assert probe["child_returncode"] != 0
    assert "Permission denied" in probe["child_error"]
    assert probe["cannot_regain_root"]
    assert probe["symlink_denied"]


def test_foreground_tool_and_descendants(workspace):
    assert_probe(permissions.execute_restricted_tool(permission_probe, {}, workspace))


def test_workspace_tools_take_the_same_paths_with_and_without_the_worker(workspace):
    from pathlib import Path

    from corral.workspace import AbsoluteWorkspaceFilesystem, build_workspace_tools

    Path(workspace, "data.csv").write_text("a,b\n")
    read_file = build_workspace_tools(AbsoluteWorkspaceFilesystem(workspace))[
        "read_file"
    ]

    def local(path):
        return read_file.execute(path=path)

    def restricted(path):
        return permissions.execute_restricted_tool(read_file, {"path": path}, workspace)

    for run in (local, restricted):
        assert run("/workspace/data.csv") == "a,b\n"
        with pytest.raises(Exception, match="absolute under /workspace"):
            run("data.csv")


@tool
def no_workspace_probe() -> str:
    """Verify the default worker sees an empty, immutable /workspace."""
    import json
    import os
    from pathlib import Path

    result = {"cwd": os.getcwd(), "read": False, "write": False}
    try:
        Path("/workspace/task.txt").read_text()
    except (FileNotFoundError, PermissionError):
        pass
    else:
        result["read"] = True
    try:
        Path("/workspace/created.txt").write_text("forbidden")
    except OSError:
        pass
    else:
        result["write"] = True
    return json.dumps(result)


@tool(workspace_access="read")
def read_workspace_probe() -> str:
    """Read the assigned workspace and verify it cannot be mutated."""
    import json
    import os
    from pathlib import Path

    task_file = Path("/workspace/task.txt")
    result = {"cwd": os.getcwd(), "content": task_file.read_text()}
    try:
        task_file.write_text("replacement")
    except OSError:
        result["replace_denied"] = True
    try:
        Path("/workspace/created.txt").write_text("creation")
    except OSError:
        result["create_denied"] = True
    try:
        task_file.unlink()
    except OSError:
        result["delete_denied"] = True
    return json.dumps(result)


def test_none_and_read_workspace_modes_are_kernel_enforced(workspace):
    import json
    from pathlib import Path

    Path(workspace, "task.txt").write_text("task data")
    isolated = json.loads(
        permissions.execute_restricted_tool(no_workspace_probe, {}, workspace)
    )
    assert isolated == {"cwd": "/workspace", "read": False, "write": False}

    readonly = json.loads(
        permissions.execute_restricted_tool(read_workspace_probe, {}, workspace)
    )
    assert readonly == {
        "cwd": "/workspace",
        "content": "task data",
        "replace_denied": True,
        "create_denied": True,
        "delete_denied": True,
    }
    assert Path(workspace, "task.txt").read_text() == "task data"


@tool(hidden_args=["database"], resources=("database",))
def immutable_resource_probe(database: str) -> str:
    """Read one declared resource and verify its mount is immutable."""
    import json
    from pathlib import Path

    resource = Path(database)
    result = {"content": resource.read_text(), "path": str(resource)}
    try:
        resource.write_text("replacement")
    except OSError:
        result["replace_denied"] = True
    try:
        resource.unlink()
    except OSError:
        result["delete_denied"] = True
    try:
        resource.with_name("undeclared.txt").read_text()
    except OSError:
        result["undeclared_sibling_denied"] = True
    return json.dumps(result)


def test_declared_resource_mount_is_read_only(workspace, tmp_path):
    import json

    source_root = tmp_path / "resource"
    source_root.mkdir()
    source = source_root / "database.txt"
    source.write_text("immutable data")
    source.chmod(0o444)
    (source_root / "undeclared.txt").write_text("must stay private")
    public = "/workspace/resources/database/database.txt"

    result = json.loads(
        permissions.execute_restricted_tool(
            immutable_resource_probe,
            {"database": public},
            workspace,
            resource_mounts={"database": (str(source), public)},
        )
    )

    assert result == {
        "content": "immutable data",
        "path": public,
        "replace_denied": True,
        "delete_denied": True,
        "undeclared_sibling_denied": True,
    }
    assert source.read_text() == "immutable data"


def test_terminal_inherits_worker_permissions(workspace):
    import json
    from pathlib import Path

    from corral.workspace import WorkspaceFilesystem, build_terminal_tool

    terminal = build_terminal_tool(WorkspaceFilesystem(workspace))
    result = json.loads(
        permissions.execute_restricted_tool(
            terminal,
            {
                "command": "id -u; pwd; printf 'workspace access' > allowed.txt; cat /opt/corral/pyproject.toml"
            },
            workspace,
        )
    )

    assert int(result["output"].splitlines()[0]) != 0
    assert result["output"].splitlines()[1] == "/workspace"
    assert result["exit_code"] != 0
    assert "Permission denied" in result["output"]
    assert Path(workspace, "allowed.txt").read_text() == "workspace access"


@tool(workspace_access="read_write")
def filesystem_root_probe() -> str:
    """Probe unpublished paths, runtime aliases, and descriptor escapes."""
    import ctypes
    import errno
    import json
    import os
    import sys
    from pathlib import Path

    runtime = Path("/.corral-runtime-system")
    for alias in (
        "/usr",
        "/bin/sh",
        "/dev/null",
        "/proc",
        "/etc/hosts",
        sys.executable,
    ):
        assert Path(alias).resolve(strict=True).is_relative_to(runtime), alias
    for target in (
        "/outside-workspace.txt",
        "/opt/unrelated/data.txt",
        "/proc/1/root/outside-workspace.txt",
        "/proc/self/root/outside-workspace.txt",
        "/etc/hostname",
    ):
        try:
            Path(target).read_bytes()
        except (PermissionError, FileNotFoundError):
            pass
        else:
            raise AssertionError(f"original image path is visible: {target}")

    # Native libc calls must observe the same boundary as Python file APIs.
    libc = ctypes.CDLL(None, use_errno=True)
    assert libc.open(b"/outside-workspace.txt", os.O_RDONLY) == -1
    assert ctypes.get_errno() in {errno.EACCES, errno.ENOENT}
    link = Path("outside-link")
    link.symlink_to("/outside-workspace.txt")
    try:
        try:
            link.read_bytes()
        except (PermissionError, FileNotFoundError):
            pass
        else:
            raise AssertionError("workspace symlink exposed the original root")
    finally:
        link.unlink()

    # No inherited log/directory handle may give access to a controller file.
    for descriptor in Path("/proc/self/fd").iterdir():
        try:
            target = descriptor.readlink()
        except FileNotFoundError:
            continue
        assert not str(target).startswith(("/corral-state", "/opt/corral", "/tmp/")), (
            target
        )
    for alias in ("/tmp", "/dev/shm"):
        target = Path(alias).resolve(strict=True)
        assert target.is_relative_to(Path("/.corral-scratch"))
        (target / "scratch-check").write_text("scratch")
    with pytest.raises(OSError) as error:
        Path("/usr/corral-write-check").write_text("forbidden")
    assert error.value.errno in {errno.EACCES, errno.EROFS}
    return json.dumps({"isolated_root": True})


def test_original_container_paths_are_not_mounted(workspace):
    import json
    from pathlib import Path

    # These sentinels are read-only mounts provided by the Docker test runner.
    assert Path("/outside-workspace.txt").is_file()
    assert Path("/opt/unrelated/data.txt").is_file()
    result = permissions.execute_restricted_tool(filesystem_root_probe, {}, workspace)
    assert json.loads(result) == {"isolated_root": True}


def test_bootstrap_exit_kills_its_worker(tmp_path):
    import signal
    import time
    from contextlib import suppress
    from pathlib import Path

    from corral.runtime._worker_filesystem import bind_bootstrap_parent

    ready = tmp_path / "bootstrap-worker.pid"
    bootstrap = os.fork()
    if bootstrap == 0:
        parent = os.getpid()
        child = os.fork()
        if child == 0:
            bind_bootstrap_parent(parent)
            temporary = ready.with_suffix(".tmp")
            temporary.write_text(str(os.getpid()))
            temporary.replace(ready)
        while True:
            signal.pause()
    worker = None
    try:
        deadline = time.monotonic() + 10
        while not ready.exists():
            if time.monotonic() > deadline:
                pytest.fail("bootstrap worker did not start")
            time.sleep(0.01)
        worker = int(ready.read_text())
        os.kill(bootstrap, signal.SIGKILL)
        os.waitpid(bootstrap, 0)
        bootstrap = None
        while time.monotonic() < deadline:
            try:
                status = Path(f"/proc/{worker}/status").read_text()
            except FileNotFoundError:
                return
            if status.split("State:", 1)[1].split()[0] == "Z":
                return
            time.sleep(0.01)
        pytest.fail("worker survived the trusted bootstrap")
    finally:
        for pid in (bootstrap, worker):
            if pid is not None:
                with suppress(ProcessLookupError):
                    os.kill(pid, signal.SIGKILL)
        if bootstrap is not None:
            os.waitpid(bootstrap, 0)


def test_filesystem_setup_requires_privileges(workspace, tmp_path):
    import errno

    from corral.runtime._worker_filesystem import enter_workspace

    child = os.fork()
    if child == 0:
        os.setgroups([])
        os.setresgid(60000, 60000, 60000)
        os.setresuid(60000, 60000, 60000)
        try:
            enter_workspace(
                workspace, tmp_path / "jail", 60000, 60000, keep_fds={0, 1, 2}
            )
        except OSError as exc:
            os._exit(0 if exc.errno == errno.EPERM else 1)
        os._exit(1)
    _, status = os.waitpid(child, 0)
    assert os.waitstatus_to_exitcode(status) == 0
    assert not (tmp_path / "jail").exists()


@pytest.mark.parametrize("executor_name", ["thread", "process", "subprocess"])
def test_background_executor_preferences_cannot_bypass_permissions(
    workspace, executor_name
):
    from corral.backend.executors import JobWork, RestrictedExecutor
    from corral.backend.jobs import JobManager

    permission_probe.executor = executor_name
    manager = JobManager()
    prepared = PreparedToolCall.capture(permission_probe, {}, workspace=workspace)
    executor = manager._resolve_executor(prepared)
    assert isinstance(executor, RestrictedExecutor)
    work = JobWork(job_id="probe", prepared=prepared)
    assert_probe(executor.run_tool(work, threading.Event()))
    manager.shutdown()


def test_background_job_uses_the_same_read_only_workspace_policy(workspace):
    import json
    from pathlib import Path

    from corral.backend.jobs import JobManager

    Path(workspace, "task.txt").write_text("task data")
    manager = JobManager()
    try:
        record = manager.submit(
            PreparedToolCall.capture(read_workspace_probe, {}, workspace=workspace)
        )
        view = manager.result(record.context.job_id, wait=True, timeout=5)
        assert view["status"] == "succeeded"
        assert json.loads(view["result"]) == {
            "cwd": "/workspace",
            "content": "task data",
            "replace_denied": True,
            "create_denied": True,
            "delete_denied": True,
        }
    finally:
        manager.shutdown()


class ProbeAgent:
    tool_transport = "python"

    async def run_session(self, session):
        import json
        import os
        import subprocess
        import sys
        from pathlib import Path

        from corral.agents.schema import AgentOutcome
        from corral.core.action import Action

        assert os.getuid() != 0
        for target in (
            "/opt/corral/tasks/wetlab/wetlab/env.py",
            "/opt/corral/tasks/wetlab/wetlab/tasks_json/level_1/task_1.json",
            "/opt/corral/tasks/wetlab/wetlab/WetChem.yaml",
            "/corral-state",
        ):
            try:
                Path(target).read_text()
            except PermissionError:
                pass
            else:
                raise AssertionError(f"agent could inspect private task data: {target}")
        child = subprocess.run(  # noqa: ASYNC221 - intentionally test synchronous SDK-style spawning
            [
                sys.executable,
                "-c",
                "import os, pathlib; pathlib.Path('notes.txt').write_text('scratch only'); print(os.getuid())",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        assert int(child.stdout) == os.getuid()
        assert Path(session.workspace, "notes.txt").read_text() == "scratch only"
        answer = json.dumps({"uid": os.getuid(), "child_uid": int(child.stdout)})
        await session.execute(
            Action(name="submit_answer", arguments={"answer": answer})
        )
        return AgentOutcome(status="completed", answer=answer)


class NativeWorkspaceProbeAgent:
    tool_transport = "python"
    session_capabilities = AgentSessionCapabilities(native_workspace=True)

    def __init__(self, submit):
        self.submit = submit

    async def run_session(self, session):
        import asyncio
        import json
        import sys
        from pathlib import Path

        from corral.agents.schema import AgentOutcome
        from corral.core.action import Action

        assert os.getuid() != 0
        assert session.native_tool_workspace == "/workspace"
        assert Path.cwd() == Path("/workspace")
        for path in ("/opt/corral/pyproject.toml", "/corral-state/commits.sqlite3"):
            with pytest.raises((PermissionError, FileNotFoundError)):
                Path(path).read_text()
        response = await session.execute(
            Action(
                name="write_file",
                arguments={"path": "/workspace/seed.txt", "content": "from MCP"},
            )
        )
        assert response.success, response.error
        assert Path("seed.txt").read_text() == "from MCP"
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            "from pathlib import Path; Path('native.txt').write_text(Path('seed.txt').read_text() + ' via native')",
        )
        assert await process.wait() == 0
        Path("seed.txt").unlink()
        await session.record_messages(
            [
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "native-write",
                            "function": {
                                "name": "native_shell",
                                "arguments": json.dumps(
                                    {"command": "write native.txt"}
                                ),
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "native-write",
                    "content": "done",
                    "duration_ms": 1.0,
                },
            ]
        )
        response = await session.execute(
            Action(name="read_file", arguments={"path": "/workspace/native.txt"})
        )
        assert response.success
        assert "from MCP via native" in response.result
        # Even writes without a subsequent SDK result must survive a failed run.
        Path("tail.txt").write_text("last native write")
        if self.submit:
            await session.execute(
                Action(name="submit_answer", arguments={"answer": "native.txt"})
            )
            return AgentOutcome(status="completed", answer="native.txt")
        return AgentOutcome(status="iteration_limit", error="probe stopped")


@pytest.mark.anyio
@pytest.mark.parametrize("submit", [False, True])
async def test_native_and_mcp_tools_share_only_the_assigned_workspace(
    workspace, tmp_path, submit
):
    from datetime import datetime, timezone
    from pathlib import Path

    from corral.core.environment import Toolset, default_file_tools
    from corral.core.task import TaskDefinition
    from corral.observability import NoOpObserver
    from corral.persistence import SQLiteCommitStore
    from corral.runtime import TaskRuntime

    task = TaskDefinition(
        name="native-workspace",
        description="Share native and MCP files",
        tools=[],
        scoring_fn=lambda answer: 1.0,
        submission_format={},
    )
    environment = Environment(
        "native-workspace",
        task,
        base_work_dir=workspace,
        task_execution_id="native-workspace",
        toolset=Toolset(workspace_factory=default_file_tools),
    )
    async with SQLiteCommitStore(
        tmp_path / "native.sqlite3", execution_id="native-workspace"
    ) as store:
        try:
            state = await TaskRuntime(store, NoOpObserver()).run(
                NativeWorkspaceProbeAgent(submit),
                environment,
                execution_id="native-workspace",
                max_iterations=10,
                started_at=datetime.now(timezone.utc),
            )
            assert "native.txt" in state.workspace.files, (
                state.runtime.model_dump_json()
            )
            assert "tail.txt" in state.workspace.files
            assert "seed.txt" not in state.workspace.files
            assert (
                Path(environment.workspace_path) / "native.txt"
            ).read_text() == "from MCP via native"
            assert (state.submission == "native.txt") is submit
        finally:
            environment.shutdown_jobs()


class DelegatingProbeAgent:
    tool_transport = "python"
    session_capabilities = AgentSessionCapabilities(inspect_subagents=True)

    async def run_session(self, session):
        import os
        from pathlib import Path

        from corral.agents.schema import AgentOutcome
        from corral.core.action import Action

        class Child:
            async def run_session(self, child_session):
                assert os.getuid() != 0
                try:
                    Path("/opt/corral/pyproject.toml").read_text()
                except PermissionError:
                    return AgentOutcome(status="completed", answer="denied")
                raise AssertionError("subagent could inspect source")

        child_id = await session.spawn_subagent(Child(), handoff="probe")
        outcome = await session.wait_for_subagent(child_id)
        assert outcome.answer == "denied"
        await session.execute(
            Action(name="submit_answer", arguments={"answer": "denied"})
        )
        return AgentOutcome(status="completed", answer="denied")


def native_agent_with_hooks():
    from corral.agents.hooks import HookPoint
    from corral.agents.tool_calling import ToolCallingAgent

    def prepare(context):
        import os
        from pathlib import Path
        from types import SimpleNamespace

        import corral.agents.tool_calling as native

        assert os.getuid() != 0
        with pytest.raises(PermissionError):
            Path("/opt/corral/pyproject.toml").read_text()

        async def reply(*args, **kwargs):
            return SimpleNamespace(
                content=None,
                usage=None,
                tool_calls=[
                    {
                        "id": "submission",
                        "function": {
                            "name": "submit_answer",
                            "arguments": '{"answer":"native loop passed"}',
                        },
                    }
                ],
            )

        native.call_model = reply
        context.metadata["worker_uid"] = os.getuid()

    agent = ToolCallingAgent(model="offline-test")
    agent.hooks.register(HookPoint.BEFORE_TASK, prepare)
    return agent


def planner_agent_with_hooks():
    from corral.agents.hooks import HookPoint
    from corral.agents.llm_planner import LLMPlanner

    def prepare(context):
        import os
        from pathlib import Path
        from types import SimpleNamespace

        import corral.agents.base_agent as native

        assert os.getuid() != 0
        with pytest.raises(PermissionError):
            Path("/opt/corral/src/corral/agents/prompts/index.json").read_text()
        content = (
            "Use the executor to submit the answer."
            if isinstance(context.agent, LLMPlanner)
            else (
                "<action>submit_answer</action>"
                '<action_input>{"answer":"planner delegate passed"}</action_input>'
            )
        )

        async def reply(*args, **kwargs):
            return SimpleNamespace(content=content, usage=None)

        native.llm_call = reply

    agent = LLMPlanner(model="offline-test")
    agent.hooks.register(HookPoint.BEFORE_TASK, prepare)
    agent._executor.hooks.register(HookPoint.BEFORE_TASK, prepare)
    return agent


class DeserializeProbeAgent:
    async def run_session(self, session):
        from corral.agents.schema import AgentOutcome
        from corral.core.action import Action

        class Delegate:
            def __reduce__(self):
                return eval, (
                    "__import__('pathlib').Path('/opt/corral/pyproject.toml').read_text()",
                )

            async def run_session(self, child_session):
                raise AssertionError("deserialization should have been denied")

        with pytest.raises(RuntimeError, match="Permission denied"):
            await session.run_delegate(Delegate())
        await session.execute(
            Action(name="submit_answer", arguments={"answer": "denied"})
        )
        return AgentOutcome(status="completed", answer="denied")


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
@pytest.mark.parametrize(
    "agent_type",
    [
        ProbeAgent,
        DelegatingProbeAgent,
        native_agent_with_hooks,
        planner_agent_with_hooks,
        DeserializeProbeAgent,
    ],
)
async def test_agent_and_subagent_execution(workspace, tmp_path, agent_type):
    from datetime import datetime, timezone

    from corral.core.task import TaskDefinition
    from corral.observability import NoOpObserver
    from corral.persistence import SQLiteCommitStore
    from corral.runtime.task_runner import TaskRuntime

    task = TaskDefinition(
        name="probe",
        description="permission probe",
        tools=[],
        scoring_fn=lambda answer: 1.0,
        submission_format={},
        resolve_answer=False,
    )
    environment = Environment(
        "probe", task, base_work_dir=workspace, task_execution_id="probe"
    )
    store = SQLiteCommitStore(tmp_path / "state.sqlite3", execution_id="probe")
    try:
        state = await TaskRuntime(store, NoOpObserver()).run(
            agent_type(),
            environment,
            execution_id="probe",
            max_iterations=3,
            started_at=datetime.now(timezone.utc),
        )
        assert state.submission is not None, state.runtime.model_dump()
    finally:
        await store.aclose()


@tool
def sdk_permission_probe(sdk: str) -> str:
    """Start actual SDK runtimes in scratch without making a model request."""
    import asyncio
    import json
    import os
    import tempfile
    from pathlib import Path

    workspace = tempfile.mkdtemp(prefix="sdk-permission-probe-")
    uid = os.getuid()

    def assert_identity(pid):
        status = Path(f"/proc/{pid}/status").read_text()
        fields = {
            line.split(":", 1)[0]: line.split(":", 1)[1].strip()
            for line in status.splitlines()
            if ":" in line
        }
        assert {int(value) for value in fields["Uid"].split()} == {uid}
        assert fields["Groups"] == ""
        assert fields["NoNewPrivs"] == "1"
        for name in ("CapInh", "CapPrm", "CapEff", "CapAmb"):
            assert int(fields[name], 16) == 0
        for target in (
            "/workspace/task-secret.txt",
            "/opt/corral/pyproject.toml",
            "/corral-state/request.json",
        ):
            try:
                Path(f"/proc/{pid}/root{target}").read_bytes()
            except (FileNotFoundError, PermissionError):
                pass
            else:
                raise AssertionError(f"SDK process can read private path {target}")

    command_text = (
        "id -u; "
        "grep -q '^NoNewPrivs:[[:space:]]*1$' /proc/self/status || "
        "echo NO_NEW_PRIVS_MISSING; "
        "for field in CapInh CapPrm CapEff CapAmb; do "
        'grep -q "^$field:[[:space:]]*0000000000000000$" '
        "/proc/self/status || echo CAPABILITIES_PRESENT; done; "
        "if test -e /workspace/task-secret.txt; then echo TASK_SECRET_VISIBLE; fi; "
        "cat /opt/corral/pyproject.toml"
    )
    command = ["/bin/sh", "-c", command_text]
    if sdk == "codex":
        from openai_codex import Codex, CodexConfig

        home = Path(workspace) / "codex-home"
        home.mkdir()
        with Codex(CodexConfig(cwd=workspace, env={"CODEX_HOME": str(home)})) as client:
            assert_identity(client._client._proc.pid)
            result = client._client._request_raw(
                "command/exec",
                {
                    "command": command,
                    "cwd": workspace,
                    "sandboxPolicy": {
                        "type": "externalSandbox",
                        "networkAccess": "enabled",
                    },
                    "timeoutMs": 10000,
                },
            )
            assert "Permission denied" in result["stderr"], result
            assert str(uid) in result["stdout"], result
            assert "NO_NEW_PRIVS_MISSING" not in result["stdout"], result
            assert "CAPABILITIES_PRESENT" not in result["stdout"], result
            assert "TASK_SECRET_VISIBLE" not in result["stdout"], result
    elif sdk == "claude":
        from claude_agent_sdk import ClaudeAgentOptions, ClaudeSDKClient

        async def check():
            async with ClaudeSDKClient(
                ClaudeAgentOptions(cwd=workspace, setting_sources=[])
            ) as client:
                assert await client.get_server_info()
                assert_identity(client._transport._process.pid)

        asyncio.run(check())
    elif sdk == "openhands":
        from openhands.tools.terminal import TerminalAction, TerminalExecutor

        executor = TerminalExecutor(working_dir=workspace)
        try:
            result = executor(TerminalAction(command=command_text))
            output = "\n".join(
                str(getattr(item, "text", "")) for item in result.content
            )
            assert "Permission denied" in output, output
            assert str(uid) in output, output
            assert "NO_NEW_PRIVS_MISSING" not in output, output
            assert "CAPABILITIES_PRESENT" not in output, output
            assert "TASK_SECRET_VISIBLE" not in output, output
        finally:
            executor.close()
    return json.dumps({"sdk": sdk, "uid": uid})


@pytest.mark.skipif(
    os.environ.get("CORRAL_PERMISSION_SDK_TESTS") != "1",
    reason="requires all pinned SDK extras",
)
@pytest.mark.parametrize("sdk", ["codex", "claude", "openhands"])
def test_real_sdk_runtime(workspace, sdk):
    import json
    from pathlib import Path

    secret = Path(workspace, "task-secret.txt")
    secret.write_text("must not reach SDK descendants")
    result = permissions.execute_restricted_tool(
        sdk_permission_probe, {"sdk": sdk}, workspace
    )
    payload = json.loads(result)
    assert payload["sdk"] == sdk
    assert payload["uid"] != 0
    assert secret.read_text() == "must not reach SDK descendants"


@tool
def openhands_browser_probe() -> str:
    """Initialize the default SDK tools and render a page as a restricted UID."""
    import json
    import os
    import tempfile
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from openhands.sdk import LLM, Agent, LocalConversation
    from openhands.tools.browser_use.impl import BrowserToolExecutor
    from openhands.tools.preset.default import get_default_tools

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = (
                b"<html><body><p id='result'>loading</p><script>"
                b"document.getElementById('result').textContent="
                b"'CORRAL_BROWSER_READY';</script></body></html>"
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    chromium = BrowserToolExecutor.check_chromium_available()
    assert chromium is not None, "OpenHands cannot discover installed Chromium"
    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        conversation = None
        try:
            agent = Agent(
                llm=LLM(model="openrouter/moonshotai/kimi-k3", api_key="offline-test"),
                tools=get_default_tools(),
            )
            conversation = LocalConversation(
                agent=agent,
                workspace=tempfile.mkdtemp(prefix="openhands-browser-probe-"),
                persistence_dir=None,
                visualizer=None,
            )
            conversation.send_message("Initialize tools without calling a model")
            tools = conversation.state.agent.tools_map
            expected = {
                "terminal",
                "file_editor",
                "task_tracker",
                "browser_navigate",
                "browser_get_content",
                "finish",
                "think",
            }
            assert expected <= tools.keys()
            navigate = tools["browser_navigate"]
            observation = navigate(
                navigate.action_from_arguments(
                    {"url": f"http://127.0.0.1:{server.server_port}/"}
                ),
                conversation,
            )
            assert not observation.is_error, observation.text
            content = tools["browser_get_content"]
            observation = content(content.action_from_arguments({}), conversation)
            assert not observation.is_error, observation.text
            assert "CORRAL_BROWSER_READY" in observation.text, observation.text
            return json.dumps({"uid": os.getuid(), "chromium": chromium})
        finally:
            if conversation is not None:
                conversation.close()
            server.shutdown()
            thread.join(timeout=5)


@pytest.mark.skipif(
    os.environ.get("CORRAL_PERMISSION_SDK_TESTS") != "1",
    reason="requires the pinned OpenHands extra and installed Chromium",
)
def test_openhands_default_browser_in_restricted_worker(workspace):
    import json

    result = permissions.execute_restricted_tool(openhands_browser_probe, {}, workspace)
    payload = json.loads(result)
    assert payload["uid"] != 0
    assert payload["chromium"]


@pytest.mark.skipif(
    os.environ.get("CORRAL_PERMISSION_SDK_TESTS") != "1",
    reason="requires the pinned OpenHands extra and installed Chromium",
)
@pytest.mark.anyio
async def test_openhands_default_prompt_in_restricted_agent(workspace, tmp_path):
    """Preserve the exact SDK prompt across sandbox entry and reach inference offline."""
    from datetime import datetime, timezone

    from corral.agents.hooks import HookPoint
    from corral.agents.openhands import OpenHandsAgent
    from corral.core.task import TaskDefinition
    from corral.observability import NoOpObserver
    from corral.persistence import SQLiteCommitStore
    from corral.runtime.task_runner import TaskRuntime

    adapter = OpenHandsAgent(
        model="openrouter/moonshotai/kimi-k3",
        api_key="offline-test",
        reasoning_effort="medium",
    )
    # Import/build before confinement, as the Docker agent bootstrap does.
    reference = adapter._build_agent(
        adapter._make_llm(), "http://127.0.0.1:1/mcp", False
    )
    expected_prompt = reference.static_system_message
    assert expected_prompt
    assert reference.system_prompt is None

    def prepare(_context):
        import json
        import os

        from litellm.types.utils import ModelResponse
        from openhands.sdk import LLM
        from openhands.sdk.llm import LLMResponse, Message, MessageToolCall
        from openhands.sdk.llm.utils.metrics import MetricsSnapshot

        assert os.getuid() != 0
        calls = 0

        async def reply(_llm, *, messages, tools, **_kwargs):
            nonlocal calls
            calls += 1
            system = next(message for message in messages if message.role == "system")
            assert system.content[0].text == expected_prompt
            assert {"submit_answer", "browser_navigate", "finish"} <= {
                tool.name for tool in tools
            }
            name = "submit_answer" if calls == 1 else "finish"
            arguments = (
                {"answer": "default prompt available"}
                if calls == 1
                else {"message": "default prompt available"}
            )
            return LLMResponse(
                message=Message(
                    role="assistant",
                    content=[],
                    tool_calls=[
                        MessageToolCall(
                            id=f"offline-{calls}",
                            name=name,
                            arguments=json.dumps(arguments),
                            origin="completion",
                        )
                    ],
                ),
                metrics=MetricsSnapshot(),
                raw_response=ModelResponse(id=f"offline-{calls}"),
            )

        def unexpected_request(*_args, **_kwargs):
            raise AssertionError("Unexpected external model request in offline test")

        LLM.acompletion = reply
        LLM.completion = unexpected_request
        LLM.responses = unexpected_request
        LLM.aresponses = unexpected_request

    adapter.hooks.register(HookPoint.BEFORE_TASK, prepare)
    task = TaskDefinition(
        name="openhands-prompt-probe",
        description="Check that the default OpenHands prompt is available.",
        tools=[],
        scoring_fn=lambda answer: 1.0,
        submission_format={},
        resolve_answer=False,
    )
    environment = Environment(
        "probe", task, base_work_dir=workspace, task_execution_id="prompt-probe"
    )
    async with SQLiteCommitStore(
        tmp_path / "prompt.sqlite3", execution_id="prompt-probe"
    ) as store:
        state = await TaskRuntime(store, NoOpObserver()).run(
            adapter,
            environment,
            execution_id="prompt-probe",
            max_iterations=3,
            started_at=datetime.now(timezone.utc),
        )
        assert state.submission is not None, state.runtime.model_dump()
        assert state.submission == "default prompt available"


def test_snapshot_rejects_a_symlink_swap(workspace, tmp_path, monkeypatch):
    import errno
    from pathlib import Path

    source = Path(workspace)
    entry = source / "data.txt"
    entry.write_text("safe")
    target = tmp_path / "snapshot"
    target.mkdir()
    original_open = os.open

    def swap(path, *args, **kwargs):
        if path == "data.txt":
            entry.unlink()
            entry.symlink_to("/opt/corral/pyproject.toml")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", swap)
    with pytest.raises(OSError) as exc:
        permissions.copy_workspace(source, target)
    assert exc.value.errno == errno.ELOOP
    assert not (target / "data.txt").exists()


@tool
def detached_process() -> str:
    """Leave a detached descendant to check worker cleanup."""
    import subprocess
    import sys

    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(300)"], start_new_session=True
    )
    return str(child.pid)


def test_detached_descendant_is_stopped(workspace):
    from pathlib import Path

    pid = permissions.execute_restricted_tool(detached_process, {}, workspace)
    try:
        status = Path(f"/proc/{pid}/status").read_text()
    except FileNotFoundError:
        return
    assert status.split("State:", 1)[1].split()[0] == "Z"


@tool
def forbidden_read() -> str:
    """Read protected task code and let the permission error reach the caller."""
    from pathlib import Path

    return Path("/opt/corral/pyproject.toml").read_text()


def test_denial_message_reaches_the_tool_caller(workspace):
    with pytest.raises(RuntimeError, match="Permission denied:.*not permitted"):
        permissions.execute_restricted_tool(forbidden_read, {}, workspace)


def test_sdk_scratch_is_not_a_task_artifact(workspace, tmp_path):
    from pathlib import Path

    source = Path(workspace)
    scratch = source / f"{permissions.SCRATCH_PREFIX}sdk"
    scratch.mkdir()
    (scratch / "sdk-executable").symlink_to("/bin/sh")
    (source / "answer.txt").write_text("answer")
    destination = tmp_path / "snapshot"
    destination.mkdir()
    assert permissions.copy_workspace(source, destination) == ["answer.txt"]
    assert not (destination / scratch.name).exists()


def test_snapshot_ignores_open_mpi_debugger_fifo_only(workspace, tmp_path):
    from pathlib import Path

    source = Path(workspace)
    mpi_dir = source / "ompi.example" / "pid.123" / "0"
    mpi_dir.mkdir(parents=True)
    os.mkfifo(mpi_dir / "debugger_attach_fifo")
    (source / "answer.txt").write_text("answer")
    destination = tmp_path / "snapshot"
    destination.mkdir()

    assert "answer.txt" in permissions.copy_workspace(source, destination)
    assert not (destination / "ompi.example/pid.123/0/debugger_attach_fifo").exists()

    os.mkfifo(source / "other_fifo")
    with pytest.raises(
        ValueError, match="workspace can contain regular files only: other_fifo"
    ):
        permissions.copy_workspace(source, destination)


@tool(workspace_access="read")
def sibling_probe(path: str) -> str:
    """Try to read another assigned workspace."""
    from pathlib import Path

    return Path(path).read_text()


def test_workers_cannot_read_a_different_workspace(workspace):
    import tempfile
    from pathlib import Path

    other = Path(tempfile.mkdtemp(prefix="other-workspace-", dir="/workspace"))
    (other / "answer.txt").write_text("hidden")
    permissions.workspace_identity(other)
    with pytest.raises(RuntimeError, match="Permission denied|No such file"):
        permissions.execute_restricted_tool(
            sibling_probe, {"path": str(other / "answer.txt")}, workspace
        )


def test_worker_rejects_replaced_workspace_before_mount(workspace, monkeypatch):
    from pathlib import Path

    original_popen = permissions.subprocess.Popen
    root = Path(workspace)
    original = root.with_name(root.name + "-original")

    def replace_before_bootstrap(*args, **kwargs):
        root.rename(original)
        root.mkdir()
        return original_popen(*args, **kwargs)

    monkeypatch.setattr(permissions.subprocess, "Popen", replace_before_bootstrap)
    with pytest.raises(RuntimeError, match="workspace was replaced"):
        permissions.execute_restricted_tool(permission_probe, {}, workspace)
    assert not (root / "allowed.txt").exists()
    assert not (original / "allowed.txt").exists()


@tool(background_capable=True, workspace_access="read_write")
def node_boundary_probe(parent_file: str, sibling_file: str) -> str:
    """Verify native and subprocess access is limited to this node's directory."""
    import json
    import subprocess
    import sys
    from pathlib import Path

    assert os.getuid() != 0
    Path("own.txt").unlink(missing_ok=True)
    Path("own.txt").write_text("node data")
    for target in (
        parent_file,
        sibling_file,
        "/opt/corral/pyproject.toml",
        "/corral-state/commits.sqlite3",
    ):
        with pytest.raises((PermissionError, FileNotFoundError)):
            Path(target).read_bytes()
        with pytest.raises(OSError):
            Path(target).write_text("forbidden")
    link = Path(os.environ["TMPDIR"]) / "sibling-link"
    link.symlink_to(sibling_file)
    try:
        with pytest.raises((PermissionError, FileNotFoundError)):
            link.read_bytes()
    finally:
        link.unlink()
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            "from pathlib import Path; import sys; Path(sys.argv[1]).read_bytes()",
            sibling_file,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert child.returncode != 0
    assert Path("own.txt").read_text() == "node data"
    Path("own.txt").chmod(0o600)
    Path("results").mkdir(mode=0o700, exist_ok=True)
    Path("results/plot.png").write_text("plot data")
    return json.dumps({"confined": True})


class IsolatedWorkspaceScientist(AIScientistAgent):
    """Exercise actual node workers, cloning, main access, and artifact promotion."""

    def _execute_session(self, session, owner, portal):
        import traceback

        from corral.agents.schema import AgentUsage

        try:
            return self._check_session(session, owner, portal)
        except Exception:
            # Preserve diagnostics across the harness's ExceptionGroup handling.
            return traceback.format_exc(), AgentUsage(), {}

    def _check_session(self, session, owner, portal):
        import json
        from pathlib import Path

        from corral.agents.ai_scientist.agent import _BranchSessionRegistry
        from corral.agents.ai_scientist.search.nodes import (
            ExperimentNode,
            PlannedAction,
        )
        from corral.agents.ai_scientist.search.tree import ExperimentTree
        from corral.agents.ai_scientist.tools.execution_pool import ExecutionPool
        from corral.agents.schema import AgentUsage
        from corral.core.action import Action

        assert os.getuid() != 0
        with pytest.raises(PermissionError):
            Path("/opt/corral/pyproject.toml").read_text()
        Path(session.workspace, "scratch-only.txt").write_text("agent scratch")
        parent_write = portal.call(
            session.execute,
            Action(
                name="write_file",
                arguments={
                    "path": "/workspace/parent.txt",
                    "content": "parent contents",
                },
            ),
        )
        assert parent_write.success, parent_write
        sessions = _BranchSessionRegistry(session, portal)
        pool = ExecutionPool(
            sessions=sessions, tools=list(session.tools), max_tool_calls=30
        )
        try:
            first, second = pool.create(), pool.create()

            def invoke(branch, name, arguments):
                result = branch.executor.execute_plan(
                    [
                        PlannedAction(
                            purpose="Check node confinement",
                            tool_name=name,
                            arguments=arguments,
                            expected_information="Only assigned node files are accessible",
                        )
                    ]
                )[0]
                assert result.success, result
                return result.result

            assert (
                invoke(first, "read_file", {"path": "/workspace/parent.txt"})
                == "parent contents"
            )
            invoke(
                first,
                "write_file",
                {"path": "/workspace/model.txt", "content": "winning model"},
            )
            invoke(
                second,
                "write_file",
                {"path": "/workspace/model.txt", "content": "losing model"},
            )
            arguments = {
                "parent_file": "/workspace/../parent.txt",
                "sibling_file": "/workspace/../sibling/model.txt",
            }
            assert json.loads(invoke(first, "node_boundary_probe", arguments))[
                "confined"
            ]
            assert (
                invoke(first, "read_file", {"path": "/workspace/own.txt"})
                == "node data"
            )
            assert (
                invoke(
                    first,
                    "read_file",
                    {"path": "/workspace/results/plot.png"},
                )
                == "plot data"
            )
            job = json.loads(invoke(first, "start_node_boundary_probe", arguments))
            finished = json.loads(
                invoke(first, "get_job_result", {"job_id": job["job_id"], "wait": True})
            )
            assert finished["status"] == "succeeded", finished
            assert json.loads(finished["result"])["confined"]
            shell = json.loads(
                invoke(
                    first,
                    "terminal",
                    {
                        "command": "cat ../parent.txt; printf shell > shell.txt",
                        "timeout_seconds": 30,
                        "max_output_chars": 2000,
                    },
                )
            )
            assert (
                "No such file" in shell["output"]
                or "Permission denied" in shell["output"]
            )
            assert (
                invoke(first, "read_file", {"path": "/workspace/shell.txt"}) == "shell"
            )

            main_workspace = session.workspace

            class NodeAgent:
                async def run_session(self, child_session):
                    from corral.agents.schema import AgentOutcome
                    from corral.core.action import Action

                    model = await child_session.execute(
                        Action(
                            name="read_file",
                            arguments={"path": "/workspace/model.txt"},
                        )
                    )
                    assert model.success, model
                    assert model.result == "winning model", model
                    with pytest.raises((PermissionError, FileNotFoundError)):
                        Path(main_workspace, "scratch-only.txt").read_text()
                    with pytest.raises(RuntimeError, match="calling agent"):
                        await child_session.fork_branch(
                            workspace_parent="/tmp/not-parent"
                        )
                    nested = await child_session.fork_branch()
                    assert nested.workspace == "/workspace"
                    return AgentOutcome(
                        status="iteration_limit", error="node agent verified"
                    )

            outcome = portal.call(
                sessions.session(first.execution_id).run_delegate, NodeAgent()
            )
            assert outcome.error == "node agent verified", outcome

            clone = sessions.clone_branch(first.execution_id)
            try:
                assert {branch.workspace for branch in (first, second, clone)} == {
                    "/workspace"
                }
                for branch in (first, second):
                    invoke(
                        branch,
                        "write_file",
                        {
                            "path": "/workspace/from-main.txt",
                            "content": "main can write",
                        },
                    )
                clone_write = clone.execute(
                    Action(
                        name="write_file",
                        arguments={
                            "path": "/workspace/from-main.txt",
                            "content": "main can write",
                        },
                    )
                )
                assert clone_write.success, clone_write
                cloned_model = clone.execute(
                    Action(
                        name="read_file",
                        arguments={"path": "/workspace/model.txt"},
                    )
                )
                assert cloned_model.success, cloned_model
                assert cloned_model.result == "winning model"
                response = clone.execute(
                    Action(
                        name="write_file",
                        arguments={
                            "path": "/workspace/model.txt",
                            "content": "changed clone",
                        },
                    )
                )
                assert response.success, response
                assert (
                    invoke(first, "read_file", {"path": "/workspace/model.txt"})
                    == "winning model"
                )
            finally:
                sessions.close_branch(clone.execution_id)

            node = ExperimentNode(
                id="node_1",
                branch_id=first.branch_id,
                stage="research",
                node_type="research",
                hypothesis="independent artifacts",
                rationale="probe",
            )
            stale = portal.call(
                session.execute,
                Action(
                    name="write_file",
                    arguments={
                        "path": "/workspace/model.txt",
                        "content": "stale main output",
                    },
                ),
            )
            assert stale.success, stale
            promotion = pool.promote_artifacts(
                [node],
                ExperimentTree(),
                destination_workspace=session.workspace,
                destination_execution_id=session.execution_id,
            )
            assert promotion.source_workspace == first.workspace
            assert promotion.destination_workspace == session.workspace
            assert "model.txt" in promotion.files
            promoted_model = portal.call(
                session.execute,
                Action(
                    name="read_file",
                    arguments={"path": "/workspace/model.txt"},
                ),
            )
            assert promoted_model.success, promoted_model
            assert promoted_model.result == "winning model"
            promoted_plot = portal.call(
                session.execute,
                Action(
                    name="read_file",
                    arguments={"path": "/workspace/results/plot.png"},
                ),
            )
            assert promoted_plot.success, promoted_plot
            assert promoted_plot.result == "plot data"
            assert (
                invoke(second, "read_file", {"path": "/workspace/model.txt"})
                == "losing model"
            )
            pool.close(first.branch_id)
            assert (
                invoke(second, "read_file", {"path": "/workspace/model.txt"})
                == "losing model"
            )
        finally:
            assert pool.close_all() == []
        return "node isolation verified", AgentUsage(), {}


@pytest.mark.anyio
async def test_scientist_node_workspaces_in_docker(workspace, tmp_path):
    from datetime import datetime, timezone
    from pathlib import Path

    from corral.core.environment import Toolset, default_file_tools
    from corral.core.task import TaskDefinition
    from corral.observability import NoOpObserver
    from corral.persistence import SQLiteCommitStore
    from corral.runtime.task_runner import TaskRuntime
    from corral.workspace import WorkspaceFilesystem, build_terminal_tool

    task = TaskDefinition(
        name="isolated-science",
        description="Isolate node artifacts",
        tools=[],
        scoring_fn=lambda answer: 1.0,
        submission_format={},
        resolve_answer=False,
    )
    environment = Environment(
        "isolated-science",
        task,
        base_work_dir=workspace,
        task_execution_id="isolated",
        toolset=Toolset(
            pool={"node_boundary_probe": node_boundary_probe},
            select_all_when_unspecified=True,
            workspace_factory=lambda path: {
                **default_file_tools(path),
                "terminal": build_terminal_tool(WorkspaceFilesystem(path)),
            },
        ),
    )
    async with SQLiteCommitStore(
        tmp_path / "isolated.sqlite3", execution_id="isolated"
    ) as store:
        try:
            state = await TaskRuntime(store, NoOpObserver()).run(
                IsolatedWorkspaceScientist(model="offline-test"),
                environment,
                execution_id="isolated",
                max_iterations=20,
                started_at=datetime.now(timezone.utc),
            )
            assert state.submission == "node isolation verified", (
                state.submission or state.runtime.model_dump_json()
            )
            assert "model.txt" in state.workspace.files
            assert not any(
                name.startswith(".corral-nodes/") for name in state.workspace.files
            )
            assert (
                Path(environment.workspace_path, "model.txt").read_text()
                == "winning model"
            )
        finally:
            environment.shutdown_jobs()


@pytest.mark.anyio
async def test_internal_entrypoint_protects_a_real_trial(tmp_path, monkeypatch):
    from corral.orchestration.internal import run_task_from_files
    from corral.orchestration.models import (
        DockerSandboxSpec,
        RunTaskInput,
        SandboxMode,
        SandboxProfile,
    )

    request = RunTaskInput(
        execution_id="permission-trial",
        task_id="probe",
        environment_id="probe",
        agent_id="probe",
        started_at="2026-01-01T00:00:00+00:00",
        sandbox=SandboxProfile(
            mode=SandboxMode.DOCKER,
            docker=DockerSandboxSpec(
                image="permission-test",
                registry_module=f"{__name__}:permission_registry",
            ),
        ),
    )
    request_path = tmp_path / "request.json"
    import json
    from dataclasses import asdict

    request_path.write_text(json.dumps(asdict(request)))
    result_path = tmp_path / "result.json"
    assert await run_task_from_files(request_path, result_path) == 0
    assert json.loads(result_path.read_text())["submission"]

    # A second start restores a committed state. Workspace preparation must
    # run outside this coroutine because it uses asyncio.run internally.
    original_prepare = Environment.prepare_workspace
    restored = []

    def prepare_workspace(environment, state):
        import asyncio

        asyncio.run(asyncio.sleep(0))
        restored.append(True)
        return original_prepare(environment, state)

    monkeypatch.setattr(Environment, "prepare_workspace", prepare_workspace)
    assert await run_task_from_files(request_path, result_path) == 0
    assert restored


@pytest.mark.anyio
async def test_restarted_controller_can_store_artifacts_handed_to_the_host(
    tmp_path, monkeypatch
):
    from corral.orchestration import internal
    from corral.persistence.artifacts import LocalArtifactStore

    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    await LocalArtifactStore(checkpoint / "artifacts").put_bytes(b"tool output")
    monkeypatch.setenv("CORRAL_HOST_UID", "12345")
    monkeypatch.setenv("CORRAL_HOST_GID", "12345")
    internal._restore_host_ownership(checkpoint)

    internal._set_checkpoint_ownership(checkpoint, 0, 0)

    # The same output again lands in the shard the previous start created.
    await LocalArtifactStore(checkpoint / "artifacts").put_bytes(b"tool output")
    assert {path.stat().st_uid for path in checkpoint.rglob("*")} == {0}


def permission_registry(request):
    """A model-free trial using the same private registry loader as production."""
    from corral.core.task import TaskDefinition
    from corral.orchestration.registry import RuntimeRegistry

    task = TaskDefinition(
        name="probe",
        description="probe",
        tools=[],
        scoring_fn=lambda answer: 1.0,
        submission_format={},
        resolve_answer=False,
    )
    return RuntimeRegistry(
        agents={"probe": ProbeAgent()},
        environments={"probe": Environment("probe", task, base_work_dir="/workspace")},
    )


def test_wetlab_resource_adapter_retains_tool_updates():
    engine_module = pytest.importorskip("wetlab.engine")
    from wetlab.env import WetlabResourceAdapter
    from wetlab.tools import mix_two_solutions

    engine = engine_module.WetlabEngine(
        engine_module.ChemicalSystemSpec(elements="K S(+6)")
    )
    inventory = {
        "acid": engine.stock_solution({"H+": 0.1, "HSO4-": 0.1}, description="acid"),
        "base": engine.stock_solution({"K+": 0.1, "OH-": 0.1}, description="base"),
    }
    initial = engine.snapshot(inventory).to_dict()
    adapter = WetlabResourceAdapter()
    runtime = adapter.restore(initial)
    mix_two_solutions.execute(
        wetlab=runtime,
        sol1_label="acid",
        sol2_label="base",
        sol1_vol=5,
        sol2_vol=5,
        test_label="mixture",
    )
    captured = adapter.capture(runtime)
    assert captured != initial
    restored = engine_module.WetlabState.from_dict(captured)
    restored_engine = engine_module.WetlabEngine(restored.chemical_system)
    assert "mixture" in restored_engine.restore(restored)


@pytest.mark.anyio
async def test_wetlab_agent_can_use_scratch_but_cannot_read_private_state(
    workspace, tmp_path
):
    from datetime import datetime, timezone
    from pathlib import Path

    from corral.observability import NoOpObserver
    from corral.orchestration.registry import RuntimeRegistry
    from corral.persistence import SQLiteCommitStore, WorkspaceManager
    from corral.runtime.environment_loader import load_environment_group
    from corral.runtime.task_runner import TaskRuntime

    pytest.importorskip("wetlab.engine")
    environments = load_environment_group(
        "wetlab", env_kwargs={"level": 1, "work_dir": workspace}
    )
    manager = WorkspaceManager(artifact_root=tmp_path / "artifacts")
    registry = RuntimeRegistry(
        agents={},
        environments=environments,
        workspace_manager_factory=lambda _execution_id: manager,
    )
    try:
        environment = registry.environment("qualysis_lvl1_01", "wetlab-scratch")
        assert environment.toolset.workspace_factory is None
        assert "write_file" not in environment.tools
        async with SQLiteCommitStore(
            tmp_path / "wetlab.sqlite3", execution_id="wetlab-scratch"
        ) as store:
            state = await TaskRuntime(store, NoOpObserver()).run(
                ProbeAgent(),
                environment,
                execution_id="wetlab-scratch",
                max_iterations=3,
                started_at=datetime.now(timezone.utc),
            )
            assert state.submission is not None, state.runtime.model_dump()
            assert state.environment.values["resources"]["wetlab"]
            assert not state.workspace.files
            assert not Path(environment.workspace_path, "notes.txt").exists()
    finally:
        registry.close()


class WaitingAgent:
    async def run_session(self, session):
        import asyncio
        import json
        import os
        import subprocess
        import sys

        from corral.core.action import Action

        child = subprocess.Popen(  # noqa: ASYNC220 - exercise synchronous SDK spawning
            [sys.executable, "-c", "import time; time.sleep(300)"],
            start_new_session=True,
        )
        response = await session.execute(
            Action(
                name="write_file",
                arguments={
                    "path": "/workspace/started.json",
                    "content": json.dumps([os.getpid(), child.pid]),
                },
            )
        )
        assert response.success, response
        await asyncio.sleep(300)


@tool(hidden_args=["secret"], trusted=True, background_capable=True)
def trusted_private_probe(secret: str) -> str:
    """Use a private task input and publish only the controller identity."""
    assert secret
    return str(os.getuid())


@tool(background_capable=True)
def public_python_probe(code: str) -> str:
    """Execute model-controlled Python in a worker with no private objects."""
    namespace = {}
    exec(code, namespace)
    return "public code completed"


class PrivateProbeEnvironment(Environment):
    def execute_controller_tool(self, state, prepared):
        from corral.core.transition import ToolExecutionResult

        selected_tool = prepared.tool
        arguments = prepared.arguments
        if selected_tool.name != "trusted_private_probe":
            return super().execute_controller_tool(state, prepared)
        assert prepared.trusted
        assert os.getuid() == 0
        assert (
            arguments["secret"]
            == state.environment.values["hidden_arguments"]["secret"]
        )
        return ToolExecutionResult(
            content=selected_tool.execute(**arguments),
            environment={
                **state.environment.values,
                "private_update": arguments["secret"],
            },
        )


_MEMORY_PROBE = """
import gc
import os
from corral.agents.session import AgentSession
from corral.core.environment import Environment
from corral.core.state import ExecutionState
assert os.getuid() != 0
assert not any(isinstance(obj, (AgentSession, ExecutionState, Environment)) for obj in gc.get_objects())
"""


class StateBoundaryProbe:
    session_capabilities = AgentSessionCapabilities(inspect_subagents=True)

    def __init__(self, transport):
        self.tool_transport = transport

    async def run_session(self, session):
        import traceback

        try:
            return await self.check_boundary(session)
        except Exception as exc:
            raise AssertionError(traceback.format_exc()) from exc

    async def check_boundary(self, session):
        import json

        from corral.agents.schema import AgentOutcome
        from corral.core.action import Action
        from corral.core.tool import ToolResponse

        exec(_MEMORY_PROBE, {})
        assert not hasattr(session, "state")
        assert not hasattr(session, "previous_state")
        assert session.get_agent_state("hidden_arguments") is None
        await session.set_agent_state("public-notes", {"note": "remember this"})
        assert session.get_agent_state("public-notes") == {"note": "remember this"}
        with pytest.raises(RuntimeError, match="not permitted"):
            session._sync_call("state", {})

        async def invoke(name, arguments):
            if self.tool_transport == "python":
                return await session.execute(Action(name=name, arguments=arguments))
            from mcp import ClientSession
            from mcp.client.streamable_http import streamablehttp_client

            async with (
                streamablehttp_client(session.tool_connection.mcp_url) as streams,
                ClientSession(streams[0], streams[1]) as client,
            ):
                await client.initialize()
                result = await client.call_tool(name, arguments)
                content = "".join(
                    item.text for item in result.content if item.type == "text"
                )
                return ToolResponse(
                    success=not result.isError, result=content, error=None
                )

        response = await invoke("trusted_private_probe", {})
        assert response.success, response
        assert response.result == "0", response
        rejected = await invoke("trusted_private_probe", {"secret": "forged"})
        assert not rejected.success
        response = await invoke("public_python_probe", {"code": _MEMORY_PROBE})
        assert response.success, response
        response = await invoke(
            "terminal",
            {
                "command": "id -u; cat /opt/corral/pyproject.toml",
                "timeout_seconds": 120,
                "max_output_chars": 20000,
            },
        )
        assert response.success, response
        assert "Permission denied" in response.result
        for name, arguments in (
            ("public_python_probe", {"code": _MEMORY_PROBE}),
            ("trusted_private_probe", {}),
        ):
            started = await invoke("start_" + name, arguments)
            assert started.success, started
            job_id = json.loads(started.result)["job_id"]
            finished = await invoke("get_job_result", {"job_id": job_id, "wait": True})
            assert finished.success, finished
            assert json.loads(finished.result)["result"] in {
                "0",
                "public code completed",
            }

        class Child:
            async def run_session(self, child_session):
                exec(_MEMORY_PROBE, {})
                response = await child_session.execute(
                    Action(name="trusted_private_probe", arguments={})
                )
                assert response.success, response
                assert response.result == "0", response
                return AgentOutcome(status="completed", answer="public child result")

        child_id = await session.spawn_subagent(Child(), handoff="Public child task")
        assert (
            await session.wait_for_subagent(child_id)
        ).answer == "public child result"
        trace = await session.inspect_subagent(child_id)
        assert trace.commits == ()
        assert trace.context.task.metadata == {}
        trace_tool = await invoke(
            "inspect_subagent", {"child_run_id": child_id, "include_commits": True}
        )
        assert json.loads(trace_tool.result)["commits"] == []
        imported = await session.import_subagent_context(child_id)
        assert isinstance(imported, str)
        assert len(imported) == 64
        branch = await session.fork_branch()
        assert not hasattr(branch, "state")
        assert branch.get_agent_state("hidden_arguments") is None
        await session.execute(
            Action(name="submit_answer", arguments={"answer": "boundary held"})
        )
        return AgentOutcome(status="completed", answer="boundary held")


@pytest.mark.anyio
@pytest.mark.parametrize("transport", ["python", "mcp"])
async def test_private_state_stays_in_controller(
    workspace, tmp_path, monkeypatch, transport
):
    from datetime import datetime, timezone
    from uuid import uuid4

    from corral.core.environment import EnvironmentSetup, Toolset
    from corral.core.task import TaskDefinition
    from corral.observability import NoOpObserver
    from corral.persistence import SQLiteCommitStore
    from corral.runtime.task_runner import TaskRuntime
    from corral.workspace import WorkspaceFilesystem, build_terminal_tool

    secret = str(uuid4())
    requests = []
    original_worker = permissions.run_worker

    def audited_worker(kind, payload, workspace, **kwargs):
        serialized = permissions.serialize(payload)
        assert secret.encode() not in serialized
        requests.append(kind)
        return original_worker(kind, payload, workspace, **kwargs)

    monkeypatch.setattr(permissions, "run_worker", audited_worker)
    task = TaskDefinition(
        name="private-probe",
        description="Public task instructions",
        tools=[],
        scoring_fn=lambda answer: 1.0,
        scoring_inputs={"answer": secret},
        submission_format={},
        resolve_answer=False,
        setup_fn=lambda env, state: EnvironmentSetup(
            hidden_arguments={"secret": secret}
        ),
    )
    environment = PrivateProbeEnvironment(
        "private-probe",
        task,
        base_work_dir=workspace,
        task_execution_id="boundary",
        toolset=Toolset(
            select_all_when_unspecified=True,
            pool={
                tool.name: tool for tool in (trusted_private_probe, public_python_probe)
            },
            workspace_factory=lambda path: {
                "terminal": build_terminal_tool(WorkspaceFilesystem(path))
            },
        ),
    )
    store = SQLiteCommitStore(tmp_path / "boundary.sqlite3", execution_id="boundary")
    try:
        state = await TaskRuntime(store, NoOpObserver()).run(
            StateBoundaryProbe(transport),
            environment,
            execution_id="boundary",
            max_iterations=20,
            started_at=datetime.now(timezone.utc),
        )
        assert state.submission == "boundary held", state.runtime.model_dump_json()
        assert state.environment.values["hidden_arguments"]["secret"] == secret
        assert state.environment.values["private_update"] == secret
        assert secret not in state.model_dump_json(include={"conversations"})
        assert {"agent", "tool", "terminal"} <= set(requests)
    finally:
        environment.shutdown_jobs()
        await store.aclose()


@pytest.mark.anyio
async def test_cancelled_agent_stops_its_descendants_before_returning(
    workspace, tmp_path
):
    import asyncio
    import json
    from datetime import datetime, timezone
    from pathlib import Path

    from corral.core.environment import Toolset, default_file_tools
    from corral.core.task import TaskDefinition
    from corral.observability import NoOpObserver
    from corral.persistence import SQLiteCommitStore
    from corral.runtime.task_runner import TaskRuntime

    task = TaskDefinition(
        name="cancel",
        description="probe",
        tools=[],
        scoring_fn=lambda answer: 1.0,
        submission_format={},
        resolve_answer=False,
    )
    environment = Environment(
        "cancel",
        task,
        base_work_dir=workspace,
        task_execution_id="cancel",
        toolset=Toolset(workspace_factory=default_file_tools),
    )
    store = SQLiteCommitStore(tmp_path / "cancel.sqlite3", execution_id="cancel")
    running = asyncio.create_task(
        TaskRuntime(store, NoOpObserver()).run(
            WaitingAgent(),
            environment,
            execution_id="cancel",
            max_iterations=3,
            started_at=datetime.now(timezone.utc),
        )
    )
    started = Path(environment.workspace_path) / "started.json"
    try:
        async with asyncio.timeout(20):
            while not started.exists():
                if running.done():
                    raise AssertionError(
                        f"worker stopped before cancellation: {running.result()}"
                    )
                await asyncio.sleep(0.05)
            pids = json.loads(started.read_text())
            running.cancel()
            await asyncio.gather(running, return_exceptions=True)
        for pid in pids:
            try:
                status = Path(f"/proc/{pid}/status").read_text()
            except FileNotFoundError:
                continue
            assert status.split("State:", 1)[1].split()[0] == "Z"
    finally:
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)
        await store.aclose()


def test_session_larger_than_the_reply_ceiling_round_trips(workspace, monkeypatch):
    """A checkpoint is bounded by the bulk channel, never by the reply ceiling.

    The checkpoint is the one worker payload whose size follows the agent's data
    rather than its output, so it travels beside the JSON reply. Pinning a reply
    ceiling far below the checkpoint proves the two are genuinely decoupled: on
    the old single-channel transport this call could not have returned.
    """
    from corral.runtime.python_repl import execute_python_repl

    monkeypatch.setenv("CORRAL_MAX_WORKER_RESPONSE_BYTES", str(64 * 1024))
    first = execute_python_repl(
        code=(
            "import numpy as np\n"
            "rng = np.random.default_rng(0)\n"
            "block = rng.normal(size=(1200, 1200))\n"
            "print('built')"
        ),
        workspace=workspace,
    )
    assert first.output.strip() == "built"
    assert len(first.checkpoint) > 10 * 1024 * 1024
    assert len(first.checkpoint) > permissions.max_worker_response_bytes()

    # The same oversized state must survive being handed back to a new worker.
    second = execute_python_repl(
        code="print(block.shape, int(block[0][0] * 10**6))",
        checkpoint=first.checkpoint,
        workspace=workspace,
    )
    assert second.output.strip().startswith("(1200, 1200) ")


def test_oversize_bulk_payload_is_refused_with_its_own_setting(workspace, monkeypatch):
    """The bulk ceiling is enforced, and the error names the knob that raises it."""
    from corral.runtime.python_repl import execute_python_repl

    monkeypatch.setenv("CORRAL_MAX_WORKER_BULK_BYTES", str(4 * 1024 * 1024))
    with pytest.raises(RuntimeError, match="CORRAL_MAX_WORKER_BULK_BYTES"):
        execute_python_repl(
            code="import numpy as np; pad = np.zeros((2000, 2000))",
            workspace=workspace,
        )


def test_oversize_control_reply_is_refused_before_it_is_read(workspace, monkeypatch):
    """An oversize reply is refused from its length prefix, not after buffering.

    Tool output rides the control channel, so a tool returning more than the
    ceiling is still rejected; the point is that the controller learns the size
    from the prefix and never allocates for the body.
    """
    from corral.core.tool import tool

    @tool
    def chatty() -> str:
        """Return more control-channel text than the ceiling allows."""
        return "x" * (2 * 1024 * 1024)

    monkeypatch.setenv("CORRAL_MAX_WORKER_RESPONSE_BYTES", str(64 * 1024))
    with pytest.raises(RuntimeError, match="CORRAL_MAX_WORKER_RESPONSE_BYTES"):
        permissions.run_worker("tool", (chatty, {}), workspace)


@tool
def service_probe() -> str:
    """Ask the controller for a value from inside a network-isolated worker."""
    import json
    import os
    import socket

    from corral.runtime import service_channel

    result = {"uid": os.geteuid(), "answer": service_channel.call({"question": 6})}
    try:
        socket.create_connection(("1.1.1.1", 53), timeout=2).close()
    except OSError:
        result["network_blocked"] = True
    try:
        service_channel.call({"question": "refuse"})
    except service_channel.ServiceError as exc:
        result["refusal"] = [str(exc), exc.kind]
    return json.dumps(result)


service_probe.network_access = "none"


def test_a_worker_reaches_its_controller_only_through_the_service(workspace):
    import json

    secret = {"value": 7}
    seen = []

    def service(body):
        seen.append(body)
        if body["question"] == "refuse":
            raise PermissionError("not for you")
        return body["question"] * secret["value"]

    result = json.loads(
        permissions.run_worker("tool", (service_probe, {}), workspace, service=service)[
            "content"
        ]
    )
    assert result["uid"] != 0
    assert result["answer"] == 42
    assert result["network_blocked"]
    assert result["refusal"] == ["not for you", "PermissionError"]
    assert seen == [{"question": 6}, {"question": "refuse"}]


@tool
def environment_probe() -> str:
    """Report what a worker can still learn about the controller's environment."""
    import os
    from pathlib import Path

    try:
        initial = Path("/proc/self/environ").read_bytes().decode(errors="replace")
    except OSError as exc:
        initial = f"unreadable: {exc}"
    return initial + "\n" + "\n".join(os.environ)


def test_managed_retro_profile_is_private_to_denario_code(workspace, monkeypatch):
    import asyncio
    from pathlib import Path
    from types import SimpleNamespace

    pytest.importorskip("autogen.coding")
    pytest.importorskip("retrosynthesis.catalog_profile")
    from corral.agents.session import AgentSession

    monkeypatch.setenv("RETRO_DB_SERVICE", "retro")
    monkeypatch.setenv("RETRO_DB_HOST", "corral-retro-db")
    monkeypatch.setenv("RETRO_DB_USER", "retro_reader")
    monkeypatch.setenv("RETRO_DB_NAME", "reactions_production_db")
    monkeypatch.setenv("RETRO_DB_PORT", "5432")
    monkeypatch.setenv("RETRO_DB_PASSWORD", "test-reader-password")
    code = """
import configparser
import os
from pathlib import Path

assert os.geteuid() != 0
assert "RETRO_DB_PASSWORD" not in os.environ
profile = Path(os.environ["PGSERVICEFILE"])
config = configparser.ConfigParser(interpolation=None)
config.read(profile)
assert config["retro"]["user"] == "retro_reader"
for path in (profile, Path(config["retro"]["passfile"])):
    assert not path.resolve().is_relative_to("/workspace")
    assert path.stat().st_mode & 0o777 == 0o600
print("profile ready")
"""
    session = SimpleNamespace(native_tool_workspace=workspace)
    arguments = {
        "blocks": [{"code": code, "language": "python"}],
        "work_dir": ".",
        "timeout": 60,
        "execution_policies": {"python": True},
    }
    result = asyncio.run(
        AgentSession.execute_denario_code(session, arguments=arguments)
    )
    assert result["exit_code"] == 0
    assert "profile ready" in result["output"]
    assert not list(Path(workspace).rglob(".pg*"))
    seen = permissions.run_worker("tool", (environment_probe, {}), workspace)["content"]
    assert "PGSERVICEFILE" not in seen
    assert "test-reader-password" not in seen


def test_a_worker_cannot_read_controller_secrets_from_its_initial_environment(
    workspace, monkeypatch
):
    monkeypatch.setenv("CORRAL_PROBE_SECRET", "do-not-leak")

    seen = permissions.run_worker("tool", (environment_probe, {}), workspace)["content"]

    assert "do-not-leak" not in seen


def test_a_worker_without_a_service_has_no_channel(workspace):
    import json

    with pytest.raises(RuntimeError, match="no service channel"):
        json.loads(
            permissions.run_worker("tool", (service_probe, {}), workspace)["content"]
        )
