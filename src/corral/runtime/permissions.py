"""Unix identities for model-controlled execution in Docker trials.

The root controller owns source and checkpoints. Workers permanently drop all
three user/group IDs before invoking agent or tool code. Only JSON is accepted
back from workers; untrusted pickle data must never be loaded by the controller.
"""

from __future__ import annotations

import ctypes
import io
import itertools
import json
import os
import signal
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager, suppress
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar
from uuid import uuid4

import cloudpickle

from corral.runtime import service_channel

if TYPE_CHECKING:
    import socket
    from collections.abc import Callable

DENIED = "Permission denied: access outside the trial workspace is not permitted"

#: Ceiling on a worker's JSON control reply. Bulk values travel on their own
#: channel, so this bounds control messages alone: the controller reads the
#: reply's length prefix first and refuses an oversize reply before allocating
#: for it, which is what makes this a memory-safety limit rather than a budget.
#: `$CORRAL_MAX_WORKER_RESPONSE_BYTES` tunes it in either direction.
DEFAULT_MAX_WORKER_RESPONSE_BYTES = 64 * 1024 * 1024

#: Ceiling on one bulk payload, such as a REPL checkpoint. Bulk bytes are
#: spooled to a controller-private file as they arrive, so this bounds disk
#: rather than controller memory and can stand far above the reply ceiling.
#: `$CORRAL_MAX_WORKER_BULK_BYTES` tunes it in either direction.
DEFAULT_MAX_WORKER_BULK_BYTES = 1024 * 1024 * 1024

#: Length prefix on the JSON control reply, read before the reply itself.
_REPLY_PREFIX = struct.Struct("!Q")
#: One bulk record: name length, then payload length. The controller reads this
#: header before the body, so an oversize payload is refused unspooled.
_BULK_RECORD = struct.Struct("!IQ")
#: Bulk payloads move in chunks rather than one write, so neither side needs a
#: buffer the size of the payload.
_BULK_CHUNK = 1024 * 1024


def _configured_bytes(variable: str, default: int) -> int:
    """Read one positive byte-count setting from the environment."""
    configured = os.environ.get(variable, "").strip()
    if not configured:
        return default
    try:
        value = int(configured)
    except ValueError as exc:
        raise ValueError(f"{variable} must be an integer: {configured!r}") from exc
    if value <= 0:
        raise ValueError(f"{variable} must be positive")
    return value


def max_worker_response_bytes() -> int:
    """The configured ceiling on a worker's JSON control reply."""
    return _configured_bytes(
        "CORRAL_MAX_WORKER_RESPONSE_BYTES", DEFAULT_MAX_WORKER_RESPONSE_BYTES
    )


def max_worker_bulk_bytes() -> int:
    """The configured ceiling on one bulk payload from a worker."""
    return _configured_bytes(
        "CORRAL_MAX_WORKER_BULK_BYTES", DEFAULT_MAX_WORKER_BULK_BYTES
    )


#: Worker-side write end of the bulk channel, installed by the trusted
#: bootstrap. It crosses the mount namespace and chroot as a bare descriptor,
#: exactly as the JSON reply channel does; no shared path is ever opened.
_bulk_fd: int | None = None


def set_bulk_channel(descriptor: int | None) -> None:
    """Install this worker's bulk write descriptor (trusted bootstrap only)."""
    global _bulk_fd  # noqa: PLW0603 - one bulk channel per worker process
    _bulk_fd = descriptor


def send_bulk(name: str, payload: str | bytes) -> None:
    """Hand the controller one large value beside the JSON reply.

    Called in a worker. A value sent this way is never embedded in JSON and is
    never held whole in controller memory: the controller spools it straight to
    a private file. Use it for a REPL checkpoint or any payload whose size
    follows the agent's data rather than its output.
    """
    if _bulk_fd is None:
        raise RuntimeError("no bulk channel is available in this worker")
    data = payload.encode() if isinstance(payload, str) else payload
    label = name.encode()
    os.write(_bulk_fd, _BULK_RECORD.pack(len(label), len(data)) + label)
    with memoryview(data) as view:
        offset = 0
        while offset < len(view):
            with view[offset : offset + _BULK_CHUNK] as chunk:
                offset += os.write(_bulk_fd, chunk)


def framed_reply(response: Any) -> bytes:
    """Serialize one control reply with the length prefix the controller reads."""
    body = json.dumps(response).encode()
    return _REPLY_PREFIX.pack(len(body)) + body


POLICY_VERSION = "canonical-workspace-v2"
SCRATCH_PREFIX = ".corral-runtime-"
NODE_WORKSPACE_DIR = ".corral-nodes"
RESOURCE_WORKSPACE_DIR = "resources"
_enabled = False
_guardrails_disabled = False
_identities = itertools.count(20000)
_groups: dict[Path, int] = {}
_node_parents: dict[Path, Path] = {}
_lock = threading.Lock()
_root: Path | None = None


def _restore_prompt(attributes: dict[str, Any]):
    from promptstore import Prompt  # - load only during serialization

    return Prompt(**attributes)


def _reduce_prompt(prompt: Any):
    return _restore_prompt, (
        {
            key: value
            for key, value in vars(prompt).items()
            if key not in {"_template", "variables"}
        },
    )


def _restore_hooks(callbacks: Any):
    from corral.agents.hooks import (  # - avoid session import cycle
        AgentHooks,
    )

    hooks = AgentHooks()
    hooks._hooks = callbacks
    return hooks


def _reduce_hooks(hooks: Any):
    with hooks._lock:
        return _restore_hooks, (dict(hooks._hooks),)


@cache
def private_controller_types() -> tuple[type, ...]:
    """Preload serialization guards before a worker loses source access."""
    from corral.agents.session import AgentSession
    from corral.core.commit import Commit
    from corral.core.environment import Environment
    from corral.core.state import ExecutionState
    from corral.core.task import TaskDefinition

    return AgentSession, ExecutionState, Environment, TaskDefinition, Commit


def serialize(value: Any) -> bytes:
    """Transfer public configuration, refusing captured controller objects."""
    from promptstore import Prompt  # - load only during serialization

    from corral.agents.hooks import AgentHooks

    private_types = private_controller_types()

    class WorkerPickler(cloudpickle.CloudPickler):
        def persistent_id(self, obj: Any) -> None:
            if isinstance(obj, private_types):
                raise ValueError(
                    f"private controller object cannot enter a worker: {type(obj).__name__}"
                )

        dispatch_table: ClassVar[dict] = {
            **cloudpickle.CloudPickler.dispatch_table,
            Prompt: _reduce_prompt,
            AgentHooks: _reduce_hooks,
        }

    stream = io.BytesIO()
    pickler = WorkerPickler(stream)
    pickler.dump(value)
    return stream.getvalue()


def _open_directory(path: str | Path | int) -> int:
    """Pin a directory without following links in any path component."""
    if isinstance(path, int):
        return os.dup(path)
    absolute = Path(os.path.abspath(path))  # noqa: PTH100 - resolve would follow untrusted links
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    descriptor = os.open(absolute.anchor, flags)
    try:
        for component in absolute.parts[1:]:
            child = os.open(component, flags, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = child
        return descriptor
    except BaseException:
        os.close(descriptor)
        raise


def _use_local_workspace_io() -> bool:
    """Use portable path operations only outside the privileged boundary."""
    flags_available = all(
        hasattr(os, name)
        for name in ("O_DIRECTORY", "O_NOFOLLOW", "O_NONBLOCK", "fchmod")
    )
    if enabled():
        if not flags_available:
            raise RuntimeError(
                "Docker permission enforcement requires Unix filesystem APIs"
            )
        return False
    return not (
        flags_available
        and {os.open, os.mkdir} <= os.supports_dir_fd
        and os.listdir in os.supports_fd
    )


def _entries(directory: int, prefix: str = ""):
    """Open entries relative to pinned directory FDs; never follow a link."""
    for name in sorted(os.listdir(directory)):
        # SDK homes can contain sockets and executable aliases. They are private
        # scratch within the workspace, not task artifacts or shared task files.
        if not prefix and (
            name.startswith(SCRATCH_PREFIX)
            or name in {NODE_WORKSPACE_DIR, RESOURCE_WORKSPACE_DIR}
        ):
            continue
        descriptor = os.open(
            name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory
        )
        try:
            status = os.fstat(descriptor)
            relative = prefix + name
            # Open MPI leaves a debugger FIFO in its temporary workspace tree.
            # A FIFO has no bytes to checkpoint and may outlive the process that
            # created it, so omit this one transient entry from snapshots.
            if (
                name == "debugger_attach_fifo"
                and stat.S_ISFIFO(status.st_mode)
                and prefix.split("/", 1)[0].startswith("ompi.")
            ):
                continue
            if not (stat.S_ISREG(status.st_mode) or stat.S_ISDIR(status.st_mode)):
                raise ValueError(
                    f"workspace can contain regular files only: {relative}"
                )
            yield relative, descriptor, status
            if stat.S_ISDIR(status.st_mode):
                yield from _entries(descriptor, relative + "/")
        finally:
            os.close(descriptor)


def copy_workspace(
    source: str | Path | int, destination: str | Path | int
) -> list[str]:
    """Copy task files, using pinned descriptors for privileged operations."""
    if _use_local_workspace_io():
        from corral.runtime.local_workspaces import copy_local_workspace

        return copy_local_workspace(source, destination)
    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    source_fd = _open_directory(source)
    try:
        destination_fd = _open_directory(destination)
        try:
            destination_gid = os.fstat(destination_fd).st_gid
            copied = []
            for relative, descriptor, status in _entries(source_fd):
                parent = os.dup(destination_fd)
                try:
                    parts = relative.split("/")
                    for component in parts[:-1]:
                        next_parent = os.open(component, directory_flags, dir_fd=parent)
                        os.close(parent)
                        parent = next_parent
                    if stat.S_ISDIR(status.st_mode):
                        with suppress(FileExistsError):
                            os.mkdir(parts[-1], mode=0o770, dir_fd=parent)
                        existing = os.open(parts[-1], directory_flags, dir_fd=parent)
                        try:
                            if enabled():
                                os.fchown(existing, 0, destination_gid)
                            os.fchmod(existing, (status.st_mode & 0o777) | 0o2770)
                        finally:
                            os.close(existing)
                    else:
                        target = os.open(
                            parts[-1],
                            os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK,
                            0o660,
                            dir_fd=parent,
                        )
                        try:
                            if not stat.S_ISREG(os.fstat(target).st_mode):
                                raise ValueError(
                                    "workspace destination must be a regular file"
                                )
                            # The controller's private umask must not hide newly
                            # promoted outputs from the owning workspace group.
                            # It lacks FSETID, so directory setgid inheritance
                            # cannot be relied on for controller-created files.
                            if enabled():
                                os.fchown(target, 0, destination_gid)
                            os.fchmod(target, (status.st_mode & 0o777) | 0o660)
                            os.ftruncate(target, 0)
                            while chunk := os.read(descriptor, 1024 * 1024):
                                view = memoryview(chunk)
                                while view:
                                    view = view[os.write(target, view) :]
                        finally:
                            os.close(target)
                        copied.append(relative)
                finally:
                    os.close(parent)
            return copied
        finally:
            os.close(destination_fd)
    finally:
        os.close(source_fd)


def create_node_workspace(parent: str, source: str) -> str:
    """Allocate a sibling node directory and copy only its parent's task files."""
    if _use_local_workspace_io():
        from corral.runtime.local_workspaces import create_local_node_workspace

        return create_local_node_workspace(parent, source)
    parent_path = Path(os.path.abspath(parent))  # noqa: PTH100 - do not follow links
    source_path = Path(os.path.abspath(source))  # noqa: PTH100 - do not follow links
    if not source_path.is_relative_to(parent_path):
        raise ValueError("node source must belong to its parent workspace")
    if enabled():
        # The main worker already has this group. Children use the same group
        # so it can inspect their files; their private mounts enforce isolation.
        workspace_identity(parent)
    parent_fd = _open_directory(parent)
    try:
        with suppress(FileExistsError):
            os.mkdir(NODE_WORKSPACE_DIR, mode=0o2770, dir_fd=parent_fd)
        nodes_fd = os.open(
            NODE_WORKSPACE_DIR,
            os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
            dir_fd=parent_fd,
        )
        try:
            if enabled():
                os.fchown(nodes_fd, 0, _groups[parent_path])
                os.fchmod(nodes_fd, 0o2770)
            name = uuid4().hex
            os.mkdir(name, mode=0o2770, dir_fd=nodes_fd)
            node_fd = os.open(
                name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=nodes_fd
            )
            try:
                copy_workspace(source, node_fd)
            finally:
                os.close(node_fd)
        finally:
            os.close(nodes_fd)
    finally:
        os.close(parent_fd)
    node = parent_path / NODE_WORKSPACE_DIR / name
    if enabled():
        with _lock:
            _node_parents[node] = parent_path
        workspace_identity(node)
    return str(node)


@contextmanager
def snapshot_source(source: str | Path):
    """Give artifact storage an immutable-to-agents, safely opened copy."""
    if _root is None:
        raise RuntimeError("Docker permission enforcement has not been configured")
    with tempfile.TemporaryDirectory(dir=_root) as directory:
        copy_workspace(source, directory)
        yield Path(directory)


def prepare_image() -> None:
    """Protect image data while retaining the public OS/language runtime."""
    for name in (
        "/opt/corral",
        "/root",
        "/home",
        "/var",
        "/run",
        "/srv",
        "/mnt",
        "/media",
        "/boot",
    ):
        directory = Path(name)
        if directory.is_dir() and not directory.is_symlink():
            os.chown(directory, 0, 0)
            directory.chmod(0o700)
    # DNS, certificates, and the dynamic loader need these particular resources;
    # other image configuration is private, including passwd and package config.
    public = (
        "ssl/certs",
        "pki/tls/certs",
        "ca-certificates",
        "alternatives",
        "resolv.conf",
        "hosts",
        "nsswitch.conf",
        "localtime",
        "ld.so.cache",
    )
    generated = {Path("/etc/hosts"), Path("/etc/resolv.conf"), Path("/etc/hostname")}
    for directory, directories, files in os.walk("/etc", followlinks=False):
        for name in (*directories, *files):
            entry = Path(directory) / name
            if not entry.is_symlink() and entry not in generated:
                entry.chmod(entry.stat().st_mode & 0o700)
    Path("/etc").chmod(0o711)
    for name in public:
        entry = Path("/etc") / name
        if not entry.exists():
            continue
        for parent in entry.parents:
            if parent == Path("/etc"):
                break
            parent.chmod(0o711)
        if not entry.is_symlink() and entry not in generated:
            entry.chmod(0o755 if entry.is_dir() else 0o644)
        if entry.is_dir():
            for child in entry.rglob("*"):
                if not child.is_symlink():
                    child.chmod(0o755 if child.is_dir() else 0o644)


def enabled() -> bool:
    return _enabled


def controller_directory() -> Path:
    """Return the checkpoint directory of the active guarded trial."""
    if not enabled() or _root is None:
        raise RuntimeError("guarded Docker controller is not configured")
    return _root.parent


def guardrails_disabled() -> bool:
    """Whether the trusted Docker bootstrap selected the unconfined ablation."""
    return _guardrails_disabled


def configure(checkpoints: Path, *, guardrails: bool = True) -> None:
    """Select confinement in the trusted, container-only entry point."""
    global _enabled, _root, _guardrails_disabled  # noqa: PLW0603 - one trusted policy per trial process
    if sys.platform != "linux" or os.geteuid() != 0:
        raise RuntimeError(
            "Docker permission enforcement requires a root Linux controller"
        )
    source = Path(__file__).resolve().parents[3]
    if source != Path("/opt/corral"):
        raise RuntimeError("Docker source must be installed privately at /opt/corral")
    for private in (source, checkpoints):
        status = private.stat()
        if status.st_uid != 0 or status.st_mode & 0o077:
            raise RuntimeError(
                f"Private Docker directory must be root-owned mode 0700: {private}"
            )
    if Path("/etc/passwd").stat().st_mode & 0o077:
        raise RuntimeError(
            "Docker image has not been prepared for Unix worker permissions"
        )
    # Runtime policy comes from this launch, never a recovered ledger's scaffold.
    # Keep image validation above active for both modes.
    _guardrails_disabled = not guardrails
    if not guardrails:
        _enabled = False
        return
    # /tmp and shared memory otherwise provide writable paths outside workspace.
    for private in (Path("/tmp"), Path("/dev/shm")):
        os.chown(private, 0, 0)
        private.chmod(0o700)
    os.umask(0o077)
    Path("/workspace").chmod(0o711)
    _root = checkpoints / "workers"
    _root.mkdir(mode=0o700, exist_ok=True)
    _enabled = True


def workspace_identity(
    workspace: str | Path, *, descriptor: int | None = None
) -> tuple[int, int]:
    root = Path(os.path.abspath(workspace))  # noqa: PTH100 - do not follow links
    if root == Path("/workspace") or not root.is_relative_to("/workspace"):
        raise ValueError("workers require an assigned directory below /workspace")
    with _lock:
        parent = _node_parents.get(root)
        if root not in _groups:
            if parent is not None:
                _groups[root] = _groups[parent]
            elif any(
                root.is_relative_to(existing) or existing.is_relative_to(root)
                for existing in _groups
            ):
                raise ValueError("nested workspaces must be assigned by the controller")
            else:
                _groups[root] = next(_identities)
        gid = _groups[root]
        uid = next(_identities)
    # Parent directories are traversable, but only the assigned group can enter
    # a materialization. The controller needs DAC_OVERRIDE for hostile file modes.
    descriptor = _open_directory(root if descriptor is None else descriptor)
    try:
        _allow_workspace_group(descriptor, gid)
    finally:
        os.close(descriptor)
    return uid, gid


def _allow_workspace_group(descriptor: int, gid: int) -> None:
    os.fchown(descriptor, 0, gid)
    os.fchmod(descriptor, 0o2770)
    for _name, entry, status in _entries(descriptor):
        os.fchown(entry, 0, gid)
        os.fchmod(
            entry,
            (status.st_mode & 0o777)
            | (0o2770 if stat.S_ISDIR(status.st_mode) else 0o660),
        )


def public_worker_environment() -> dict[str, str]:
    """Return the runtime settings shared with uncredentialed workers."""
    return {
        name: os.environ[name]
        for name in (
            "HOME",
            "TMPDIR",
            "XDG_CACHE_HOME",
            "LANG",
            "LC_ALL",
            "LD_LIBRARY_PATH",
            # Retain the launcher's GPU assignment across tool workers.
            "CUDA_VISIBLE_DEVICES",
            "CUDA_HOME",
            "CUDA_PATH",
            "NVIDIA_VISIBLE_DEVICES",
            # Numeric libraries may be imported only after this boundary.
            # Keep resource controls while stripping provider credentials.
            "OPENBLAS_NUM_THREADS",
            "OPENBLAS_DEFAULT_NUM_THREADS",
            "OMP_NUM_THREADS",
            "OMP_THREAD_LIMIT",
            "MKL_NUM_THREADS",
            "BLIS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "NUMEXPR_MAX_THREADS",
            "CORRAL_REPL_ADDRESS_SPACE_BYTES",
            "PATH",
            "PYTHONPATH",
            # Windows needs the system root for side-by-side DLL loading and
            # the command interpreter and profile paths for local SDKs.
            "SYSTEMROOT",
            "WINDIR",
            "SYSTEMDRIVE",
            "COMSPEC",
            "PATHEXT",
            "TEMP",
            "TMP",
            "USERPROFILE",
            "APPDATA",
            "LOCALAPPDATA",
            "REQUESTS_CA_BUNDLE",
            "SSL_CERT_FILE",
        )
        if name in os.environ
    }


def drop_privileges(
    uid: int,
    gid: int,
    workspace: str,
    *,
    scratch: str | None = None,
    preserve_environment: bool = False,
) -> None:
    """Irreversibly enter the worker identity before running supplied code."""
    if os.geteuid() != 0 or uid <= 0 or gid <= 0:
        raise RuntimeError("restricted workers must start at the trusted bootstrap")
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(38, 1, 0, 0, 0):  # PR_SET_NO_NEW_PRIVS
        raise OSError(ctypes.get_errno(), "cannot set no_new_privs")
    os.setgroups([])
    os.setresgid(gid, gid, gid)
    os.setresuid(uid, uid, uid)
    if os.getresuid() != (uid, uid, uid) or os.getresgid() != (gid, gid, gid):
        raise RuntimeError("failed to drop worker privileges")
    status = Path("/proc/self/status").read_text()
    for field in ("CapInh", "CapPrm", "CapEff", "CapAmb"):
        if int(status.split(field + ":", 1)[1].splitlines()[0].strip(), 16):
            raise RuntimeError(f"worker retained Linux capabilities: {field}")
    os.umask(0o007)
    os.chdir(workspace)
    if scratch is None:
        scratch = tempfile.mkdtemp(prefix=SCRATCH_PREFIX, dir=workspace)
    if not preserve_environment:
        public_environment = public_worker_environment()
        os.environ.clear()
        os.environ.update(public_environment)
    os.environ.update(HOME=scratch, TMPDIR=scratch, XDG_CACHE_HOME=scratch + "/.cache")
    tempfile.tempdir = scratch


def _kill_identity(uid: int) -> None:
    """Stop descendants, including detached processes and racing forks."""
    deadline = time.monotonic() + 5
    while True:
        found = False
        for status in Path("/proc").glob("[0-9]*/status"):
            try:
                text = status.read_text()
                fields = text.split("Uid:", 1)[1].splitlines()[0].split()
                if (
                    int(fields[0]) != uid
                    or text.split("State:", 1)[1].split()[0] == "Z"
                ):
                    continue
                found = True
                pid = int(status.parent.name)
                os.kill(pid, signal.SIGSTOP)
                os.kill(pid, signal.SIGKILL)
            except (FileNotFoundError, ProcessLookupError):
                continue
        if not found:
            return
        if time.monotonic() >= deadline:
            raise RuntimeError("restricted worker descendants could not be stopped")
        time.sleep(0.01)


def run_worker(
    kind: str,
    payload: Any,
    workspace: str,
    *,
    cancel: threading.Event | None = None,
    max_response_bytes: int | None = None,
    workspace_access: str | None = None,
    share_workspace_outputs: bool = False,
    resource_mounts: dict[str, tuple[str, str]] | None = None,
    service: Callable[[Any], Any] | None = None,
    service_workers: int = 16,
) -> Any:
    """Run one trusted bootstrap, then accept an unprivileged JSON result.

    ``service``, when given, answers requests the worker sends with
    :func:`corral.runtime.service_channel.call` while it runs. It runs on a
    controller thread, so it can hold what the worker must never see.
    Set `share_workspace_outputs` when a running agent needs direct access
    to files written by this worker under its separate identity.
    """
    result, _ = run_worker_with_bulk(
        kind,
        payload,
        workspace,
        cancel=cancel,
        max_response_bytes=max_response_bytes,
        workspace_access=workspace_access,
        share_workspace_outputs=share_workspace_outputs,
        resource_mounts=resource_mounts,
        service=service,
        service_workers=service_workers,
    )
    return result


def run_worker_with_bulk(
    kind: str,
    payload: Any,
    workspace: str,
    *,
    cancel: threading.Event | None = None,
    max_response_bytes: int | None = None,
    workspace_access: str | None = None,
    share_workspace_outputs: bool = False,
    resource_mounts: dict[str, tuple[str, str]] | None = None,
    service: Callable[[Any], Any] | None = None,
    service_workers: int = 16,
) -> tuple[Any, dict[str, bytes]]:
    """Run one worker, returning its JSON result and any bulk payloads it sent.

    Bulk payloads arrive on a separate descriptor and are spooled to a private
    file as they stream in, so a large one costs controller disk rather than a
    multiple of itself in controller memory.
    """
    if not enabled() or _root is None:
        raise RuntimeError("restricted workers require Docker permission enforcement")
    descriptor = _open_directory(workspace)
    try:
        return _run_worker(
            kind,
            payload,
            workspace,
            descriptor,
            cancel=cancel,
            max_response_bytes=max_response_bytes or max_worker_response_bytes(),
            max_bulk_bytes=max_worker_bulk_bytes(),
            workspace_access=(
                ("scratch" if kind == "agent" else "none")
                if workspace_access is None
                else workspace_access
            ),
            resource_mounts=resource_mounts or {},
            service=service,
            service_workers=service_workers,
        )
    finally:
        try:
            root = Path(workspace)
            if root in _node_parents or (share_workspace_outputs and root in _groups):
                # A tool may create mode-0600 outputs. Once it and its children
                # have stopped, restore the running agent's workspace access.
                _allow_workspace_group(descriptor, _groups[root])
        finally:
            os.close(descriptor)


def _run_worker(
    kind: str,
    payload: Any,
    workspace: str,
    workspace_fd: int,
    *,
    cancel: threading.Event | None,
    workspace_access: str,
    resource_mounts: dict[str, tuple[str, str]],
    max_response_bytes: int,
    max_bulk_bytes: int,
    service: Callable[[Any], Any] | None = None,
    service_workers: int = 16,
) -> tuple[Any, dict[str, bytes]]:
    uid, gid = workspace_identity(workspace, descriptor=workspace_fd)
    with tempfile.TemporaryDirectory(dir=_root) as directory:
        request = Path(directory) / "input.pkl"
        request.write_bytes(
            serialize(
                (
                    kind,
                    payload,
                    uid,
                    gid,
                    workspace,
                    workspace_fd,
                    workspace_access,
                    resource_mounts,
                )
            )
        )
        request.chmod(0o600)
        reader, writer = os.pipe()
        bulk_reader, bulk_writer = os.pipe()
        output: list[bytes] = []
        bulk: dict[str, bytes] = {}
        refused: list[str] = []

        def read_result() -> None:
            # The length prefix is read first so an oversize reply is refused
            # before the controller allocates room for it.
            with os.fdopen(reader, "rb") as stream:
                header = stream.read(_REPLY_PREFIX.size)
                if len(header) < _REPLY_PREFIX.size:
                    # A worker that died before replying leaves an empty result,
                    # which the caller reports with the worker's own log.
                    output.append(b"")
                    return
                (length,) = _REPLY_PREFIX.unpack(header)
                if length > max_response_bytes:
                    refused.append(
                        f"control reply is {length:,} bytes, over the "
                        f"{max_response_bytes:,} byte limit; raise "
                        "$CORRAL_MAX_WORKER_RESPONSE_BYTES, or send the large "
                        "value on the bulk channel instead"
                    )
                    return
                output.append(stream.read(length))

        def read_bulk() -> None:
            with os.fdopen(bulk_reader, "rb") as stream:
                while header := stream.read(_BULK_RECORD.size):
                    if len(header) < _BULK_RECORD.size:
                        refused.append("bulk record header was truncated")
                        return
                    name_length, length = _BULK_RECORD.unpack(header)
                    if length > max_bulk_bytes:
                        refused.append(
                            f"bulk payload is {length:,} bytes, over the "
                            f"{max_bulk_bytes:,} byte limit; raise "
                            "$CORRAL_MAX_WORKER_BULK_BYTES"
                        )
                        return
                    name = stream.read(name_length).decode(errors="replace")
                    spool = Path(directory) / f"bulk-{len(bulk)}.bin"
                    remaining = length
                    with spool.open("wb") as sink:
                        while remaining:
                            chunk = stream.read(min(remaining, _BULK_CHUNK))
                            if not chunk:
                                refused.append(f"bulk payload {name!r} was truncated")
                                return
                            sink.write(chunk)
                            remaining -= len(chunk)
                    # One copy, made after the payload is safely on disk.
                    bulk[name] = spool.read_bytes()
                    spool.unlink()

        thread = threading.Thread(target=read_result, daemon=True)
        thread.start()
        bulk_thread = threading.Thread(target=read_bulk, daemon=True)
        bulk_thread.start()
        server: service_channel.ServiceServer | None = None
        service_end: socket.socket | None = None
        if service is not None:
            controller_end, service_end = service_channel.socket_pair()
            server = service_channel.ServiceServer(
                controller_end,
                service,
                workers=service_workers,
                max_message_bytes=max_response_bytes,
            ).start()
        service_fd = service_end.fileno() if service_end is not None else -1
        try:
            with tempfile.TemporaryFile(dir=_root) as log:
                process = subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "corral.runtime._permission_worker",
                        str(request),
                        str(writer),
                        str(bulk_writer),
                        str(service_fd),
                    ],
                    stdin=subprocess.DEVNULL,
                    # A write-only pipe is the only log handle inherited by the
                    # worker; never expose the controller's private log file FD.
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    # Environment factories may add private task import roots.
                    # The fresh trusted bootstrap needs the same module paths.
                    env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
                    pass_fds=(
                        writer,
                        bulk_writer,
                        workspace_fd,
                        *((service_fd,) if service_fd >= 0 else ()),
                    ),
                    start_new_session=True,
                )
                if service_end is not None:
                    service_end.close()
                    service_end = None

                def read_log() -> None:
                    with process.stdout as stream:
                        while chunk := stream.read(64 * 1024):
                            log.write(chunk)

                log_thread = threading.Thread(target=read_log, daemon=True)
                log_thread.start()
                os.close(writer)
                writer = -1
                os.close(bulk_writer)
                bulk_writer = -1
                try:
                    while True:
                        try:
                            process.wait(timeout=0.1)
                            break
                        except subprocess.TimeoutExpired:
                            if cancel is not None and cancel.is_set():
                                _kill_identity(uid)
                                process.kill()
                                process.wait()
                                raise RuntimeError(
                                    "restricted worker cancelled"
                                ) from None
                finally:
                    _kill_identity(uid)
                    thread.join(timeout=5)
                    bulk_thread.join(timeout=5)
                    log_thread.join(timeout=5)
                if log_thread.is_alive():
                    raise RuntimeError("restricted worker log stream did not close")
                if bulk_thread.is_alive():
                    raise RuntimeError("restricted worker bulk stream did not close")
                if refused:
                    raise RuntimeError(f"restricted worker {refused[0]}")
                if not output or thread.is_alive():
                    raise RuntimeError("restricted worker returned an invalid response")
                if process.returncode or not output[0]:
                    log.seek(0, os.SEEK_END)
                    log.seek(max(0, log.tell() - 16000))
                    raise RuntimeError(
                        "restricted worker failed: "
                        + log.read().decode(errors="replace")
                    )
                response = json.loads(output[0])
                if not response["ok"]:
                    raise RuntimeError(response["error"])
                return response["result"], bulk
        finally:
            for descriptor in (writer, bulk_writer):
                if descriptor >= 0:
                    os.close(descriptor)
            if service_end is not None:
                service_end.close()
            if server is not None:
                server.close()


def execute_restricted_tool(
    tool: Any,
    arguments: dict[str, Any],
    workspace: str,
    *,
    resource_mounts: dict[str, tuple[str, str]] | None = None,
    cancel: threading.Event | None = None,
    prepared: Any | None = None,
) -> Any:
    """Execute an untrusted tool with exactly its declared OS capabilities."""
    return _run_public_tool(
        tool,
        arguments,
        workspace,
        resource_mounts=resource_mounts or {},
        cancel=cancel,
        prepared=prepared,
    )


def visible_argument_error(tool: Any, arguments: dict[str, Any]) -> str | None:
    """Validate normalized public arguments before injecting private data."""
    from jsonschema import Draft202012Validator

    schema = {
        **tool.params_json_schema,
        "required": [argument.name for argument in tool.arguments if argument.required],
        "additionalProperties": False,
    }
    error = next(Draft202012Validator(schema).iter_errors(arguments), None)
    return None if error is None else f"invalid visible tool arguments: {error.message}"


def _run_public_tool(
    tool: Any,
    arguments: dict[str, Any],
    workspace: str,
    *,
    cancel: threading.Event | None = None,
    resource_mounts: dict[str, tuple[str, str]] | None = None,
    prepared: Any | None = None,
) -> Any:
    hidden_arg_names = set(
        prepared.hidden_arg_names
        if prepared is not None
        else getattr(tool, "hidden_args", ())
    )
    workspace_args = set(
        prepared.workspace_args
        if prepared is not None
        else getattr(tool, "workspace_args", ())
    )
    resources = set(
        prepared.resources if prepared is not None else getattr(tool, "resources", ())
    )
    resource_args = resources & hidden_arg_names
    if hidden_arg_names - workspace_args - resource_args:
        raise PermissionError(
            "restricted tools cannot receive hidden arguments; "
            "private inputs require explicitly trusted task logic"
        )
    public = {
        name: value for name, value in arguments.items() if name not in hidden_arg_names
    }
    if prepared is None and (error := visible_argument_error(tool, public)):
        raise ValueError(error)
    public.update(dict.fromkeys(workspace_args, "/workspace"))
    public.update(
        {name: arguments[name] for name in resource_args if name in arguments}
    )
    access: Any = (
        prepared.workspace_access
        if prepared is not None
        else getattr(tool, "workspace_access", "none")
    )
    access = access.value if hasattr(access, "value") else str(access)
    operation = (
        prepared.worker_operation
        if prepared is not None
        else getattr(tool, "worker_operation", None)
    )
    if operation == "terminal":
        result = run_worker(
            "terminal",
            public,
            workspace,
            cancel=cancel,
            workspace_access=access,
            resource_mounts=resource_mounts,
        )
    elif isinstance(operation, str) and operation.startswith("workspace:"):
        result = run_worker(
            "workspace_tool",
            (operation.removeprefix("workspace:"), public),
            workspace,
            cancel=cancel,
            workspace_access=access,
            resource_mounts=resource_mounts,
        )
    else:
        result = run_worker(
            "tool",
            (tool, public),
            workspace,
            cancel=cancel,
            workspace_access=access,
            resource_mounts=resource_mounts,
        )
    return result["content"]


if __name__ == "__main__":
    if sys.argv[1:] != ["--prepare-image"]:
        raise SystemExit("expected --prepare-image")
    prepare_image()
