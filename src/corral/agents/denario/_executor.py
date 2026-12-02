"""Prepare and run native Denario code blocks in the trial workspace."""

import asyncio
import contextlib
import json
import os
import signal
import sys
from pathlib import Path


def _prepare_code_directory(workspace: Path, work_dir: str, blocks: list[dict]) -> Path:
    from autogen.coding.utils import _get_file_name_from_content

    directory = (workspace / work_dir).resolve()
    if not directory.is_relative_to(workspace):
        raise ValueError("Denario execution directory must be inside the workspace")
    directory.mkdir(parents=True, exist_ok=True)
    # The SDK saves blocks to their filename comments. Create any parents
    # first so that a nested filename works with the native executor.
    for block in blocks:
        try:
            name = _get_file_name_from_content(block["code"], directory)
        except ValueError:
            continue  # The executor reports invalid filenames itself.
        if name is not None:
            (directory / name).parent.mkdir(parents=True, exist_ok=True)
    return directory


class DenarioCodeExecutor:
    """Run a batch of code blocks in Corral's restricted Docker tool worker."""

    @staticmethod
    def execute(*, blocks, work_dir, timeout, execution_policies):
        from autogen.coding import CodeBlock, LocalCommandLineCodeExecutor

        try:
            directory = _prepare_code_directory(Path.cwd(), work_dir, blocks)
            executor = LocalCommandLineCodeExecutor(
                work_dir=directory,
                timeout=timeout,
                execution_policies=execution_policies,
            )
            result = executor.execute_code_blocks(
                [CodeBlock(**block) for block in blocks]
            )
        except Exception as exc:
            return {"error": f"{type(exc).__name__}: {exc}"}
        return result.model_dump()


async def stop_worker(process: asyncio.subprocess.Process) -> None:
    if os.name == "posix":
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
    elif process.returncode is None:
        # Windows taskkill terminates the worker and any SDK-launched children.
        with contextlib.suppress(OSError):
            killer = await asyncio.create_subprocess_exec(
                str(Path(os.environ["SYSTEMROOT"]) / "System32" / "taskkill.exe"),
                "/pid",
                str(process.pid),
                "/t",
                "/f",
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await killer.wait()
        with contextlib.suppress(ProcessLookupError):
            process.kill()
    await process.wait()


async def execute_local_code(workspace: str, arguments: dict) -> dict:
    """Keep local commands cancellable and outside the SDK gateway's environment."""
    from corral.runtime.permissions import public_worker_environment

    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-P",
        str(Path(__file__).resolve()),
        cwd=workspace,
        env={**public_worker_environment(), "PYTHONUTF8": "1"},
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        start_new_session=os.name == "posix",
    )
    try:
        stdout, _ = await process.communicate(json.dumps(arguments).encode())
        if process.returncode:
            raise RuntimeError(
                f"Denario code worker exited with status {process.returncode}"
            )
        return json.loads(stdout)
    finally:
        await stop_worker(process)


if __name__ == "__main__":
    # Reserve the original stdout for the result, including during SDK import.
    with os.fdopen(os.dup(1), "w", encoding="utf-8") as writer:
        os.dup2(2, 1)
        json.dump(DenarioCodeExecutor.execute(**json.load(sys.stdin)), writer)
