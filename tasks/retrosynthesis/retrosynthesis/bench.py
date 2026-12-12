"""Run a retrosynthesis benchmark with its Docker reaction catalog."""

import asyncio
import os
import subprocess
import sys
from pathlib import Path

from dotenv import load_dotenv

from corral import cli

CATALOG_NETWORK = "corral-retro"


def main(argv: list[str] | None = None) -> int:
    """Run Corral with the retro level, network, and database settings."""
    load_dotenv()
    parser = cli.build_parser()
    args = parser.parse_args(
        [
            "bench",
            "--sandbox-network",
            CATALOG_NETWORK,
            *(sys.argv[1:] if argv is None else argv),
            "--environment",
            "retrosynthesis",
        ]
    )
    args.env_kwargs.setdefault("level", 2)
    if (
        args.sandbox == "docker"
        and not args.list_tasks
        and args.sandbox_network == CATALOG_NETWORK
    ):
        script = Path(__file__).resolve().parents[1] / "docker" / "setup_retro_db.sh"
        subprocess.run(
            ["bash", str(script), args.docker_executable, CATALOG_NETWORK],
            env={
                **os.environ,
                "POSTGRES_PASSWORD": os.getenv("RETRO_DB_PASSWORD", "postgres"),
            },
            check=True,
        )
        # Docker forwards variables by name. Only the scorer uses the published port.
        os.environ["RETRO_SCORER_DB_HOST"] = "127.0.0.1"
        os.environ["RETRO_DB_HOST"] = "corral-retro-db"
        args.sandbox_env = [
            name
            for name in args.sandbox_env
            if name not in ("RETRO_SCORER_DB_HOST", "RETRO_DB_PORT")
        ]
        args.sandbox_env.extend(
            ("RETRO_DB_HOST", "RETRO_DB_NAME", "RETRO_DB_USER", "RETRO_DB_PASSWORD")
        )
    return asyncio.run(cli.run_benchmark(args))


if __name__ == "__main__":
    raise SystemExit(main())
