"""Run a retrosynthesis benchmark with its Docker reaction catalog."""

import asyncio
import os
import subprocess
import sys
from pathlib import Path

from dotenv import load_dotenv
from retrosynthesis.catalog_profile import (
    CATALOG_DATABASE,
    CATALOG_HOST,
    CATALOG_READER,
    CATALOG_SERVICE,
)

from corral import cli

CATALOG_NETWORK = "corral-retro"
DEFAULT_READER_PASSWORD = "corral-retro-reader"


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
        catalog_env = {
            "RETRO_SCORER_DB_HOST": "127.0.0.1",
            "RETRO_DB_HOST": CATALOG_HOST,
            "RETRO_DB_NAME": CATALOG_DATABASE,
            "RETRO_DB_USER": CATALOG_READER,
            "RETRO_DB_SERVICE": CATALOG_SERVICE,
            "RETRO_DB_PASSWORD": os.getenv("RETRO_DB_PASSWORD") or DEFAULT_READER_PASSWORD,
        }
        subprocess.run(
            ["bash", str(script), args.docker_executable, CATALOG_NETWORK],
            env={**os.environ, **catalog_env},
            check=True,
        )
        # Docker forwards variables by name. Only the scorer uses the published port.
        os.environ.update(catalog_env)
        args.sandbox_env = [
            name
            for name in args.sandbox_env
            if name not in ("RETRO_SCORER_DB_HOST", "RETRO_DB_PORT", "POSTGRES_PASSWORD")
        ]
        args.sandbox_env.extend(
            (
                "RETRO_DB_HOST",
                "RETRO_DB_NAME",
                "RETRO_DB_USER",
                "RETRO_DB_PASSWORD",
                "RETRO_DB_SERVICE",
            )
        )
    return asyncio.run(cli.run_benchmark(args))


if __name__ == "__main__":
    raise SystemExit(main())
