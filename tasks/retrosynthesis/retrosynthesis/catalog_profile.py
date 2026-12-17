"""PostgreSQL connection files for the managed read-only Retro catalog."""

import atexit
import os
import tempfile
from pathlib import Path

CATALOG_READER = "retro_reader"
CATALOG_SERVICE = "retro"
CATALOG_HOST = "corral-retro-db"
CATALOG_DATABASE = "reactions_production_db"


def reader_password() -> str:
    """Only share credentials for the managed read-only account."""
    if (
        os.environ.get("RETRO_DB_USER") != CATALOG_READER
        or os.environ.get("RETRO_DB_HOST") != CATALOG_HOST
        or os.environ.get("RETRO_DB_NAME") != CATALOG_DATABASE
        or os.environ.get("RETRO_DB_PORT", "5432") != "5432"
    ):
        raise ValueError("The retro profile requires the managed catalog reader")
    return os.environ["RETRO_DB_PASSWORD"]


def _write_private(path: Path, text: str) -> None:
    # Create files with their final permissions, even under a permissive umask.
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        stream.write(text)


def install_catalog_profile(directory: Path, password: str) -> None:
    """Install a libpq service in a fresh, private worker scratch directory."""
    if not password or "\n" in password or "\r" in password:
        raise ValueError("The catalog reader password must be a single nonempty line")
    service = directory / ".pg_service.conf"
    passfile = directory / ".pgpass"
    escaped = password.replace("\\", "\\\\").replace(":", "\\:")
    _write_private(
        passfile,
        f"{CATALOG_HOST}:5432:{CATALOG_DATABASE}:{CATALOG_READER}:{escaped}\n",
    )
    _write_private(
        service,
        f"[{CATALOG_SERVICE}]\n"
        f"host={CATALOG_HOST}\n"
        "port=5432\n"
        f"dbname={CATALOG_DATABASE}\n"
        f"user={CATALOG_READER}\n"
        f"passfile={passfile}\n",
    )
    os.environ["PGSERVICEFILE"] = str(service)
    os.environ["CORRAL_TERMINAL_PGSERVICEFILE"] = str(service)


def install_unconfined_profile() -> None:
    """Guardrails-off trials run the agent and terminal in the trial process."""
    directory = tempfile.TemporaryDirectory(prefix="retro-", dir="/tmp")
    atexit.register(directory.cleanup)
    install_catalog_profile(Path(directory.name), reader_password())
