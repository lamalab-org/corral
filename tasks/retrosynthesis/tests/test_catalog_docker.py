import os
from unittest.mock import AsyncMock, Mock

import pytest
from retrosynthesis import bench
from retrosynthesis.catalog_profile import reader_password
from retrosynthesis.config import get_db_config


def test_managed_benchmark_connects_host_and_trial_to_same_catalog(monkeypatch):
    setup = Mock()
    run = AsyncMock(return_value=0)
    monkeypatch.setattr(bench.subprocess, "run", setup)
    monkeypatch.setattr(bench.cli, "run_benchmark", run)
    monkeypatch.setattr(bench, "load_dotenv", lambda: None)
    for key in ("RETRO_DB_HOST", "RETRO_SCORER_DB_HOST"):
        monkeypatch.setenv(key, "old-host")
    monkeypatch.setenv("RETRO_DB_PORT", "55432")
    monkeypatch.setenv("RETRO_DB_PASSWORD", "test-password")
    monkeypatch.setenv("RETRO_DB_USER", "postgres")
    monkeypatch.setenv("RETRO_DB_SERVICE", "previous-service")
    monkeypatch.setenv("RETRO_DB_NAME", "another-database")
    monkeypatch.setenv("POSTGRES_PASSWORD", "admin-password")

    assert (
        bench.main(
            [
                "--agent",
                "react",
                "--docker-executable",
                "test-docker",
                "--sandbox-env",
                "RETRO_DB_PORT",
                "--sandbox-env",
                "RETRO_SCORER_DB_HOST",
                "--sandbox-env",
                "POSTGRES_PASSWORD",
            ]
        )
        == 0
    )
    setup.assert_called_once()
    command = setup.call_args.args[0]
    assert command[0] == "bash"
    assert command[1].endswith("/docker/setup_retro_db.sh")
    assert command[2:] == ["test-docker", "corral-retro"]
    setup_env = setup.call_args.kwargs["env"]
    assert setup_env["RETRO_DB_USER"] == "retro_reader"
    assert setup_env["RETRO_DB_PASSWORD"] == "test-password"
    args = run.await_args.args[0]
    assert args.sandbox_network == "corral-retro"
    assert args.env_kwargs["level"] == 2
    assert "POSTGRES_PASSWORD" not in args.sandbox_env
    host = get_db_config()
    assert (host["host"], host["port"]) == ("127.0.0.1", 55432)

    # Recreate Docker's name-based forwarding, including the default internal port.
    for key in tuple(os.environ):
        if key.startswith("RETRO_") and key not in args.sandbox_env:
            monkeypatch.delenv(key)
    trial = get_db_config()
    assert (trial["host"], trial["port"]) == ("corral-retro-db", 5432)
    assert trial["database"] == host["database"] == "reactions_production_db"
    assert trial["user"] == host["user"] == "retro_reader"
    assert trial["password"] == host["password"] == "test-password"
    assert os.environ["RETRO_DB_SERVICE"] == "retro"
    assert reader_password() == "test-password"
    monkeypatch.setenv("RETRO_DB_USER", "postgres")
    with pytest.raises(ValueError, match="managed catalog reader"):
        reader_password()


@pytest.mark.parametrize(
    "options",
    [
        ["--list-tasks"],
        ["--sandbox", "local"],
        ["--sandbox-network", "external"],
    ],
)
def test_only_managed_docker_runs_start_the_catalog(monkeypatch, options):
    setup = Mock()
    run = AsyncMock(return_value=0)
    monkeypatch.setattr(bench.subprocess, "run", setup)
    monkeypatch.setattr(bench.cli, "run_benchmark", run)
    monkeypatch.setattr(bench, "load_dotenv", lambda: None)
    assert (
        bench.main(["--agent", "react", "--env-kwargs", '{"level": 3}', *options]) == 0
    )
    setup.assert_not_called()
    assert run.await_args.args[0].env_kwargs["level"] == 3
    assert "RETRO_DB_SERVICE" not in run.await_args.args[0].sandbox_env
