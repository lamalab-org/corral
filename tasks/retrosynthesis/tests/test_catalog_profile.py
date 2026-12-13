"""The agent and the terminal share a service name, never a workspace secret."""

import configparser
import json
import os
import stat

import pytest
from retrosynthesis.catalog_profile import install_catalog_profile

from corral.workspace import AbsoluteWorkspaceFilesystem, build_terminal_tool


def test_catalog_profile_and_terminal_environment(tmp_path, monkeypatch):
    scratch = tmp_path / "scratch"
    scratch.mkdir(mode=0o700)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setenv("PGSERVICEFILE", "/private/host/service.conf")
    monkeypatch.setenv("PGPASSFILE", "/private/host/passwords")
    monkeypatch.setenv("PGPASSWORD", "private-test-value")
    monkeypatch.setenv("RETRO_DB_PASSWORD", "private-test-value")
    monkeypatch.setenv("CORRAL_TERMINAL_PGSERVICEFILE", "")
    terminal = build_terminal_tool(AbsoluteWorkspaceFilesystem(workspace))
    command = 'printf "%s" "$PGSERVICEFILE$PGPASSFILE$PGPASSWORD$RETRO_DB_PASSWORD"'
    assert json.loads(terminal.execute(command=command))["output"] == ""

    install_catalog_profile(scratch, r"trial:pass\word%")
    profile = scratch / ".pg_service.conf"
    passfile = scratch / ".pgpass"
    assert os.environ["PGSERVICEFILE"] == str(profile)
    for path in (profile, passfile):
        assert stat.S_IMODE(path.stat().st_mode) == 0o600

    config = configparser.ConfigParser(interpolation=None)
    config.read(profile)
    assert dict(config["retro"]) == {
        "host": "corral-retro-db",
        "port": "5432",
        "dbname": "reactions_production_db",
        "user": "retro_reader",
        "passfile": str(passfile),
    }
    assert passfile.read_text().splitlines() == [
        r"corral-retro-db:5432:reactions_production_db:retro_reader:trial\:pass\\word%"
    ]
    result = json.loads(terminal.execute(command=command))
    assert result["exit_code"] == 0
    assert result["output"] == str(profile)
    assert not list(workspace.iterdir())


@pytest.mark.parametrize("invalid", ["", "one\ntwo", "one\rtwo"])
def test_rejects_malformed_password_before_creating_files(tmp_path, invalid):
    with pytest.raises(ValueError, match="single nonempty line"):
        install_catalog_profile(tmp_path, invalid)
    assert not list(tmp_path.iterdir())


def test_never_overwrites_an_existing_password_file(tmp_path):
    existing = tmp_path / ".pgpass"
    existing.write_text("unrelated")
    with pytest.raises(FileExistsError):
        install_catalog_profile(tmp_path, "test-password")
    assert existing.read_text() == "unrelated"
