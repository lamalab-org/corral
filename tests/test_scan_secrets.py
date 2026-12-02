"""The credential scan finds keys in plain and compressed reports."""

import gzip
import importlib.util
import lzma
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "scan_secrets", Path(__file__).resolve().parents[1] / "scripts/scan_secrets.py"
)
scan = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(scan)

# Built at runtime so this file itself never contains a key-shaped string.
ANTHROPIC = "sk-ant-" + "api03-" + "A1b2C3d4" * 8
OPENROUTER = "sk-or-" + "v1-" + "0a1b2c3d" * 8
HUGGINGFACE = "hf_" + "AbCdEfGhIj" * 4


def test_finds_keys_in_plain_and_compressed_files(tmp_path):
    (tmp_path / "plain.txt").write_text(f"ok\nANTHROPIC_API_KEY={ANTHROPIC}\n")
    with gzip.open(tmp_path / "report.json.gz", "wt") as out:
        out.write('{"result": "OPENROUTER_API_KEY=' + OPENROUTER + '"}')
    with lzma.open(tmp_path / "report.json.xz", "wt") as out:
        out.write(f"HF_TOKEN={HUGGINGFACE}")

    assert scan.scan_file(tmp_path / "plain.txt")[0][:2] == ("anthropic", 2)
    assert scan.scan_file(tmp_path / "report.json.gz")[0][0] == "openrouter"
    assert scan.scan_file(tmp_path / "report.json.xz")[0][0] == "huggingface"
    assert scan.main([str(tmp_path)]) == 1


def test_masks_values_and_allows_ignored_lines(tmp_path, capsys):
    path = tmp_path / "doc.md"
    path.write_text(f"example {ANTHROPIC}  # secret-scan: ignore\n")
    assert scan.main([str(path)]) == 0

    path.write_text(f"leak {ANTHROPIC}\n")
    assert scan.main([str(path)]) == 1
    output = capsys.readouterr()
    assert ANTHROPIC not in output.out + output.err
    assert "anthropic credential sk-ant-api" in output.err


def test_ignores_redactions_placeholders_and_lfs_pointers(tmp_path):
    (tmp_path / "redacted.txt").write_text(
        "ANTHROPIC_API_KEY=<redacted:ANTHROPIC_API_KEY> sk-ant-... sk-or-v1-xxx\n"
    )
    (tmp_path / "pointer.json.gz").write_bytes(
        b"version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 1\n"
    )
    assert scan.main([str(tmp_path)]) == 0
