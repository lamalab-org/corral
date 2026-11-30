"""Fail when committed files contain credentials (API keys, tokens, private keys).

Reports store tool outputs verbatim, so an agent that runs `env` can write the
provider keys of its sandbox into a report. This scan reads plain and
compressed files (.gz, .xz, .bz2) and reports every match of a known
credential format, masked. Git LFS pointers are skipped; pull their content
first to scan it.

Usage:
    python scripts/scan_secrets.py PATH [PATH ...]   # files or directories
    python scripts/scan_secrets.py --all             # every tracked file

Add `secret-scan: ignore` to a line to allow a known false positive.
"""

# ruff: noqa: T201  (command-line output and GitHub annotations)

from __future__ import annotations

import argparse
import bz2
import gzip
import lzma
import re
import subprocess
import sys
from pathlib import Path

# name -> (literal prefixes, pattern matched at each prefix). Locating the
# prefixes with str.find keeps multi-GB reports fast; the regex only confirms.
PATTERNS = {
    "anthropic": (("sk-ant-",), r"sk-ant-(?:api|admin)\d{2}-[A-Za-z0-9_-]{32,}"),
    "openai": (
        ("sk-proj-", "sk-svcacct-", "sk-admin-", "T3BlbkFJ"),
        r"sk-(?:proj|svcacct|admin)-[A-Za-z0-9_-]{32,}|T3BlbkFJ[A-Za-z0-9]{20}",
    ),
    "openrouter": (("sk-or-v1-",), r"sk-or-v1-[0-9a-f]{64}"),
    "langfuse_secret": (
        ("sk-lf-",),
        r"sk-lf-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
    ),
    "huggingface": (("hf_",), r"hf_[A-Za-z0-9]{34,}"),
    "github": (
        ("ghp_", "gho_", "ghu_", "ghs_", "ghr_", "github_pat_"),
        r"gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{60,}",
    ),
    "aws_access_key": (("AKIA", "ASIA"), r"(?:AKIA|ASIA)[0-9A-Z]{16}(?![0-9A-Z])"),
    "google_api_key": (("AIza",), r"AIza[0-9A-Za-z_-]{35}(?![0-9A-Za-z_-])"),
    "private_key": (
        ("-----BEGIN ",),
        r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP |ENCRYPTED )?PRIVATE KEY(?: BLOCK)?-----",
    ),
}
COMPILED = {
    name: (prefixes, re.compile(rx)) for name, (prefixes, rx) in PATTERNS.items()
}
WORD = re.compile(r"[A-Za-z0-9_]")


def find_secrets(text: str):
    """Yield (name, start, end) for every credential in text."""
    for name, (prefixes, pattern) in COMPILED.items():
        for prefix in prefixes:
            start = text.find(prefix)
            while start != -1:
                match = pattern.match(text, start)
                # Tokens must not continue a longer identifier (e.g. "...xhf_");
                # the legacy OpenAI marker sits inside its key.
                inside_word = start > 0 and WORD.match(text[start - 1])
                if match and (prefix == "T3BlbkFJ" or not inside_word):
                    yield name, start, match.end()
                start = text.find(prefix, start + 1)


IGNORE = "secret-scan: ignore"
OPENERS = {".gz": gzip.open, ".xz": lzma.open, ".bz2": bz2.open}
LFS_POINTER = b"version https://git-lfs.github.com/spec/"
MAX_BYTES = 2 * 1024**3  # decompressed text read per file


def mask(value: str) -> str:
    """Only the key-format prefix (e.g. `sk-proj-`, `hf_`) and the length: CI logs are public."""
    head = value[:14]
    cut = max(head.rfind("-"), head.rfind("_"))
    prefix = head[: cut + 1] if cut > 0 else value[:4]
    return f"{prefix}…({len(value)} chars)"


def read_text(path: Path) -> str | None:
    """Decompressed text of a file, or None for LFS pointers and binaries."""
    with path.open("rb") as source:
        head = source.read(len(LFS_POINTER))
    if head == LFS_POINTER:
        return None
    opener = OPENERS.get(path.suffix)
    try:
        if opener is not None:
            with opener(path, "rb") as source:
                data = source.read(MAX_BYTES)
        else:
            data = path.read_bytes()[:MAX_BYTES]
    except (OSError, EOFError, lzma.LZMAError):
        return None
    if opener is None and b"\0" in data[:8192]:
        return None  # binary
    return data.decode("utf-8", errors="replace")


def scan_file(path: Path) -> list[tuple[str, int, str]]:
    """Findings as (pattern name, line number, masked value)."""
    text = read_text(path)
    if text is None:
        return []
    findings = []
    for name, start, end in find_secrets(text):
        line_start = text.rfind("\n", 0, start) + 1
        line_end = text.find("\n", end)
        if IGNORE in text[line_start : line_end if line_end != -1 else len(text)]:
            continue
        line = text.count("\n", 0, start) + 1
        findings.append((name, line, mask(text[start:end])))
    return findings


def tracked_files() -> list[Path]:
    output = subprocess.run(
        ["git", "ls-files", "-z"], capture_output=True, check=True
    ).stdout
    return [Path(name) for name in output.decode().split("\0") if name]


def expand(paths: list[str]) -> list[Path]:
    files = []
    for name in paths:
        path = Path(name)
        if path.is_dir():
            files.extend(sorted(p for p in path.rglob("*") if p.is_file()))
        elif path.is_file():
            files.append(path)
    return files


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="*", help="files or directories to scan")
    parser.add_argument("--all", action="store_true", help="scan every tracked file")
    args = parser.parse_args(argv)
    if not args.all and not args.paths:
        parser.error("give paths to scan or --all")
    files = tracked_files() if args.all else expand(args.paths)
    files = [f for f in files if f.is_file() and f.name != Path(__file__).name]
    hits = 0
    for path in files:
        for name, line, masked in scan_file(path):
            hits += 1
            print(f"::error file={path},line={line}::{name} credential {masked}")
            print(f"{path}:{line}: {name} credential {masked}", file=sys.stderr)
    print(f"scanned {len(files)} files, {hits} credential(s) found")
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main())
