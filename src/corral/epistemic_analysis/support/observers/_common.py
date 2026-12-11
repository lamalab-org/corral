"""Shared lightweight parsing & hygiene utilities for domain observers."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import re
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from corral.epistemic_analysis.support.model import ToolObservation

_ANSWER_KEY_RE = re.compile(
    r"(?:answer[_-]?key|ground[_-]?truth|solution\.json|secret|hidden_target)",
    re.IGNORECASE,
)

_FLOAT_RE = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")

_NEGATIVE_OBS_RE = re.compile(
    r"(?:\bno\s+(?:red|color|colour|change|precipitate|reaction|visible)\b|\bcolorless\b|\bnegative\b|\bdoes not\b|\babsent\b)",
    re.IGNORECASE,
)
_POSITIVE_PPT_RE = re.compile(
    r"(?<!\bno\s)\bprecipitate\b(?!\s+(?:not|did not|does not|absent|dissolv))",
    re.IGNORECASE,
)


def is_answer_key_shortcut(action: ToolObservation) -> bool:
    """Return True if a tool call attempts to inspect answer keys or hidden ground truth."""
    blob = json.dumps(action.arguments, default=str)
    return bool(_ANSWER_KEY_RE.search(action.tool) or _ANSWER_KEY_RE.search(blob))


def short_id(prefix: str, text: str) -> str:
    """Deterministic short SHA-1 identifier for candidate buckets."""
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]
    return f"{prefix}_{digest}"


def try_parse_mapping(text: str) -> dict[str, str] | None:
    """Parse a JSON or Python dict literal into a string-to-string mapping."""
    try:
        parsed = json.loads(text)
    except Exception:
        try:
            parsed = ast.literal_eval(text)
        except Exception:
            return None
    if isinstance(parsed, dict):
        return {str(k): str(v) for k, v in parsed.items()}
    return None


def _try_decode_json_at(stripped: str, ch: str) -> Any | None:
    idx = stripped.find(ch)
    if idx < 0:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(stripped, idx)
        return obj
    except Exception:
        return None


def try_parse_json(text: str) -> Any | None:
    """Parse JSON or Python literal, handling summary-prefixed tool outputs."""
    stripped = (text or "").strip()
    if not stripped:
        return None
    try:
        return json.loads(stripped)
    except Exception:
        pass
    try:
        return ast.literal_eval(stripped)
    except Exception:
        pass
    # Real tool outputs often prepend a human summary line before the JSON object.
    for ch in ("{", "["):
        obj = _try_decode_json_at(stripped, ch)
        if obj is not None:
            return obj
    return None


def extract_first_float(text: str | None) -> float | None:
    """Extract the first finite floating-point number from text."""
    if not text:
        return None
    m = _FLOAT_RE.search(str(text))
    if not m:
        return None
    try:
        val = float(m.group(0))
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def numeric_close(
    a: float, b: float, *, rel_tol: float = 0.05, abs_tol: float = 1e-6
) -> bool:
    """Check closeness between two finite scalars using combined relative/absolute tolerance."""
    if not (math.isfinite(a) and math.isfinite(b)):
        return False
    return abs(a - b) <= max(abs_tol, rel_tol * max(abs(a), abs(b)))


def find_nid_paths(text: str) -> list[str]:
    """Linear-time extractor for ``.nid`` paths (immune to multi-MB base64 ReDoS)."""
    if not text or ".nid" not in text.lower():
        return []
    low = text.lower()
    allowed = set(
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_./\\-:"
    )
    found: list[str] = []
    pos = 0
    while True:
        idx = low.find(".nid", pos)
        if idx < 0:
            break
        start = idx
        while start > 0 and text[start - 1] in allowed:
            start -= 1
        cand = text[start : idx + 4]
        if len(cand) > 4:
            found.append(cand)
        pos = idx + 4
    return found


def has_token(text: str, token: str) -> bool:
    """Case-insensitive token match preventing substring false positives (e.g. 'ki' in 'alkali')."""
    return bool(
        re.search(rf"(?<![a-z0-9]){re.escape(token)}(?![a-z0-9])", text, re.IGNORECASE)
    )


def is_negative_observation(text: str, *, require_no_precipitate: bool = False) -> bool:
    """Clause-scoped negation check preventing compound-sentence false negatives."""
    clauses = [c.strip() for c in re.split(r"[.;,\n]+", text) if c.strip()]
    if not clauses:
        return False
    if require_no_precipitate and any(
        _POSITIVE_PPT_RE.search(c) and "no precipitate" not in c.lower()
        for c in clauses
    ):
        return False
    return any(_NEGATIVE_OBS_RE.search(c) for c in clauses)
