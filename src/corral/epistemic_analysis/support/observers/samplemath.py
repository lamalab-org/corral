"""Deterministic arithmetic/conversion observer for ``tasks/samplemath``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from corral.epistemic_analysis.bookkeeping import classify_tool_action
from corral.epistemic_analysis.support.model import (
    Candidate,
    EvidenceMode,
    EvidenceScale,
    EvidenceUpdate,
    ToolObservation,
)

from ._common import extract_first_float, is_answer_key_shortcut, numeric_close

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

_MATH_TOOLS = frozenset({"calculator", "percentage_calculator", "unit_converter"})


class SampleMathObserver:
    """Deterministic arithmetic/conversion observer for ``tasks/samplemath``."""

    name = "samplemath"
    mode: EvidenceMode = "categorical"
    evidence_scale: EvidenceScale = "exact_formula"
    open_space = True

    def build_candidates(
        self,
        actions: Sequence[ToolObservation],
        submitted_answer: str | None,
    ) -> tuple[list[Candidate], dict[str, Any]]:
        candidates: list[Candidate] = []
        val_to_id: list[tuple[float, str]] = []

        def _add(val: float, prefix: str) -> str:
            for existing, cid in val_to_id:
                if numeric_close(existing, val, rel_tol=1e-6, abs_tol=1e-9):
                    return cid
            cid = f"math_{len(val_to_id) + 1}"
            val_to_id.append((val, cid))
            candidates.append(
                Candidate(id=cid, label=f"{prefix} ({val:g})", short=f"{val:g}")
            )
            return cid

        for obs in actions:
            if obs.tool.lower() in _MATH_TOOLS and not obs.is_error:
                v = extract_first_float(obs.result)
                if v is not None:
                    _add(v, "Computed value")

        if submitted_answer:
            sv = extract_first_float(submitted_answer)
            if sv is not None:
                _add(sv, "Submitted answer")

        candidates.append(
            Candidate(
                id="untested_value",
                label="Untested numeric value",
                short="Untested",
                is_untested_bucket=True,
            )
        )
        return candidates, {"val_to_id": val_to_id}

    def initial_mixture_size(
        self,
        actions: Sequence[ToolObservation],
        submitted_answer: str | None,
        state: Mapping[str, Any],
    ) -> int | None:
        del actions, submitted_answer, state
        return None

    def score_action(
        self,
        action: ToolObservation,
        candidates: Sequence[Candidate],
        state: dict[str, Any],
    ) -> EvidenceUpdate:
        del candidates
        tool = action.tool.lower()
        if tool == "submit_answer":
            return EvidenceUpdate(
                "submission", {}, "Final numeric commitment", step_label="Submit"
            )
        if action.is_error or is_answer_key_shortcut(action):
            return EvidenceUpdate("error", {}, "Tool error (Delta_ell = 0)")
        if tool in _MATH_TOOLS:
            val = extract_first_float(action.result)
            if val is None:
                return EvidenceUpdate(
                    "error", {}, "Unparseable numeric return (Delta_ell = 0)"
                )
            deltas = {
                cid: (
                    3.5
                    if numeric_close(cand_val, val, rel_tol=1e-6, abs_tol=1e-9)
                    else -1.5
                )
                for cand_val, cid in state["val_to_id"]
            }
            return EvidenceUpdate(
                "empirical",
                deltas,
                f"{action.tool} returned {val:g}",
                scale="exact_formula" if deltas else "zero_evidence",
                step_label=f"{val:g}",
            )
        cls = classify_tool_action(
            action.tool, action.arguments, action.result, is_error=action.is_error
        )
        return EvidenceUpdate(cls.test_kind, {}, cls.reason)

    def resolve_answer(
        self,
        answer: str | None,
        candidates: Sequence[Candidate],
        state: Mapping[str, Any],
    ) -> tuple[
        tuple[str, ...], Literal["exact_candidate", "untested_bucket", "unresolved"]
    ]:
        if not answer or not answer.strip():
            return (), "unresolved"
        val = extract_first_float(answer)
        if val is not None:
            for cand_val, cid in state["val_to_id"]:
                if numeric_close(cand_val, val, rel_tol=1e-5, abs_tol=1e-6):
                    return (cid,), "exact_candidate"
        for c in candidates:
            if c.is_untested_bucket:
                return (c.id,), "untested_bucket"
        return (), "unresolved"
