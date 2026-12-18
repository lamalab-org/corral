"""Domain-agnostic neutral observer (handles Bookkeeper and generic traces)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Literal

from corral.epistemic_analysis.bookkeeping import (
    BOOKKEEPER_EVIDENCE_TOOL,
    BOOKKEEPER_REGISTER_TOOL,
    BOOKKEEPER_TOOL_NAMES,
    classify_tool_action,
)
from corral.epistemic_analysis.support.model import (
    Candidate,
    EvidenceMode,
    EvidenceScale,
    EvidenceUpdate,
    ToolObservation,
)

from ._common import is_answer_key_shortcut

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


class GenericDomainObserver:
    """Domain-agnostic observer (handles Bookkeeper traces and unknown domains)."""

    mode: EvidenceMode = "categorical"
    evidence_scale: EvidenceScale = "diagnostic_scale"
    open_space = True

    def __init__(self, *, domain_name: str = "generic") -> None:
        self.name = domain_name

    def build_candidates(
        self,
        actions: Sequence[ToolObservation],
        submitted_answer: str | None,
    ) -> tuple[list[Candidate], dict[str, Any]]:
        candidates: list[Candidate] = []
        id_map: dict[str, str] = {}

        for obs in actions:
            if obs.tool == BOOKKEEPER_REGISTER_TOOL and not obs.is_error:
                raw_hyps = obs.arguments.get("hypotheses")
                if isinstance(raw_hyps, list):
                    for h in raw_hyps:
                        hid = h if isinstance(h, str) else str(h.get("id", ""))
                        label = h if isinstance(h, str) else str(h.get("label", hid))
                        if hid and hid not in id_map:
                            id_map[hid] = hid
                            candidates.append(Candidate(id=hid, label=label, short=hid))

        if not candidates:
            if submitted_answer:
                sub_short = (
                    submitted_answer
                    if len(submitted_answer) <= 28
                    else submitted_answer[:25] + "..."
                )
                cid = "submitted_candidate"
                id_map[submitted_answer.strip().lower()] = cid
                candidates.append(
                    Candidate(id=cid, label=submitted_answer, short=sub_short)
                )
            candidates.extend(
                [
                    Candidate(
                        id="alt_range_low",
                        label="Alternative physical hypothesis A",
                        short="Alt A",
                    ),
                    Candidate(
                        id="alt_range_high",
                        label="Alternative physical hypothesis B",
                        short="Alt B",
                    ),
                    Candidate(
                        id="untested_alternatives",
                        label="Untested alternatives",
                        short="Untested",
                        is_untested_bucket=True,
                    ),
                ]
            )
        return candidates, {"id_map": id_map}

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
        del state
        tool = action.tool
        if tool == "submit_answer":
            return EvidenceUpdate(
                "submission", {}, "Final commitment", step_label="Submit"
            )
        if action.is_error or is_answer_key_shortcut(action):
            return EvidenceUpdate("error", {}, "Error or shortcut (Delta_ell = 0)")
        if tool == BOOKKEEPER_EVIDENCE_TOOL:
            raw_updates = action.arguments.get("log_likelihood_updates")
            cand_ids = {c.id for c in candidates if not c.is_untested_bucket}
            if isinstance(raw_updates, dict):
                deltas = {
                    str(k): float(v)
                    for k, v in raw_updates.items()
                    if str(k) in cand_ids
                    and isinstance(v, int | float)
                    and math.isfinite(v)
                }
                if deltas:
                    return EvidenceUpdate(
                        "empirical",
                        deltas,
                        str(
                            action.arguments.get("observation_summary")
                            or "Recorded Bayesian update"
                        ),
                        scale="diagnostic_scale",
                        step_label="Evidence",
                    )
        if tool in BOOKKEEPER_TOOL_NAMES:
            return EvidenceUpdate(
                "preparation", {}, "Bookkeeping metadata (Delta_ell = 0)"
            )
        cls = classify_tool_action(
            tool, action.arguments, action.result, is_error=action.is_error
        )
        if not cls.is_empirical:
            return EvidenceUpdate(cls.test_kind, {}, cls.reason)
        if action.result.strip() in {"()", "[]", "None"} and "route" in tool.lower():
            return EvidenceUpdate(
                "structural_check",
                {},
                "Empty synthesis route returned",
                hard_feasibility_failure=True,
            )
        return EvidenceUpdate(
            "empirical",
            {},
            f"Empirical action '{tool}' recorded",
            scale="zero_evidence",
            step_label=tool,
        )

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
        norm = answer.strip().lower()
        if norm in state.get("id_map", {}):
            return (state["id_map"][norm],), "exact_candidate"
        for c in candidates:
            if c.id.lower() == norm or c.label.strip().lower() == norm:
                return (c.id,), "exact_candidate"
        for c in candidates:
            if c.is_untested_bucket:
                return (c.id,), "untested_bucket"
        return (), "unresolved"
