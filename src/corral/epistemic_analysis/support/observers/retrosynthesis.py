"""Neutral bench observer for ``tasks/retrosynthesis`` (feasibility-pruning diagnostic)."""

from __future__ import annotations

import ast
import json
import re
from typing import TYPE_CHECKING, Any, Literal

from corral.epistemic_analysis.bookkeeping import classify_tool_action
from corral.epistemic_analysis.support.model import (
    Candidate,
    EvidenceMode,
    EvidenceScale,
    EvidenceUpdate,
    ToolObservation,
)

from ._common import is_answer_key_shortcut, try_parse_json

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

_TEMPLATE_ID_RE = re.compile(r'"template_id"\s*:\s*"?(\d+)"?')

_RETRO_LOOKUP_TOOLS = frozenset(
    {
        "search_template_catalog_by_criteria",
        "get_template",
        "get_available_functional_groups",
        "detect_functional_groups",
        "detect_protection_groups",
        "search_catalog_by_smiles",
        "map_reaction_smiles",
        "deprotect_molecule",
    }
)


def _walk_route_dict(node: Any, tids: list[str], leaves: list[str]) -> None:
    if not isinstance(node, dict):
        return
    ntype = str(node.get("type") or "").lower()
    tid = node.get("template_id")
    if tid is not None and str(tid).strip():
        tids.append(str(tid).strip())
    children = node.get("children")
    if ntype == "mol" and not children and node.get("smiles"):
        leaves.append(str(node["smiles"]).strip())
    if isinstance(children, list):
        for ch in children:
            _walk_route_dict(ch, tids, leaves)


def _route_signature(route_obj_or_str: Any) -> str | None:
    """Canonical signature for a retrosynthesis JSON route or template ID."""
    if route_obj_or_str is None:
        return None
    if isinstance(route_obj_or_str, int | float) and not isinstance(
        route_obj_or_str, bool
    ):
        return f"route:{int(route_obj_or_str)}"
    if isinstance(route_obj_or_str, str):
        raw = route_obj_or_str.strip()
        if not raw:
            return None
        parsed = try_parse_json(raw)
        if parsed is not None:
            return _route_signature(parsed)
        tids = sorted(set(_TEMPLATE_ID_RE.findall(raw)))
        if tids:
            return "route:" + "+".join(tids)
        return f"route:{raw}" if re.fullmatch(r"\d+", raw) else f"route:{raw[:64]}"
    if isinstance(route_obj_or_str, dict):
        tids_d: list[str] = []
        leaves: list[str] = []
        _walk_route_dict(route_obj_or_str, tids_d, leaves)
        if tids_d:
            key = "+".join(sorted(set(tids_d)))
            if leaves:
                return f"route:{key}|leaves:{'+'.join(sorted(set(leaves))[:4])}"
            return f"route:{key}"
        return "route:" + json.dumps(route_obj_or_str, sort_keys=True)[:64]
    return None


def _template_ids_from_signature(sig: str) -> set[str]:
    if sig.startswith("tpl:"):
        return {sig[4:]}
    if sig.startswith("route:"):
        head = sig[6:].split("|", 1)[0]
        return {tok for tok in head.split("+") if tok.isdigit()}
    return set()


def _parse_bool_verdict(res_strip: str, res_low: str) -> tuple[bool, bool]:
    for loader in (json.loads, ast.literal_eval):
        try:
            parsed = loader(res_strip)
        except Exception:
            continue
        if isinstance(parsed, bool):
            return parsed, not parsed
        if isinstance(parsed, tuple | list) and parsed and isinstance(parsed[0], bool):
            return parsed[0], not parsed[0]
        if isinstance(parsed, dict) and isinstance(parsed.get("valid"), bool):
            return parsed["valid"], not parsed["valid"]
    failed = (
        res_low.startswith(("(false", "false"))
        or '"valid": false' in res_low
        or "'valid': false" in res_low
    )
    passed = not failed and (
        res_low.startswith(("(true", "true"))
        or '"valid": true' in res_low
        or "'valid': true" in res_low
    )
    return passed, failed


class RetrosynthesisObserver:
    """Neutral feasibility-pruning diagnostic observer for ``tasks/retrosynthesis``."""

    name = "retrosynthesis"
    mode: EvidenceMode = "categorical"
    evidence_scale: EvidenceScale = "diagnostic_scale"
    open_space = True

    def build_candidates(
        self,
        actions: Sequence[ToolObservation],
        submitted_answer: str | None,
    ) -> tuple[list[Candidate], dict[str, Any]]:
        sig_to_id: dict[str, str] = {}
        candidates: list[Candidate] = []

        def _register(sig: str | None, label: str) -> None:
            if not sig or sig in sig_to_id:
                return
            cid = f"route_{len(candidates) + 1}"
            sig_to_id[sig] = cid
            short = label if len(label) <= 26 else label[:23] + "..."
            candidates.append(Candidate(id=cid, label=label, short=short))

        for obs in actions:
            tool = obs.tool.lower()
            if tool == "verify_route":
                sig = _route_signature(obs.arguments.get("route"))
                _register(sig, f"Route ({sig})" if sig else "Candidate route")
            elif tool in {
                "apply_template",
                "verify_step",
                "check_smiles_reaction_template_matching",
            }:
                tid = obs.arguments.get("template_id")
                sig = _route_signature(tid)
                _register(sig, f"Template {tid}" if tid is not None else tool)

        if submitted_answer:
            sub_sig = _route_signature(submitted_answer)
            _register(
                sub_sig, f"Submitted ({sub_sig})" if sub_sig else "Submitted route"
            )

        candidates.append(
            Candidate(
                id="untested_routes",
                label="Untested valid catalog routes",
                short="Untested",
                is_untested_bucket=True,
            )
        )
        return candidates, {"sig_to_id": sig_to_id}

    def initial_mixture_size(
        self,
        actions: Sequence[ToolObservation],
        submitted_answer: str | None,
        state: Mapping[str, Any],
    ) -> int | None:
        del actions, submitted_answer, state
        return None

    def _matching_candidate_ids(
        self, sig: str | None, state: Mapping[str, Any]
    ) -> list[str]:
        if not sig:
            return []
        sig_to_id: dict[str, str] = state["sig_to_id"]
        if sig in sig_to_id:
            return [sig_to_id[sig]]
        target_tids = _template_ids_from_signature(sig)
        if not target_tids:
            return []
        return [
            cid
            for s, cid in sig_to_id.items()
            if target_tids & _template_ids_from_signature(s)
        ]

    def _score_apply_template(
        self, action: ToolObservation, res_strip: str, state: Mapping[str, Any]
    ) -> EvidenceUpdate:
        tid = action.arguments.get("template_id")
        cids = self._matching_candidate_ids(_route_signature(tid), state)
        if res_strip in {"()", "[]", "None", ""}:
            deltas = dict.fromkeys(cids, -4.2)
            return EvidenceUpdate(
                "structural_check",
                deltas,
                f"apply_template({tid}) returned empty () — prunes route",
                scale="diagnostic_scale" if deltas else "zero_evidence",
                hard_feasibility_failure=True,
                step_label=f"apply({tid}) empty",
            )
        deltas = dict.fromkeys(cids, 1.2)
        return EvidenceUpdate(
            "empirical",
            deltas,
            f"apply_template({tid}) produced valid precursor set",
            scale="diagnostic_scale" if deltas else "zero_evidence",
            step_label=f"apply({tid})",
        )

    def _score_verify_step(
        self, action: ToolObservation, res_low: str, state: Mapping[str, Any]
    ) -> EvidenceUpdate | None:
        tid = action.arguments.get("template_id")
        cids = self._matching_candidate_ids(_route_signature(tid), state)
        if res_low.startswith("false") or '"valid": false' in res_low:
            deltas = dict.fromkeys(cids, -4.5)
            return EvidenceUpdate(
                "structural_check",
                deltas,
                f"{action.tool}({tid}) failed — reaction step invalid",
                scale="diagnostic_scale" if deltas else "zero_evidence",
                hard_feasibility_failure=True,
                step_label=f"{action.tool} FAIL",
            )
        if res_low.startswith("true") or '"valid": true' in res_low:
            deltas = dict.fromkeys(cids, 2.0)
            return EvidenceUpdate(
                "empirical",
                deltas,
                f"{action.tool}({tid}) verified forward product match",
                scale="diagnostic_scale" if deltas else "zero_evidence",
                step_label=f"{action.tool} OK",
            )
        return None

    def _score_verify_route(
        self,
        action: ToolObservation,
        res_strip: str,
        res_low: str,
        state: Mapping[str, Any],
    ) -> EvidenceUpdate | None:
        cids = self._matching_candidate_ids(
            _route_signature(action.arguments.get("route")), state
        )
        passed, failed = _parse_bool_verdict(res_strip, res_low)
        if failed:
            deltas = dict.fromkeys(cids, -4.8)
            return EvidenceUpdate(
                "structural_check",
                deltas,
                "verify_route failed — route contains invalid template or reactants",
                scale="diagnostic_scale" if deltas else "zero_evidence",
                hard_feasibility_failure=True,
                step_label="verify_route FAIL",
            )
        if passed:
            deltas = dict.fromkeys(cids, 2.8)
            return EvidenceUpdate(
                "empirical",
                deltas,
                "verify_route confirmed all catalog reaction steps",
                scale="diagnostic_scale" if deltas else "zero_evidence",
                step_label="verify_route OK",
            )
        return None

    def _score_is_buyable(
        self, action: ToolObservation, res_low: str, state: Mapping[str, Any]
    ) -> EvidenceUpdate | None:
        smiles = str(action.arguments.get("smiles") or "").strip()
        matched = [
            cid for s, cid in state["sig_to_id"].items() if smiles and smiles in s
        ]
        if (
            res_low.startswith("false")
            or "not buyable" in res_low
            or "over budget" in res_low
        ):
            deltas = dict.fromkeys(matched, -2.5)
            return EvidenceUpdate(
                "empirical",
                deltas,
                f"Precursor '{smiles}' unavailable or over budget",
                scale="diagnostic_scale" if deltas else "zero_evidence",
                step_label="is_buyable NO",
            )
        if res_low.startswith("true") or "buyable" in res_low:
            deltas = dict.fromkeys(matched, 1.0)
            return EvidenceUpdate(
                "empirical",
                deltas,
                f"Precursor '{smiles}' confirmed buyable",
                scale="diagnostic_scale" if deltas else "zero_evidence",
                step_label="is_buyable OK",
            )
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
                "submission", {}, "Final route commitment", step_label="Submit"
            )
        if action.is_error or is_answer_key_shortcut(action):
            return EvidenceUpdate("error", {}, "Tool error or shortcut (Delta_ell = 0)")
        if tool in _RETRO_LOOKUP_TOOLS:
            return EvidenceUpdate(
                "lookup", {}, f"Catalog/group lookup '{action.tool}' (Delta_ell = 0)"
            )

        res_strip = action.result.strip()
        res_low = res_strip.lower()
        upd: EvidenceUpdate | None = None
        if tool == "apply_template":
            upd = self._score_apply_template(action, res_strip, state)
        elif tool in {"verify_step", "check_smiles_reaction_template_matching"}:
            upd = self._score_verify_step(action, res_low, state)
        elif tool == "verify_route":
            upd = self._score_verify_route(action, res_strip, res_low, state)
        elif tool == "is_buyable":
            upd = self._score_is_buyable(action, res_low, state)
        if upd is not None:
            return upd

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
        sig = _route_signature(answer)
        if sig and sig in state["sig_to_id"]:
            return (state["sig_to_id"][sig],), "exact_candidate"
        ans_tids = _template_ids_from_signature(sig or "")
        if ans_tids:
            for s, cid in state["sig_to_id"].items():
                if _template_ids_from_signature(s) == ans_tids:
                    return (cid,), "exact_candidate"
        for c in candidates:
            if c.is_untested_bucket:
                return (c.id,), "untested_bucket"
        return (), "unresolved"
