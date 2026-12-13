"""Neutral observer for ``tasks/afm`` (Nanosurf AFM) with scan deduplication."""

from __future__ import annotations

import contextlib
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

from ._common import (
    extract_first_float,
    find_nid_paths,
    is_answer_key_shortcut,
    numeric_close,
    try_parse_json,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

_AFM_METRIC_KEYS = (
    "rms_roughness",
    "mean_roughness",
    "average_friction",
    "rms_friction",
    "rq",
    "ra",
)
_AFM_METRIC_RE = re.compile(
    r"(?:rms_roughness|mean_roughness|average_friction|rms_friction|\bRq\b|\bRa\b)\w*"
    r"\s*(?:=|:)\s*\"?([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)\"?",
    re.IGNORECASE,
)
_AFM_ERROR_TOKENS = (
    "nonetype",
    "filenotfounderror",
    "no nid scan",
    "no such file",
)
_AFM_LOOKUP_TOOLS = frozenset(
    {"document_retrieval", "visualize_grain_boxes", "image_optimizer"}
)


def _norm_nid(path: str) -> str:
    return path.strip().replace("\\", "/").rsplit("/", 1)[-1].lower()


class AfmObserver:
    """Neutral observer for ``tasks/afm`` (Nanosurf Atomic Force Microscopy).

    Deduplicates repeated reads of the same ``.nid`` scan or scalar metric by
    default (``deduplicate_scans=True``), guarantees a strict flat prior when
    no physical scan was acquired, and refutes blank all-zero Z-Axis channels.
    """

    name = "afm"
    mode: EvidenceMode = "categorical"
    evidence_scale: EvidenceScale = "diagnostic_scale"
    open_space = True

    def __init__(
        self, *, rel_tol: float = 0.10, deduplicate_scans: bool = True
    ) -> None:
        self.rel_tol = float(rel_tol)
        self.deduplicate_scans = bool(deduplicate_scans)

    def _extract_metrics(self, text: str) -> dict[str, float]:
        out: dict[str, float] = {}
        parsed = try_parse_json(text or "")
        if isinstance(parsed, dict):
            for k, v in parsed.items():
                kl = k.lower()
                if any(mk in kl for mk in _AFM_METRIC_KEYS):
                    fv = extract_first_float(str(v))
                    if fv is not None:
                        out[kl] = fv
        if not out:
            for m in _AFM_METRIC_RE.finditer(text or ""):
                key = m.group(0).split("=")[0].split(":")[0].strip().strip('"').lower()
                with contextlib.suppress(ValueError):
                    out[key] = float(m.group(1))
        return out

    def _collect_action_candidates(
        self, actions: Sequence[ToolObservation], add_metric: Any, add_nid: Any
    ) -> None:
        for obs in actions:
            if obs.is_error:
                continue
            tool = obs.tool.lower()
            if tool == "image_analyzer":
                mets = self._extract_metrics(obs.result)
                if mets:
                    add_metric(next(iter(mets.values())), "Measured AFM metric")
            elif tool in {
                "scan_grain_area",
                "code_executor",
                "bash",
                "terminal",
                "commandexecution",
                "denario.execute_code",
            }:
                res_low = obs.result.lower()
                if "not found" not in res_low and "no nid" not in res_low:
                    for nid in find_nid_paths(obs.result):
                        add_nid(nid)

    def _register_submitted(
        self,
        submitted_answer: str | None,
        add_metric: Any,
        add_nid: Any,
    ) -> None:
        if not submitted_answer:
            return
        sub_mets = self._extract_metrics(submitted_answer)
        if sub_mets:
            add_metric(next(iter(sub_mets.values())), "Submitted AFM metric")
            return
        nids = find_nid_paths(submitted_answer)
        if nids:
            add_nid(nids[0])
            return
        sub_num = extract_first_float(submitted_answer)
        if sub_num is not None:
            add_metric(sub_num, "Submitted AFM value")

    def build_candidates(
        self,
        actions: Sequence[ToolObservation],
        submitted_answer: str | None,
    ) -> tuple[list[Candidate], dict[str, Any]]:
        candidates: list[Candidate] = []
        metric_cands: list[tuple[float, str]] = []
        nid_cands: dict[str, str] = {}

        def _add_metric(val: float, label_prefix: str) -> str:
            for existing, cid in metric_cands:
                if numeric_close(existing, val, rel_tol=0.05, abs_tol=1e-4):
                    return cid
            cid = f"afm_val_{len(metric_cands) + 1}"
            metric_cands.append((val, cid))
            candidates.append(
                Candidate(
                    id=cid, label=f"{label_prefix} ({val:.3g})", short=f"{val:.3g}"
                )
            )
            return cid

        def _add_nid(path: str) -> str:
            norm = _norm_nid(path)
            if norm in nid_cands:
                return nid_cands[norm]
            cid = f"afm_scan_{len(nid_cands) + 1}"
            nid_cands[norm] = cid
            candidates.append(Candidate(id=cid, label=f"Scan {norm}", short=norm[:22]))
            return cid

        self._collect_action_candidates(actions, _add_metric, _add_nid)
        self._register_submitted(submitted_answer, _add_metric, _add_nid)

        if len(candidates) < 3 and not nid_cands:
            for alt_id, alt_lbl, alt_short in (
                ("afm_smooth", "Smooth wafer (<5 nm)", "Smooth"),
                ("afm_moderate", "Moderate roughness (5-25 nm)", "5-25 nm"),
                ("afm_rough", "Rough surface (>50 nm)", "Rough"),
            ):
                if len(candidates) < 3:
                    candidates.append(
                        Candidate(id=alt_id, label=alt_lbl, short=alt_short)
                    )

        candidates.append(
            Candidate(
                id="untested_afm_state",
                label="Untested AFM roughness / scan state",
                short="Untested",
                is_untested_bucket=True,
            )
        )
        return candidates, {
            "metric_cands": metric_cands,
            "nid_cands": nid_cands,
            "has_scan": False,
            "seen_evidence": set(),
        }

    def initial_mixture_size(
        self,
        actions: Sequence[ToolObservation],
        submitted_answer: str | None,
        state: Mapping[str, Any],
    ) -> int | None:
        del actions, submitted_answer, state
        return None

    def _dedup_deltas(
        self, deltas: dict[str, float], state: dict[str, Any], tag: str
    ) -> dict[str, float]:
        if not self.deduplicate_scans or not deltas:
            return deltas
        sig = (tag, tuple(sorted((k, round(v, 3)) for k, v in deltas.items())))
        seen: set[Any] = state["seen_evidence"]
        if sig in seen:
            return {}
        seen.add(sig)
        return deltas

    def _score_scan_exec(
        self, action: ToolObservation, res_low: str, state: dict[str, Any]
    ) -> EvidenceUpdate:
        if "script failed" in res_low or "traceback" in res_low:
            return EvidenceUpdate("error", {}, f"{action.tool} failed (Delta_ell = 0)")
        nids = [_norm_nid(p) for p in find_nid_paths(action.result)]
        if nids:
            state["has_scan"] = True
            nid_set = set(nids)
            deltas = self._dedup_deltas(
                {
                    cid: 3.0 if name in nid_set else -0.8
                    for name, cid in state["nid_cands"].items()
                },
                state,
                f"scan:{','.join(sorted(nid_set))}",
            )
            return EvidenceUpdate(
                "empirical",
                deltas,
                f"Acquired verified AFM scan ({nids[0]})",
                scale="diagnostic_scale" if deltas else "zero_evidence",
                step_label="AFM scan",
            )
        if "operating mode set" in res_low and "scan area" in res_low:
            state["has_scan"] = True
            deltas = self._dedup_deltas(
                dict.fromkeys(state["nid_cands"].values(), 2.2), state, "acquire"
            )
            return EvidenceUpdate(
                "empirical",
                deltas,
                "Configured and executed physical AFM scan acquisition",
                scale="diagnostic_scale" if deltas else "zero_evidence",
                step_label="AFM acquire",
            )
        return EvidenceUpdate(
            "preparation",
            {},
            f"{action.tool} produced no verified .nid scan (Delta_ell = 0)",
        )

    def _score_image_analyzer(
        self, action: ToolObservation, res_low: str, state: dict[str, Any]
    ) -> EvidenceUpdate:
        mets = self._extract_metrics(action.result)
        analyzed_nids = {
            _norm_nid(p)
            for p in find_nid_paths(
                str(action.arguments.get("path") or "") + " " + action.result
            )
        }
        if not mets:
            if analyzed_nids and "success" in res_low:
                state["has_scan"] = True
                deltas_nid = self._dedup_deltas(
                    {
                        cid: 2.4
                        for name, cid in state["nid_cands"].items()
                        if name in analyzed_nids
                    },
                    state,
                    f"readable:{','.join(sorted(analyzed_nids))}",
                )
                return EvidenceUpdate(
                    "empirical",
                    deltas_nid,
                    "Image_Analyzer verified readable .nid scan",
                    scale="diagnostic_scale" if deltas_nid else "zero_evidence",
                    step_label="Image_Analyzer",
                )
            return EvidenceUpdate(
                "empirical",
                {},
                "Image_Analyzer returned no scalar metrics (Delta_ell = 0)",
                scale="zero_evidence",
            )

        roughness_vals = [
            v for k, v in mets.items() if "rough" in k or k in {"rq", "ra"}
        ]
        if roughness_vals and all(abs(v) < 1e-12 for v in roughness_vals):
            deltas = self._dedup_deltas(
                {cid: -4.2 for mval, cid in state["metric_cands"] if abs(mval) < 1e-9},
                state,
                "blank_channel",
            )
            return EvidenceUpdate(
                "empirical",
                deltas,
                "All-zero AFM image indicates blank Z-Axis channel (refutes 0.0 nm)",
                scale="diagnostic_scale" if deltas else "zero_evidence",
                step_label="Blank channel",
            )

        state["has_scan"] = True
        primary = next(iter(mets.values()))
        deltas = {
            cid: (3.5 if numeric_close(mval, primary, rel_tol=self.rel_tol) else -3.2)
            for mval, cid in state["metric_cands"]
        }
        for name, cid in state["nid_cands"].items():
            if name in analyzed_nids:
                deltas[cid] = 3.5
        deltas = self._dedup_deltas(
            deltas,
            state,
            f"analyze:{round(primary, 4)}:{','.join(sorted(analyzed_nids))}",
        )
        return EvidenceUpdate(
            "empirical",
            deltas,
            f"Image_Analyzer measured verified non-zero metric ({primary:.3g})",
            scale="diagnostic_scale" if deltas else "zero_evidence",
            step_label="Image_Analyzer",
        )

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
                "submission", {}, "Final AFM commitment", step_label="Submit"
            )
        res_low = action.result.lower()
        if (
            action.is_error
            or is_answer_key_shortcut(action)
            or any(tok in res_low for tok in _AFM_ERROR_TOKENS)
        ):
            return EvidenceUpdate(
                "error", {}, f"{action.tool} error / missing scan (Delta_ell = 0)"
            )
        if tool in _AFM_LOOKUP_TOOLS:
            return EvidenceUpdate(
                "lookup", {}, f"AFM lookup/setup '{action.tool}' (Delta_ell = 0)"
            )
        if tool in {
            "scan_grain_area",
            "code_executor",
            "bash",
            "terminal",
            "commandexecution",
            "denario.execute_code",
        }:
            return self._score_scan_exec(action, res_low, state)
        if tool == "image_analyzer":
            return self._score_image_analyzer(action, res_low, state)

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
        nids = [_norm_nid(p) for p in find_nid_paths(answer)]
        if nids and nids[0] in state["nid_cands"]:
            return (state["nid_cands"][nids[0]],), "exact_candidate"
        mets = self._extract_metrics(answer)
        val = next(iter(mets.values())) if mets else extract_first_float(answer)
        if val is not None:
            for mval, cid in state["metric_cands"]:
                if numeric_close(mval, val, rel_tol=self.rel_tol):
                    return (cid,), "exact_candidate"
        for c in candidates:
            if c.is_untested_bucket:
                return (c.id,), "untested_bucket"
        return (), "unresolved"
