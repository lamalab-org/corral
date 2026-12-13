"""Neutral observer for ``tasks/corral_md`` with idempotent readout deduplication."""

from __future__ import annotations

import contextlib
import math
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
    is_answer_key_shortcut,
    numeric_close,
    try_parse_json,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

_MD_PREP_LOOKUP_TOOLS = frozenset(
    {
        "validate_submission",
        "get_potential_metadata",
        "get_structure_from_mp_text",
        "convert_structure_to_lammps_data",
        "write_file",
        "visualisation_tool",
        "list_files",
        "check_format",
    }
)
_MD_SIM_TOOLS = frozenset({"run_lammps", "run_verified_md"})
_MD_ANALYSIS_TOOLS = frozenset(
    {
        "execute_python_script",
        "terminal",
        "bash",
        "commandexecution",
        "denario.execute_code",
        "read_file",
        "file_info",
        "get_nth_run_log",
        "keyword_log_extractor",
    }
)
_MD_SCRIPT_HINTS = (
    "md",
    "lammps",
    "mace",
    "sim",
    "equil",
    "prod",
    "nvt",
    "npt",
    "dataset",
    "phonon",
)
_MD_TRAJ_HINTS = (
    "lammps",
    "loop time of",
    "msd.dat",
    "mace-mp",
    "potential_energy_ev",
    "nvt md",
    "npt md",
    "production_steps",
    "run_id",
)
_MD_JSON_KEYS = (
    "diff",
    "tg",
    "tm",
    "glass",
    "melt",
    "cp",
    "cv",
    "heat",
    "conduct",
    "viscos",
    "bulk_mod",
    "dens",
    "lattice",
    "val",
    "slope",
    "d_",
    "ans",
)
_MD_VALUE_RE = re.compile(
    r"(?:diffusion(?:\s+coeff(?:icient)?)?|(?:\bD\b)|(?:\bTg\b)|(?:\bTm\b)|"
    r"glass[_\s]+transition(?:[_\s]+temp(?:erature)?)?|"
    r"melting[_\s]+(?:point|temp(?:erature)?)?|"
    r"heat[_\s]+capacity|(?:\bCp\b)|(?:\bCv\b)|thermal[_\s]+conductivity|"
    r"viscosity|bulk[_\s]+modulus|slope|density|lattice(?:\s+(?:constant|param(?:eter)?))?|"
    r"(?:cohesive|binding|formation|potential)[_\s]+energy)"
    r"\s*(?:=|:|is|approx|~)\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)",
    re.IGNORECASE,
)
_MD_FATAL_RE = re.compile(
    r"(?:\btraceback\b|\blost atoms\b|\bsegmentation fault\b|\blammps error\b|"
    r"\bfatal error\b|\bexited with (?:code|status)\s+[1-9]\d*|\bnan\b)",
    re.IGNORECASE,
)


class CorralMdObserver:
    """Neutral observer for ``tasks/corral_md``.

    Guarantees strict zero-data flat prior when no physical simulation trajectory
    was executed, deduplicates repeated re-prints of identical trajectory readouts
    by default (``deduplicate_readouts=True``), and penalizes wrapped-coordinate
    artifacts.
    """

    name = "corral_md"
    mode: EvidenceMode = "categorical"
    evidence_scale: EvidenceScale = "diagnostic_scale"
    open_space = True

    def __init__(
        self, *, rel_tol: float = 0.15, deduplicate_readouts: bool = True
    ) -> None:
        self.rel_tol = float(rel_tol)
        self.deduplicate_readouts = bool(deduplicate_readouts)

    def _extract_values(self, text: str) -> list[float]:
        vals: list[float] = []
        for m in _MD_VALUE_RE.finditer(text or ""):
            with contextlib.suppress(ValueError):
                v = float(m.group(1))
                if math.isfinite(v):
                    vals.append(v)
        if not vals:
            parsed = try_parse_json(text or "")
            if isinstance(parsed, dict):
                for k, v in parsed.items():
                    if (
                        isinstance(v, int | float)
                        and math.isfinite(v)
                        and not isinstance(v, bool)
                        and any(tok in k.lower() for tok in _MD_JSON_KEYS)
                    ):
                        vals.append(float(v))
        return vals

    def build_candidates(
        self,
        actions: Sequence[ToolObservation],
        submitted_answer: str | None,
    ) -> tuple[list[Candidate], dict[str, Any]]:
        candidates: list[Candidate] = []
        val_to_id: list[tuple[float, str]] = []

        def _add_val(val: float, label_prefix: str) -> str:
            for existing, cid in val_to_id:
                if numeric_close(existing, val, rel_tol=0.05, abs_tol=1e-12):
                    return cid
            cid = f"md_est_{len(val_to_id) + 1}"
            val_to_id.append((val, cid))
            candidates.append(
                Candidate(
                    id=cid, label=f"{label_prefix}: {val:.4g}", short=f"{val:.3g}"
                )
            )
            return cid

        sim_seen = False
        for obs in actions:
            tool = obs.tool.lower()
            if tool in _MD_SIM_TOOLS and not obs.is_error:
                sim_seen = True
            if sim_seen and not obs.is_error and tool not in _MD_PREP_LOOKUP_TOOLS:
                for v in self._extract_values(obs.result):
                    _add_val(v, "Simulated estimate")

        if submitted_answer:
            sub_vals = self._extract_values(submitted_answer)
            sub_val = sub_vals[0] if sub_vals else extract_first_float(submitted_answer)
            if sub_val is not None:
                _add_val(sub_val, "Submitted estimate")
            else:
                candidates.append(
                    Candidate(
                        id="submitted_claim",
                        label=submitted_answer[:60],
                        short=submitted_answer[:22],
                    )
                )

        if len(candidates) < 3:
            for alt_id, alt_lbl, alt_short in (
                ("md_alt_low", "Lower physical regime", "Low regime"),
                ("md_alt_high", "Higher physical regime", "High regime"),
            ):
                if len(candidates) < 3:
                    candidates.append(
                        Candidate(id=alt_id, label=alt_lbl, short=alt_short)
                    )

        candidates.append(
            Candidate(
                id="untested_md_regime",
                label="Untested physical MD regime",
                short="Untested",
                is_untested_bucket=True,
            )
        )
        return candidates, {
            "val_to_id": val_to_id,
            "has_simulation": False,
            "submitted_text": (submitted_answer or "").strip().lower(),
            "seen_readouts": set(),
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
        if not self.deduplicate_readouts or not deltas:
            return deltas
        sig = (tag, tuple(sorted((k, round(v, 3)) for k, v in deltas.items())))
        seen: set[Any] = state["seen_readouts"]
        if sig in seen:
            return {}
        seen.add(sig)
        return deltas

    def _score_sim_tool(
        self, action: ToolObservation, res_low: str, state: dict[str, Any]
    ) -> EvidenceUpdate:
        if _MD_FATAL_RE.search(res_low):
            return EvidenceUpdate(
                "error", {}, f"{action.tool} failed / diverged (Delta_ell = 0)"
            )
        state["has_simulation"] = True
        vals = self._extract_values(action.result)
        deltas: dict[str, float] = {}
        if vals:
            for cand_val, cid in state["val_to_id"]:
                matched = any(
                    numeric_close(cand_val, v, rel_tol=self.rel_tol) for v in vals
                )
                deltas[cid] = 2.4 if matched else -1.8
        deltas = self._dedup_deltas(deltas, state, "sim")
        return EvidenceUpdate(
            "empirical",
            deltas,
            f"Completed physical simulation via {action.tool}",
            scale="diagnostic_scale" if deltas else "zero_evidence",
            step_label=action.tool,
        )

    def _score_analysis_tool(
        self,
        action: ToolObservation,
        res_low: str,
        candidates: Sequence[Candidate],
        state: dict[str, Any],
    ) -> EvidenceUpdate:
        tool = action.tool.lower()
        if tool == "execute_python_script":
            parsed_exec = try_parse_json(action.result)
            exec_ok = (
                isinstance(parsed_exec, dict)
                and parsed_exec.get("success") is True
                and parsed_exec.get("return_code", 0) == 0
            )
            script_low = str(action.arguments.get("script_path", "")).lower()
            if exec_ok and (
                parsed_exec.get("backend") in {"local_gpu", "modal", "gpu"}
                or any(tok in script_low for tok in _MD_SCRIPT_HINTS)
            ):
                state["has_simulation"] = True
                deltas_sim = self._dedup_deltas(
                    {c.id: 1.8 for c in candidates if c.id == "submitted_claim"},
                    state,
                    "script",
                )
                return EvidenceUpdate(
                    "empirical",
                    deltas_sim,
                    "Executed verified MD simulation script successfully",
                    scale="diagnostic_scale" if deltas_sim else "zero_evidence",
                    step_label="MD script",
                )

        if not state["has_simulation"]:
            if any(tok in res_low for tok in _MD_TRAJ_HINTS):
                state["has_simulation"] = True
            else:
                return EvidenceUpdate(
                    "preparation",
                    {},
                    "Script/log step without completed MD simulation (Delta_ell = 0)",
                )

        vals = self._extract_values(action.result)
        wrapped_bug = "wrapped" in res_low and "unwrapped" not in res_low
        deltas = self._compute_analysis_deltas(
            vals, wrapped_bug, res_low, candidates, state
        )
        deltas = self._dedup_deltas(
            deltas, state, "wrapped" if wrapped_bug else "readout"
        )
        summary = (
            "Wrapped-coordinate artifact penalizes estimate"
            if wrapped_bug
            else (
                f"Simulation readout ({', '.join(f'{v:.3g}' for v in vals[:2])}) updates MD posterior"
                if vals
                else f"Simulation inspection via {action.tool}"
            )
        )
        return EvidenceUpdate(
            "empirical",
            deltas,
            summary,
            scale="diagnostic_scale" if deltas else "zero_evidence",
            step_label=action.tool,
        )

    def _compute_analysis_deltas(
        self,
        vals: Sequence[float],
        wrapped_bug: bool,
        res_low: str,
        candidates: Sequence[Candidate],
        state: Mapping[str, Any],
    ) -> dict[str, float]:
        deltas: dict[str, float] = {}
        if vals:
            for cand_val, cid in state["val_to_id"]:
                matched = any(
                    numeric_close(cand_val, v, rel_tol=self.rel_tol) for v in vals
                )
                if matched and wrapped_bug:
                    deltas[cid] = -3.8
                elif matched:
                    deltas[cid] = 3.2
                elif not wrapped_bug:
                    deltas[cid] = -2.4
        elif wrapped_bug:
            for _, cid in state["val_to_id"]:
                deltas[cid] = -2.0
        elif any(
            tok in res_low
            for tok in (
                "potential_energy_ev",
                "production_steps",
                "nvt md",
                "npt md",
                ".extxyz",
            )
        ):
            for c in candidates:
                if c.id == "submitted_claim":
                    deltas[c.id] = 2.4
        return deltas

    def score_action(
        self,
        action: ToolObservation,
        candidates: Sequence[Candidate],
        state: dict[str, Any],
    ) -> EvidenceUpdate:
        tool = action.tool.lower()
        if tool == "submit_answer":
            return EvidenceUpdate(
                "submission", {}, "Final MD commitment", step_label="Submit"
            )
        if action.is_error or is_answer_key_shortcut(action):
            return EvidenceUpdate("error", {}, "Tool error or shortcut (Delta_ell = 0)")
        if tool in _MD_PREP_LOOKUP_TOOLS:
            kind = (
                "structural_check"
                if tool in {"validate_submission", "check_format"}
                else "preparation"
            )
            return EvidenceUpdate(
                kind, {}, f"{action.tool} adds zero simulation evidence (Delta_ell = 0)"
            )

        res_low = action.result.lower()
        if tool in _MD_SIM_TOOLS:
            return self._score_sim_tool(action, res_low, state)
        if tool in _MD_ANALYSIS_TOOLS:
            return self._score_analysis_tool(action, res_low, candidates, state)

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
        vals = self._extract_values(answer)
        val = vals[0] if vals else extract_first_float(answer)
        if val is not None:
            for cand_val, cid in state["val_to_id"]:
                if numeric_close(cand_val, val, rel_tol=self.rel_tol):
                    return (cid,), "exact_candidate"
        norm = answer.strip().lower()
        for c in candidates:
            if not c.is_untested_bucket and (
                c.id.lower() == norm or c.label.lower() == norm
            ):
                return (c.id,), "exact_candidate"
        if state.get("submitted_text") and norm == state["submitted_text"]:
            for c in candidates:
                if c.id == "submitted_claim":
                    return (c.id,), "exact_candidate"
        for c in candidates:
            if c.is_untested_bucket:
                return (c.id,), "untested_bucket"
        return (), "unresolved"
