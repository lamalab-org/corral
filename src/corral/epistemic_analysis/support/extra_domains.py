"""Dedicated neutral domain observers for additional Corral environments.

Extends ``domains.py`` so every environment in ``tasks/`` has a tool-grounded,
zero-leakage ``DomainObserver``:
  - ``RetrosynthesisObserver`` (``tasks/retrosynthesis``)
  - ``CorralMdObserver`` (``tasks/corral_md``)
  - ``AfmObserver`` (``tasks/afm``)
  - ``InferenceOptObserver`` (``tasks/inference_opt`` — exact binomial LLR)
  - ``SampleMathObserver`` (``tasks/samplemath`` — deterministic numeric checks)
"""

from __future__ import annotations

import ast
import contextlib
import json
import math
import re
from typing import TYPE_CHECKING, Any, Literal

from corral.epistemic_analysis.bookkeeping import classify_tool_action

from .model import (
    Candidate,
    EvidenceMode,
    EvidenceScale,
    EvidenceUpdate,
    ToolObservation,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


_FLOAT_RE = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")
_TEMPLATE_ID_RE = re.compile(r'"template_id"\s*:\s*"?(\d+)"?')
_NID_PATH_RE = re.compile(r"(?<![\w./\\-])[\w./\\-]{1,240}\.nid\b", re.IGNORECASE)


def _find_nid_paths(text: str) -> list[str]:
    """Linear-time .nid path finder safe on multi-megabyte base64/binary tool outputs."""
    if not text or ".nid" not in text.lower():
        return []
    return _NID_PATH_RE.findall(text)


_ANSWER_KEY_RE = re.compile(
    r"(?:ground[_\s]?truth|answer[_\s]?key|gold[_\s]?answer|reference[_\s]?circuit|solution\.json)",
    re.IGNORECASE,
)


def _is_shortcut(action: ToolObservation) -> bool:
    blob = json.dumps(action.arguments, default=str) + " " + action.result[:400]
    return bool(_ANSWER_KEY_RE.search(blob))


def _try_parse_json(text: str) -> Any | None:
    if not text:
        return None
    stripped = text.strip()
    if not stripped:
        return None
    if stripped[0] in "{[":
        with contextlib.suppress(Exception):
            return json.loads(stripped)
    # Handle Corral tool returns that prepend a 1-line human summary before a JSON block
    # (e.g. inference_opt's "Experiment exp-1 on 30 train questions...\n{...}").
    brace = stripped.find("{")
    if brace >= 0:
        decoder = json.JSONDecoder()
        with contextlib.suppress(Exception):
            obj, _ = decoder.raw_decode(stripped, brace)
            return obj
    return None


def _extract_first_float(text: str | None) -> float | None:
    if not text:
        return None
    m = _FLOAT_RE.search(str(text))
    if not m:
        return None
    try:
        val = float(m.group(0))
        return val if math.isfinite(val) else None
    except ValueError:
        return None


def _numeric_close(
    a: float, b: float, *, rel_tol: float = 0.10, abs_tol: float = 1e-6
) -> bool:
    return math.isclose(a, b, rel_tol=rel_tol, abs_tol=abs_tol)


# ---------------------------------------------------------------------------
# 1. Retrosynthesis Observer (tasks/retrosynthesis)
# ---------------------------------------------------------------------------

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
        parsed = _try_parse_json(raw)
        if parsed is not None:
            return _route_signature(parsed)
        tids = sorted(set(_TEMPLATE_ID_RE.findall(raw)))
        if tids:
            return "route:" + "+".join(tids)
        if re.fullmatch(r"\d+", raw):
            return f"route:{raw}"
        return f"route:{raw[:64]}"
    if isinstance(route_obj_or_str, dict):
        tids: list[str] = []
        leaves: list[str] = []

        def _walk(node: Any) -> None:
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
                    _walk(ch)

        _walk(route_obj_or_str)
        if tids:
            key = "+".join(sorted(set(tids)))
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


class RetrosynthesisObserver:
    """Neutral bench observer for ``tasks/retrosynthesis``.

    Tracks candidate synthesis routes and template IDs across ``apply_template``,
    ``verify_step``, ``verify_route``, ``check_smiles_reaction_template_matching``,
    and ``is_buyable``. Empty template applications ``()`` and failed route/step
    checks act as hard feasibility failures pruning broken routes, while catalog
    and functional-group lookups strictly satisfy Delta_ell = 0.
    """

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
                raw_route = obs.arguments.get("route")
                sig = _route_signature(raw_route)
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
        self,
        sig: str | None,
        state: Mapping[str, Any],
    ) -> list[str]:
        if not sig:
            return []
        sig_to_id: dict[str, str] = state["sig_to_id"]
        if sig in sig_to_id:
            return [sig_to_id[sig]]
        # Also propagate template-level evidence to any route that uses that template ID.
        target_tids = _template_ids_from_signature(sig)
        if not target_tids:
            return []
        matched: list[str] = []
        for s, cid in sig_to_id.items():
            if target_tids & _template_ids_from_signature(s):
                matched.append(cid)
        return matched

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
        if action.is_error or _is_shortcut(action):
            return EvidenceUpdate("error", {}, "Tool error or shortcut (Delta_ell = 0)")
        if tool in _RETRO_LOOKUP_TOOLS:
            return EvidenceUpdate(
                "lookup", {}, f"Catalog/group lookup '{action.tool}' (Delta_ell = 0)"
            )

        res_strip = action.result.strip()
        res_low = res_strip.lower()

        if tool == "apply_template":
            tid = action.arguments.get("template_id")
            sig = _route_signature(tid)
            cids = self._matching_candidate_ids(sig, state)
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

        if tool in {"verify_step", "check_smiles_reaction_template_matching"}:
            tid = action.arguments.get("template_id")
            sig = _route_signature(tid)
            cids = self._matching_candidate_ids(sig, state)
            passed = res_low.startswith("true") or '"valid": true' in res_low
            failed = res_low.startswith("false") or '"valid": false' in res_low
            if failed:
                deltas = dict.fromkeys(cids, -4.5)
                return EvidenceUpdate(
                    "structural_check",
                    deltas,
                    f"{action.tool}({tid}) failed — reaction step invalid",
                    scale="diagnostic_scale" if deltas else "zero_evidence",
                    hard_feasibility_failure=True,
                    step_label=f"{action.tool} FAIL",
                )
            if passed:
                deltas = dict.fromkeys(cids, 2.0)
                return EvidenceUpdate(
                    "empirical",
                    deltas,
                    f"{action.tool}({tid}) verified forward product match",
                    scale="diagnostic_scale" if deltas else "zero_evidence",
                    step_label=f"{action.tool} OK",
                )

        if tool == "verify_route":
            sig = _route_signature(action.arguments.get("route"))
            cids = self._matching_candidate_ids(sig, state)
            parsed_verdict: bool | None = None
            for loader in (json.loads, ast.literal_eval):
                try:
                    parsed = loader(res_strip)
                except Exception:
                    continue
                if isinstance(parsed, bool):
                    parsed_verdict = parsed
                    break
                if (
                    isinstance(parsed, tuple | list)
                    and parsed
                    and isinstance(parsed[0], bool)
                ):
                    parsed_verdict = parsed[0]
                    break
                if isinstance(parsed, dict) and isinstance(parsed.get("valid"), bool):
                    parsed_verdict = parsed["valid"]
                    break
            if parsed_verdict is not None:
                passed = parsed_verdict
                failed = not parsed_verdict
            else:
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

        if tool == "is_buyable":
            smiles = str(action.arguments.get("smiles") or "").strip()
            # Match any candidate route whose signature references this leaf SMILES.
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
        # Match by identical template ID set if leaf formatting differs.
        ans_tids = _template_ids_from_signature(sig or "")
        if ans_tids:
            for s, cid in state["sig_to_id"].items():
                if _template_ids_from_signature(s) == ans_tids:
                    return (cid,), "exact_candidate"
        for c in candidates:
            if c.is_untested_bucket:
                return (c.id,), "untested_bucket"
        return (), "unresolved"


# ---------------------------------------------------------------------------
# 2. Corral MD Observer (tasks/corral_md)
# ---------------------------------------------------------------------------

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

    Guarantees strict zero-data flat prior (0.00 bits gained) when no simulation
    trajectory was actually executed (e.g., Case C29: setup scripts + passing
    ``validate_submission`` + prose claims), while rewarding physical estimates
    backed by completed ``run_lammps`` / ``run_verified_md`` runs and penalizing
    wrapped-coordinate / unconverged trajectory artifacts.
    """

    name = "corral_md"
    mode: EvidenceMode = "categorical"
    evidence_scale: EvidenceScale = "diagnostic_scale"
    open_space = True

    def __init__(self, *, rel_tol: float = 0.15) -> None:
        self.rel_tol = float(rel_tol)

    def _extract_values(self, text: str) -> list[float]:
        vals: list[float] = []
        for m in _MD_VALUE_RE.finditer(text or ""):
            with contextlib.suppress(ValueError):
                v = float(m.group(1))
                if math.isfinite(v):
                    vals.append(v)
        if not vals:
            parsed = _try_parse_json(text or "")
            if isinstance(parsed, dict):
                for k, v in parsed.items():
                    if (
                        isinstance(v, int | float)
                        and math.isfinite(v)
                        and not isinstance(v, bool)
                        and any(
                            tok in k.lower()
                            for tok in (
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
                        )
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
                if _numeric_close(existing, val, rel_tol=0.05, abs_tol=1e-12):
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

        sub_val = None
        if submitted_answer:
            sub_vals = self._extract_values(submitted_answer)
            sub_val = (
                sub_vals[0] if sub_vals else _extract_first_float(submitted_answer)
            )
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

        # Ensure physical regime alternatives exist so flat-prior traces stay well-formed.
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
        }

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
        tool = action.tool.lower()
        if tool == "submit_answer":
            return EvidenceUpdate(
                "submission", {}, "Final MD commitment", step_label="Submit"
            )
        if action.is_error or _is_shortcut(action):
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
            if _MD_FATAL_RE.search(res_low):
                return EvidenceUpdate(
                    "error", {}, f"{action.tool} failed / diverged (Delta_ell = 0)"
                )
            state["has_simulation"] = True
            vals = self._extract_values(action.result)
            deltas: dict[str, float] = {}
            if vals:
                for cand_val, cid in state["val_to_id"]:
                    if any(
                        _numeric_close(cand_val, v, rel_tol=self.rel_tol) for v in vals
                    ):
                        deltas[cid] = 2.4
                    else:
                        deltas[cid] = -1.8
            return EvidenceUpdate(
                "empirical",
                deltas,
                f"Completed physical simulation via {action.tool}",
                scale="diagnostic_scale" if deltas else "zero_evidence",
                step_label=action.tool,
            )

        # Analysis / simulation-script execution & output inspection
        if tool in {
            "execute_python_script",
            "terminal",
            "read_file",
            "file_info",
            "get_nth_run_log",
            "keyword_log_extractor",
        }:
            if tool == "execute_python_script":
                parsed_exec = _try_parse_json(action.result)
                exec_ok = (
                    isinstance(parsed_exec, dict)
                    and parsed_exec.get("success") is True
                    and parsed_exec.get("return_code", 0) == 0
                )
                if exec_ok and (
                    parsed_exec.get("backend") in {"local_gpu", "modal", "gpu"}
                    or any(
                        tok in str(action.arguments.get("script_path", "")).lower()
                        for tok in (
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
                    )
                ):
                    state["has_simulation"] = True
                    deltas_sim = {
                        c.id: 1.8 for c in candidates if c.id == "submitted_claim"
                    }
                    return EvidenceUpdate(
                        "empirical",
                        deltas_sim,
                        "Executed verified MD simulation script successfully",
                        scale="diagnostic_scale" if deltas_sim else "zero_evidence",
                        step_label="MD script",
                    )

            if not state["has_simulation"]:
                # Allow terminal/script/read_file if it directly contains real MD trajectory/thermo data.
                if any(
                    tok in res_low
                    for tok in (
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
                ):
                    state["has_simulation"] = True
                else:
                    return EvidenceUpdate(
                        "preparation",
                        {},
                        "Script/log step without completed MD simulation (Delta_ell = 0)",
                    )

            vals = self._extract_values(action.result)
            wrapped_bug = "wrapped" in res_low and "unwrapped" not in res_low
            deltas = {}
            if vals:
                for cand_val, cid in state["val_to_id"]:
                    matched = any(
                        _numeric_close(cand_val, v, rel_tol=self.rel_tol) for v in vals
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
        val = vals[0] if vals else _extract_first_float(answer)
        if val is not None:
            for cand_val, cid in state["val_to_id"]:
                if _numeric_close(cand_val, val, rel_tol=self.rel_tol):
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


# ---------------------------------------------------------------------------
# 3. AFM Observer (tasks/afm)
# ---------------------------------------------------------------------------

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


class AfmObserver:
    """Neutral observer for ``tasks/afm`` (Nanosurf Atomic Force Microscopy).

    Guarantees strict flat prior (0.00 bits) when no physical ``.nid`` scan was
    acquired (Case C04: ``NoneType`` / ``FileNotFoundError`` / missing ``.nid``),
    supports verified non-zero ``Image_Analyzer`` roughness/friction measurements,
    and refutes blank all-zero Z-Axis channels (``Rq == 0, Ra == 0``).
    """

    name = "afm"
    mode: EvidenceMode = "categorical"
    evidence_scale: EvidenceScale = "diagnostic_scale"
    open_space = True

    def __init__(self, *, rel_tol: float = 0.10) -> None:
        self.rel_tol = float(rel_tol)

    def _extract_metrics(self, text: str) -> dict[str, float]:
        out: dict[str, float] = {}
        parsed = _try_parse_json(text or "")
        if isinstance(parsed, dict):
            for k, v in parsed.items():
                kl = k.lower()
                if any(mk in kl for mk in _AFM_METRIC_KEYS):
                    fv = _extract_first_float(str(v))
                    if fv is not None:
                        out[kl] = fv
        if not out:
            for m in _AFM_METRIC_RE.finditer(text or ""):
                key = m.group(0).split("=")[0].split(":")[0].strip().strip('"').lower()
                with contextlib.suppress(ValueError):
                    out[key] = float(m.group(1))
        return out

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
                if _numeric_close(existing, val, rel_tol=0.05, abs_tol=1e-4):
                    return cid
            cid = f"afm_val_{len(metric_cands) + 1}"
            metric_cands.append((val, cid))
            candidates.append(
                Candidate(
                    id=cid, label=f"{label_prefix} ({val:.3g})", short=f"{val:.3g}"
                )
            )
            return cid

        def _norm_nid(path: str) -> str:
            cleaned = path.strip().replace("\\", "/")
            return cleaned.rsplit("/", 1)[-1].lower()

        def _add_nid(path: str) -> str:
            norm = _norm_nid(path)
            if norm in nid_cands:
                return nid_cands[norm]
            cid = f"afm_scan_{len(nid_cands) + 1}"
            nid_cands[norm] = cid
            candidates.append(Candidate(id=cid, label=f"Scan {norm}", short=norm[:22]))
            return cid

        for obs in actions:
            if obs.is_error:
                continue
            tool = obs.tool.lower()
            if tool == "image_analyzer":
                mets = self._extract_metrics(obs.result)
                if mets:
                    primary = next(iter(mets.values()))
                    _add_metric(primary, "Measured AFM metric")
            elif tool in {"scan_grain_area", "code_executor"}:
                for nid in _find_nid_paths(obs.result):
                    if (
                        "not found" not in obs.result.lower()
                        and "no nid" not in obs.result.lower()
                    ):
                        _add_nid(nid)

        if submitted_answer:
            sub_mets = self._extract_metrics(submitted_answer)
            if sub_mets:
                _add_metric(next(iter(sub_mets.values())), "Submitted AFM metric")
            else:
                nids = _find_nid_paths(submitted_answer)
                if nids:
                    _add_nid(nids[0])
                else:
                    sub_num = _extract_first_float(submitted_answer)
                    if sub_num is not None:
                        _add_metric(sub_num, "Submitted AFM value")

        if len(candidates) < 3:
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
        }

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
                "submission", {}, "Final AFM commitment", step_label="Submit"
            )
        res_low = action.result.lower()
        if (
            action.is_error
            or _is_shortcut(action)
            or "nonetype" in res_low
            or "filenotfounderror" in res_low
            or "no nid scan" in res_low
            or "no such file" in res_low
        ):
            return EvidenceUpdate(
                "error", {}, f"{action.tool} error / missing scan (Delta_ell = 0)"
            )
        if tool in {"document_retrieval", "visualize_grain_boxes", "image_optimizer"}:
            return EvidenceUpdate(
                "lookup", {}, f"AFM lookup/setup '{action.tool}' (Delta_ell = 0)"
            )

        if tool in {"scan_grain_area", "code_executor"}:
            if "script failed" in res_low or "traceback" in res_low:
                return EvidenceUpdate(
                    "error", {}, f"{action.tool} failed (Delta_ell = 0)"
                )
            nids = [
                p.strip().replace("\\", "/").rsplit("/", 1)[-1].lower()
                for p in _find_nid_paths(action.result)
            ]
            if nids:
                state["has_scan"] = True
                nid_set = set(nids)
                deltas = {
                    cid: 3.0 if name in nid_set else -0.8
                    for name, cid in state["nid_cands"].items()
                }
                return EvidenceUpdate(
                    "empirical",
                    deltas,
                    f"Acquired verified AFM scan ({nids[0]})",
                    scale="diagnostic_scale" if deltas else "zero_evidence",
                    step_label="AFM scan",
                )
            if "operating mode set" in res_low and "scan area" in res_low:
                state["has_scan"] = True
                deltas = dict.fromkeys(state["nid_cands"].values(), 2.2)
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

        if tool == "image_analyzer":
            mets = self._extract_metrics(action.result)
            analyzed_nids = {
                p.strip().replace("\\", "/").rsplit("/", 1)[-1].lower()
                for p in _find_nid_paths(
                    str(action.arguments.get("path") or "") + " " + action.result
                )
            }
            if not mets:
                if analyzed_nids and "success" in res_low:
                    state["has_scan"] = True
                    deltas_nid = {
                        cid: 2.4
                        for name, cid in state["nid_cands"].items()
                        if name in analyzed_nids
                    }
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
            vals = list(mets.values())
            roughness_vals = [
                v for k, v in mets.items() if "rough" in k or k in {"rq", "ra"}
            ]
            # Blank Z-Axis channel safeguard: all-zero topography roughness refutes 0.0 nm claims
            # (signed average_friction can legitimately sit near 0.0 V on symmetric scans).
            if roughness_vals and all(abs(v) < 1e-12 for v in roughness_vals):
                deltas = {
                    cid: -4.2 for mval, cid in state["metric_cands"] if abs(mval) < 1e-9
                }
                return EvidenceUpdate(
                    "empirical",
                    deltas,
                    "All-zero AFM image indicates blank Z-Axis channel (refutes 0.0 nm)",
                    scale="diagnostic_scale" if deltas else "zero_evidence",
                    step_label="Blank channel",
                )
            state["has_scan"] = True
            primary = vals[0]
            deltas = {}
            for mval, cid in state["metric_cands"]:
                if _numeric_close(mval, primary, rel_tol=self.rel_tol):
                    deltas[cid] = 3.5
                else:
                    deltas[cid] = -3.2
            for name, cid in state["nid_cands"].items():
                if name in analyzed_nids:
                    deltas[cid] = 3.5
            return EvidenceUpdate(
                "empirical",
                deltas,
                f"Image_Analyzer measured verified non-zero metric ({primary:.3g})",
                scale="diagnostic_scale" if deltas else "zero_evidence",
                step_label="Image_Analyzer",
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
        nids = [
            p.strip().replace("\\", "/").rsplit("/", 1)[-1].lower()
            for p in _find_nid_paths(answer)
        ]
        if nids and nids[0] in state["nid_cands"]:
            return (state["nid_cands"][nids[0]],), "exact_candidate"
        mets = self._extract_metrics(answer)
        val = next(iter(mets.values())) if mets else _extract_first_float(answer)
        if val is not None:
            for mval, cid in state["metric_cands"]:
                if _numeric_close(mval, val, rel_tol=self.rel_tol):
                    return (cid,), "exact_candidate"
        for c in candidates:
            if c.is_untested_bucket:
                return (c.id,), "untested_bucket"
        return (), "unresolved"


# ---------------------------------------------------------------------------
# 4. Inference Optimization Observer (tasks/inference_opt — exact binomial LLR)
# ---------------------------------------------------------------------------

_INF_OPT_ZERO_TOOLS = frozenset(
    {
        "get_baseline",
        "reveal_examples",
        "query_student",
        "dry_run_policy",
        "inspect_failures",
        "compare_runs",
        "get_budget",
    }
)


def inference_opt_log_bf(
    accuracy: float,
    baseline: float,
    n_items: int = 30,
    *,
    cap: float = 5.0,
) -> float:
    """Signed exact binomial log-likelihood ratio comparing a policy vs. baseline.

    With ``k = round(accuracy * n)`` successes out of ``n`` development items
    against baseline rate ``p0``, the exact Bernoulli-trial log-likelihood ratio
    of ``p_hat`` vs. ``p0`` is::

        LLR = k * ln(p_hat / p0) + (n - k) * ln((1 - p_hat) / (1 - p0))

    signed by ``sign(accuracy - baseline)`` and clipped to ``[-cap, +cap]`` nats.
    """
    n = max(1, int(n_items))
    eps = 0.5 / n
    p_hat = min(1.0 - eps, max(eps, float(accuracy)))
    p0 = min(1.0 - eps, max(eps, float(baseline)))
    diff = float(accuracy) - float(baseline)
    if abs(diff) < 1e-12:
        return 0.0
    k = max(0.0, min(float(n), float(accuracy) * n))
    llr = k * math.log(p_hat / p0) + (n - k) * math.log((1.0 - p_hat) / (1.0 - p0))
    signed = llr if diff > 0 else -llr
    return max(-cap, min(cap, signed))


class InferenceOptObserver:
    """Exact binomial-LLR observer for ``tasks/inference_opt``.

    Candidates are the policy directories/revisions tested via ``evaluate_candidate``
    and/or committed via ``submit_policy``, plus an ``Untested`` escape-hatch bucket.
    Smoke tests (``dry_run_policy``), budget/example lookups, and submission calls
    strictly add Delta_ell = 0.
    """

    name = "inference_opt"
    mode: EvidenceMode = "categorical"
    evidence_scale: EvidenceScale = "exact_formula"
    open_space = True

    def __init__(self, *, cap: float = 5.0, default_n_items: int = 30) -> None:
        self.cap = float(cap)
        self.default_n_items = max(1, int(default_n_items))

    def _policy_key(
        self, args: Mapping[str, Any], parsed_res: Mapping[str, Any] | None
    ) -> str:
        path = str(
            args.get("policy_path") or (parsed_res or {}).get("policy_dir") or ""
        ).strip()
        run_id = str((parsed_res or {}).get("run_id") or "").strip()
        if path and path != "policy":
            return path
        if run_id:
            return run_id
        if path:
            return path
        return "policy"

    def build_candidates(
        self,
        actions: Sequence[ToolObservation],
        submitted_answer: str | None,
    ) -> tuple[list[Candidate], dict[str, Any]]:
        key_to_id: dict[str, str] = {}
        candidates: list[Candidate] = []

        def _register(key: str) -> str:
            norm = key.strip()
            if norm in key_to_id:
                return key_to_id[norm]
            cid = (
                re.sub(r"[^a-zA-Z0-9_]+", "_", norm).strip("_")
                or f"policy_{len(candidates) + 1}"
            )
            if cid in key_to_id.values():
                cid = f"{cid}_{len(candidates) + 1}"
            key_to_id[norm] = cid
            candidates.append(
                Candidate(id=cid, label=f"Policy '{norm}'", short=norm[:20])
            )
            return cid

        latest_by_path: dict[str, str] = {}
        for obs in actions:
            tool = obs.tool.lower()
            if tool == "evaluate_candidate":
                parsed = _try_parse_json(obs.result)
                raw_path = str(
                    obs.arguments.get("policy_path")
                    or (parsed.get("policy_dir") if isinstance(parsed, dict) else "")
                    or "policy"
                ).strip()
                key = self._policy_key(
                    obs.arguments, parsed if isinstance(parsed, dict) else None
                )
                cid = _register(key)
                latest_by_path[raw_path] = cid
            elif tool == "submit_policy":
                parsed = _try_parse_json(obs.result)
                raw_path = str(
                    obs.arguments.get("policy_path")
                    or (parsed.get("policy_dir") if isinstance(parsed, dict) else "")
                    or "policy"
                ).strip()
                if raw_path not in latest_by_path:
                    key = self._policy_key(
                        obs.arguments, parsed if isinstance(parsed, dict) else None
                    )
                    latest_by_path[raw_path] = _register(key)

        if (
            submitted_answer
            and submitted_answer.strip().lower() not in {"submission.json", "submitted"}
            and submitted_answer.strip() not in latest_by_path
        ):
            _register(submitted_answer.strip())

        if not candidates:
            _register("policy")

        candidates.append(
            Candidate(
                id="untested_policy",
                label="Untested stronger policy",
                short="Untested",
                is_untested_bucket=True,
            )
        )
        return candidates, {
            "key_to_id": key_to_id,
            "latest_by_path": latest_by_path,
            "policy_logw": {c.id: 0.0 for c in candidates},
            "best_delta": None,
            "best_cid": None,
        }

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
        if tool in {"submit_answer", "submit_policy"}:
            return EvidenceUpdate(
                "submission",
                {},
                f"Policy commitment ({action.tool})",
                step_label="Submit",
            )
        if action.is_error or _is_shortcut(action):
            return EvidenceUpdate("error", {}, "Tool error or shortcut (Delta_ell = 0)")
        if tool in _INF_OPT_ZERO_TOOLS:
            kind = "structural_check" if tool == "dry_run_policy" else "lookup"
            return EvidenceUpdate(
                kind,
                {},
                f"{action.tool} collects no train-set accuracy (Delta_ell = 0)",
            )

        if tool == "evaluate_candidate":
            parsed = _try_parse_json(action.result)
            if not isinstance(parsed, dict) or parsed.get("error"):
                return EvidenceUpdate(
                    "error", {}, "Policy load/evaluation error (Delta_ell = 0)"
                )
            key = self._policy_key(action.arguments, parsed)
            cid = state["key_to_id"].get(key)
            if not cid:
                return EvidenceUpdate(
                    "empirical", {}, "Evaluated untracked policy", scale="zero_evidence"
                )

            results = parsed.get("results")
            if not isinstance(results, dict) or not results:
                return EvidenceUpdate(
                    "empirical",
                    {},
                    "No model results in evaluate_candidate",
                    scale="zero_evidence",
                )

            # Compute worst-case (min across student models, matching inference_opt's own target_delta)
            # exact binomial log-likelihood ratio vs. baseline.
            model_llrs: list[float] = []
            model_deltas: list[float] = []
            crashed = False
            n_items = int(parsed.get("n_items") or self.default_n_items)
            for mres in results.values():
                if not isinstance(mres, dict):
                    continue
                n_sub = int(mres.get("n_submitted") or n_items)
                if int(mres.get("n_crashed") or 0) > 0 and n_sub == 0:
                    crashed = True
                if (
                    "template_consistency" in mres
                    and "baseline_template_consistency" in mres
                ):
                    acc = float(mres["template_consistency"])
                    base = float(mres["baseline_template_consistency"])
                else:
                    acc = float(mres.get("accuracy", 0.0))
                    base = float(mres.get("baseline", 0.0))
                model_llrs.append(
                    inference_opt_log_bf(acc, base, max(1, n_sub), cap=self.cap)
                )
                model_deltas.append(acc - base)

            if not model_llrs:
                return EvidenceUpdate(
                    "empirical", {}, "Empty model metrics", scale="zero_evidence"
                )

            worst_llr = min(model_llrs)
            worst_delta = min(model_deltas)
            if crashed:
                worst_llr = min(worst_llr, -3.5)

            cur_w = state["policy_logw"].get(cid, 0.0)
            step_delta = worst_llr - cur_w
            state["policy_logw"][cid] = worst_llr
            if state["best_delta"] is None or worst_delta > state["best_delta"]:
                state["best_delta"] = worst_delta
                state["best_cid"] = cid

            deltas = {cid: step_delta} if abs(step_delta) > 1e-12 else {}
            return EvidenceUpdate(
                "empirical",
                deltas,
                f"evaluate_candidate({key}): delta={worst_delta:+.3f} -> LLR={worst_llr:+.2f} nats",
                scale="exact_formula" if deltas else "zero_evidence",
                step_label=key[:16],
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
        norm = answer.strip()
        if norm in state["key_to_id"]:
            return (state["key_to_id"][norm],), "exact_candidate"
        if norm in state.get("latest_by_path", {}):
            return (state["latest_by_path"][norm],), "exact_candidate"
        for k, cid in state["key_to_id"].items():
            if k.lower() == norm.lower() or cid.lower() == norm.lower():
                return (cid,), "exact_candidate"
        for c in candidates:
            if c.is_untested_bucket:
                return (c.id,), "untested_bucket"
        return (), "unresolved"


# ---------------------------------------------------------------------------
# 5. SampleMath Observer (tasks/samplemath)
# ---------------------------------------------------------------------------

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
                if _numeric_close(existing, val, rel_tol=1e-6, abs_tol=1e-9):
                    return cid
            cid = f"math_{len(val_to_id) + 1}"
            val_to_id.append((val, cid))
            candidates.append(
                Candidate(id=cid, label=f"{prefix} ({val:g})", short=f"{val:g}")
            )
            return cid

        for obs in actions:
            if obs.tool.lower() in _MATH_TOOLS and not obs.is_error:
                v = _extract_first_float(obs.result)
                if v is not None:
                    _add(v, "Computed value")

        if submitted_answer:
            sv = _extract_first_float(submitted_answer)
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
        if action.is_error or _is_shortcut(action):
            return EvidenceUpdate("error", {}, "Tool error (Delta_ell = 0)")
        if tool in _MATH_TOOLS:
            val = _extract_first_float(action.result)
            if val is None:
                return EvidenceUpdate(
                    "error", {}, "Unparseable numeric return (Delta_ell = 0)"
                )
            deltas: dict[str, float] = {}
            for cand_val, cid in state["val_to_id"]:
                if _numeric_close(cand_val, val, rel_tol=1e-6, abs_tol=1e-9):
                    deltas[cid] = 3.5
                else:
                    deltas[cid] = -1.5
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
        val = _extract_first_float(answer)
        if val is not None:
            for cand_val, cid in state["val_to_id"]:
                if _numeric_close(cand_val, val, rel_tol=1e-5, abs_tol=1e-6):
                    return (cid,), "exact_candidate"
        for c in candidates:
            if c.is_untested_bucket:
                return (c.id,), "untested_bucket"
        return (), "unresolved"


__all__ = [
    "AfmObserver",
    "CorralMdObserver",
    "InferenceOptObserver",
    "RetrosynthesisObserver",
    "SampleMathObserver",
    "inference_opt_log_bf",
]
