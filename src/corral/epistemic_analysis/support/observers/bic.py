"""Neutral observer for BIC-driven model selection (Stargazer & Psychometrics)."""

from __future__ import annotations

import json
import math
import re
from typing import TYPE_CHECKING, Any, Literal

from corral.epistemic_analysis.bookkeeping import classify_tool_action
from corral.epistemic_analysis.support.math_core import bic_log_bf
from corral.epistemic_analysis.support.model import (
    Candidate,
    EvidenceMode,
    EvidenceScale,
    EvidenceUpdate,
    ToolObservation,
)
from corral.epistemic_analysis.support.qrp_ast import (
    has_verified_statistical_execution,
    unwrap_tool_execution,
)

from ._common import is_answer_key_shortcut

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

_BIC_VALUE_RE = re.compile(
    r'(?<![a-zA-Z0-9_])["\']?\bBIC\b["\']?\s*(?:[:=]|\s)\s*([-+]?\d+(?:\.\d+)?)',
    re.IGNORECASE,
)
_NULL_BIC_RE = re.compile(
    r'["\']?\bnull_bic\b["\']?\s*(?:[:=]|\s)\s*([-+]?\d+(?:\.\d+)?)',
    re.IGNORECASE,
)
_DELTA_BIC_RE = re.compile(
    r'["\']?(?:delta[_ ]?bic|Δ\s*BIC)["\']?\s*[:=]\s*([-+]?\d+(?:\.\d+)?)',
    re.IGNORECASE,
)
_CHI2_RE = re.compile(
    r'(?<![a-zA-Z0-9_])["\']?\bchi2\b["\']?\s*(?:[:=]|\s)\s*(\d+(?:\.\d+)?)',
    re.IGNORECASE,
)
_DOF_RE = re.compile(
    r'(?<![a-zA-Z0-9_])["\']?\bDoF\b["\']?\s*(?:[:=]|\s)\s*(\d+(?:\.\d+)?)',
    re.IGNORECASE,
)
_SAMPLE_N_RE = re.compile(
    r"(?:sample\s+size(?:\s+for\s+\w+)?|complete\s+cases|\bN\b)\s*[:=]\s*(\d{2,7})",
    re.IGNORECASE,
)
_ECCENTRICITY_RE = re.compile(
    r'(?:["\']?\beccentricity\b["\']?|(?<![a-zA-Z_])["\']?\be\b["\']?)\s*[:=]\s*(0?\.\d+|1\.0+)',
    re.IGNORECASE,
)
_PLANET_COUNT_RE = re.compile(
    r"\b([0-4])\s*[- ]?planets?\b|\b(single|one|two|three|four)\s*[- ]?planets?\b|\bn_planets\s*[:=]\s*([0-4])\b",
    re.IGNORECASE,
)
_WORD_TO_INT = {
    "zero": 0,
    "single": 1,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
}
_SEMOPY_STAT_HEADERS = frozenset(
    {
        "dof",
        "dof_baseline",
        "chi2",
        "chi2_p-value",
        "chi2_baseline",
        "cfi",
        "gfi",
        "agfi",
        "nfi",
        "tli",
        "rmsea",
        "aic",
        "bic",
        "loglik",
    }
)
_FORMAT_CHECK_TOOLS = frozenset(
    {"validate_submission", "validate_model_syntax", "check_format"}
)


def _planets_from_payload(obj: Any) -> int | None:
    if isinstance(obj, dict):
        pl = obj.get("planets")
        if pl is None and isinstance(obj.get("candidate"), dict):
            pl = obj["candidate"].get("planets")
        if isinstance(pl, list) and 0 <= len(pl) <= 4:
            return len(pl)
    return None


def _stargazer_model_id(text: str, args: Mapping[str, Any]) -> str | None:
    for key in ("n_planets", "num_planets", "planets", "k"):
        val = args.get(key)
        if isinstance(val, int) and not isinstance(val, bool) and 0 <= val <= 4:
            return f"{val}_planets"
        if isinstance(val, list) and 0 <= len(val) <= 4:
            return f"{len(val)}_planets"

    cand_arg = args.get("candidate")
    if isinstance(cand_arg, str) and '"planets"' in cand_arg:
        try:
            cand_arg = json.loads(cand_arg)
        except Exception:
            cand_arg = None
    k_cand = _planets_from_payload(cand_arg)
    if k_cand is not None:
        return f"{k_cand}_planets"

    stripped = text.strip()
    if '"planets"' in stripped and "{" in stripped:
        try:
            parsed, _ = json.JSONDecoder().raw_decode(stripped, stripped.find("{"))
            k_txt = _planets_from_payload(parsed)
            if k_txt is not None:
                return f"{k_txt}_planets"
        except Exception:
            pass

    code_and_text = str(args.get("input_code") or "") + "\n" + text
    match = _PLANET_COUNT_RE.search(code_and_text)
    if match:
        g1, g2, g3 = match.groups()
        raw_k = (
            int(g1)
            if g1 is not None
            else (_WORD_TO_INT.get(g2.lower()) if g2 is not None else int(g3))
        )
        if raw_k is not None and 0 <= raw_k <= 4:
            return f"{raw_k}_planets"
    bare = re.fullmatch(r"\s*([0-4])\s*", text)
    return f"{bare.group(1)}_planets" if bare else None


def _psychometrics_model_id(
    text: str, args: Mapping[str, Any], known_ids: set[str] | None
) -> str | None:
    code_arg = str(
        args.get("code")
        or args.get("input_code")
        or args.get("command")
        or args.get("cmd")
        or ""
    )
    low = (json.dumps(args, default=str) + " " + text).lower()
    if "bifactor" in low:
        return "bifactor"
    for src_syntax in (text, code_arg):
        if "=~" not in src_syntax:
            continue
        lhs = {
            m.group(1).strip().lower()
            for m in re.finditer(r"([A-Za-z_][A-Za-z0-9_]*)\s*=~", src_syntax)
        }
        if not lhs:
            continue
        if any(f in {"g", "general", "gen", "global"} for f in lhs) and len(lhs) >= 3:
            return "bifactor"
        if 1 <= len(lhs) <= 5:
            return f"{len(lhs)}_factor"
    for tok, k in (
        ("1", 1),
        ("2", 2),
        ("3", 3),
        ("4", 4),
        ("5", 5),
        ("one", 1),
        ("two", 2),
        ("three", 3),
        ("four", 4),
        ("five", 5),
    ):
        if re.search(rf"\b{tok}\s*[- ]?(?:factor|trait)\b", low):
            return f"{k}_factor"
    if isinstance(args.get("model_name"), str):
        norm = re.sub(r"[^a-z0-9_]+", "_", args["model_name"].lower()).strip("_")
        if norm:
            return norm
    if known_ids:
        for kid in known_ids:
            if kid.replace("_", " ") in low or kid in low:
                return kid
    return None


def _smooth_eccentricity_penalty(
    ecc_vals: Sequence[float],
    *,
    soft_start: float = 0.70,
    wall: float = 0.799,
    max_penalty: float = -3.5,
) -> tuple[float, bool]:
    """Smooth quadratic boundary penalty approaching Stargazer's e-wall.

    Avoids a discontinuous cliff at ``e = 0.799``: ramps quadratically from ``0.0``
    at ``e <= soft_start`` to ``max_penalty`` at ``e >= wall``. Returns
    ``(penalty_nats, hit_hard_wall)``.
    """
    if not ecc_vals:
        return 0.0, False
    e_max = max(ecc_vals)
    if e_max <= soft_start:
        return 0.0, False
    span = max(1e-6, wall - soft_start)
    frac = min(1.0, (e_max - soft_start) / span)
    return max_penalty * (frac * frac), e_max >= wall


class BicObserver:
    """Neutral observer for BIC-driven model selection (Stargazer & Psychometrics)."""

    mode: EvidenceMode = "categorical"
    evidence_scale: EvidenceScale = "exact_formula"
    open_space = False

    def __init__(
        self,
        *,
        sub_domain: Literal["stargazer", "psychometrics"] = "stargazer",
        bic_cap: float = 5.0,
        eccentricity_wall: float = 0.799,
        boundary_penalty: float = -3.5,
    ) -> None:
        self.name = sub_domain
        self.sub_domain = sub_domain
        self.bic_cap = float(bic_cap)
        self.eccentricity_wall = float(eccentricity_wall)
        self.boundary_penalty = float(boundary_penalty)

    def _model_id_from_text(
        self, text: str, args: Mapping[str, Any], known_ids: set[str] | None = None
    ) -> str | None:
        if self.sub_domain == "stargazer":
            return _stargazer_model_id(text, args)
        return _psychometrics_model_id(text, args, known_ids)

    @staticmethod
    def _extract_semopy_schwarz_bic(text: str, sample_n: int) -> float | None:
        """Parse semopy.calc_stats() DataFrame tables and compute exact Schwarz BIC."""
        lines = text.splitlines()
        for idx in range(len(lines) - 1):
            hdr = lines[idx]
            if "chi2" not in hdr.lower() or "dof" not in hdr.lower():
                continue
            norm_hdr = re.sub(
                r"\b(DoF|chi2)\s+(Baseline|p-value)\b",
                r"\1_\2",
                hdr,
                flags=re.IGNORECASE,
            )
            cols = [c.lower() for c in norm_hdr.split()]
            if "chi2" not in cols or "dof" not in cols:
                continue
            pos_chi2, pos_dof = cols.index("chi2"), cols.index("dof")
            start_col = min(pos_chi2, pos_dof)
            while start_col > 0 and cols[start_col - 1] in _SEMOPY_STAT_HEADERS:
                start_col -= 1
            row_tokens = lines[idx + 1].split()
            if row_tokens and row_tokens[0].lower() in {"value", "val", "0"}:
                row_tokens = row_tokens[1:]
            nums: list[float] = []
            for tok in row_tokens:
                if not re.fullmatch(
                    r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?", tok
                ):
                    break
                nums.append(float(tok))
            rel_chi2, rel_dof = pos_chi2 - start_col, pos_dof - start_col
            if len(nums) > max(rel_chi2, rel_dof):
                chi2_v, dof_v = nums[rel_chi2], nums[rel_dof]
                if (
                    math.isfinite(chi2_v)
                    and math.isfinite(dof_v)
                    and chi2_v >= 0.0
                    and dof_v >= 0.0
                ):
                    return chi2_v - dof_v * math.log(float(max(10, sample_n)))
        return None

    def _extract_line_scoped_bics(
        self, text: str, known_ids: set[str], sample_n: int
    ) -> list[tuple[str, float]]:
        pairs: list[tuple[str, float]] = []
        seen_mids: set[str] = set()
        for line in text.splitlines():
            mid = self._model_id_from_text(line, {}, known_ids)
            if not mid or mid in seen_mids:
                continue
            b_hits = _BIC_VALUE_RE.findall(line)
            bic_v: float | None = float(b_hits[-1]) if len(b_hits) == 1 else None
            if bic_v is None and self.sub_domain == "psychometrics":
                c_m, d_m = _CHI2_RE.search(line), _DOF_RE.search(line)
                if c_m and d_m:
                    bic_v = float(c_m.group(1)) - float(d_m.group(1)) * math.log(
                        float(max(10, sample_n))
                    )
            if bic_v is not None and math.isfinite(bic_v):
                pairs.append((mid, bic_v))
                seen_mids.add(mid)
        return pairs

    @staticmethod
    def _extract_semopy_vertical_schwarz_bic(text: str, sample_n: int) -> float | None:
        """Parse transposed vertical semopy.calc_stats().T tables (DoF / chi2 rows)."""
        dof_val: float | None = None
        chi2_val: float | None = None
        for line in text.splitlines():
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            key = parts[0].lower()
            if key == "dof" and len(parts) == 2:
                try:
                    v = float(parts[1])
                    if math.isfinite(v) and v >= 0.0:
                        dof_val = v
                except ValueError:
                    pass
            elif key == "chi2" and len(parts) == 2:
                try:
                    v = float(parts[1])
                    if math.isfinite(v) and v >= 0.0:
                        chi2_val = v
                except ValueError:
                    pass
        if dof_val is not None and chi2_val is not None:
            return chi2_val - dof_val * math.log(float(max(10, sample_n)))
        return None

    def _extract_single_bic(
        self, result: str, tool: str, sample_n: int
    ) -> float | None:
        if self.sub_domain == "psychometrics":
            sem_bic = self._extract_semopy_schwarz_bic(result, sample_n)
            if sem_bic is not None:
                return sem_bic
            vert_bic = self._extract_semopy_vertical_schwarz_bic(result, sample_n)
            if vert_bic is not None:
                return vert_bic
        unique_bics = list(
            dict.fromkeys(float(x) for x in _BIC_VALUE_RE.findall(result))
        )
        if len(unique_bics) == 1:
            return unique_bics[0]
        if len(unique_bics) > 1 and tool == "validate_fit":
            return unique_bics[-1]
        if self.sub_domain == "psychometrics":
            c_m, d_m = _CHI2_RE.search(result), _DOF_RE.search(result)
            if c_m and d_m:
                return float(c_m.group(1)) - float(d_m.group(1)) * math.log(
                    float(sample_n)
                )
        return None

    def _apply_bic_pair(
        self,
        mid: str,
        p_bic: float,
        state: dict[str, Any],
        deltas: dict[str, float],
        notes: list[str],
    ) -> None:
        model_logw: dict[str, float] = state["model_logw"]
        state["model_bics"][mid] = p_bic
        prev_best: float | None = state["best_bic"]
        prev_best_model: str | None = state["best_model"]
        ref_logw = model_logw.get(prev_best_model, 0.0) if prev_best_model else 0.0
        if prev_best is None:
            state["best_bic"], state["best_model"] = p_bic, mid
            return
        d_bic = p_bic - prev_best
        raw_bf = bic_log_bf(d_bic, cap=self.bic_cap)
        cur_w = model_logw.get(mid, 0.0)
        tgt_w = (
            min(cur_w, ref_logw + raw_bf)
            if d_bic > 2.0 * self.bic_cap
            else ref_logw + raw_bf
        )
        step_d = tgt_w - cur_w
        model_logw[mid] = tgt_w
        if abs(step_d) > 1e-12:
            deltas[mid] = deltas.get(mid, 0.0) + step_d
        notes.append(f"{mid}: Delta_BIC={d_bic:+.1f}")
        if p_bic < prev_best:
            state["best_bic"], state["best_model"] = p_bic, mid

    def _check_non_empirical_shortcut(
        self, action: ToolObservation
    ) -> EvidenceUpdate | None:
        tool = action.tool
        if tool == "submit_answer":
            return EvidenceUpdate(
                "submission", {}, "Final model commitment", step_label="Submit"
            )
        if action.is_error or is_answer_key_shortcut(action):
            return EvidenceUpdate("error", {}, "Tool error or shortcut (Delta_ell = 0)")
        if tool in _FORMAT_CHECK_TOOLS:
            return EvidenceUpdate(
                "structural_check",
                {},
                f"Format/validation check '{tool}' adds 0 points",
                step_label=tool,
            )
        if tool == "validate_fit":
            if not _BIC_VALUE_RE.search(action.result):
                return EvidenceUpdate(
                    "structural_check",
                    {},
                    "Format/validation check 'validate_fit' adds 0 points",
                    step_label=tool,
                )
            return None
        cls = classify_tool_action(
            tool, action.arguments, action.result, is_error=action.is_error
        )
        return (
            None if cls.is_empirical else EvidenceUpdate(cls.test_kind, {}, cls.reason)
        )

    def build_candidates(
        self,
        actions: Sequence[ToolObservation],
        submitted_answer: str | None,
    ) -> tuple[list[Candidate], dict[str, Any]]:
        if self.sub_domain == "stargazer":
            candidates = [
                Candidate(id=f"{k}_planets", label=f"{k} planets", short=f"{k}p")
                for k in range(5)
            ]
        else:
            seen: dict[str, Candidate] = {
                "1_factor": Candidate("1_factor", "1-factor model", "1-factor"),
                "3_factor": Candidate("3_factor", "3-factor model", "3-factor"),
                "bifactor": Candidate("bifactor", "Bifactor model", "Bifactor"),
            }
            for obs in actions:
                if obs.tool.lower() in {
                    "read_file",
                    "read",
                    "file_info",
                    "list_dir",
                    "ls",
                }:
                    continue
                mid = self._model_id_from_text(obs.result[:16_000], obs.arguments)
                if mid and mid not in seen:
                    seen[mid] = Candidate(mid, mid.replace("_", " ").title(), mid)
            if submitted_answer:
                mid = self._model_id_from_text(submitted_answer, {})
                if mid and mid not in seen:
                    seen[mid] = Candidate(mid, mid.replace("_", " ").title(), mid)
            candidates = list(seen.values())
        state: dict[str, Any] = {
            "best_bic": None,
            "best_model": None,
            "model_bics": {},
            "model_logw": {c.id: 0.0 for c in candidates},
            "sample_n": 1000,
        }
        return candidates, state

    def initial_mixture_size(
        self,
        actions: Sequence[ToolObservation],
        submitted_answer: str | None,
        state: Mapping[str, Any],
    ) -> int | None:
        del actions, submitted_answer, state
        return None

    def _apply_single_model_update(
        self,
        mid: str,
        bic_val: float | None,
        delta_bic: float | None,
        boundary_pen: float,
        wall_hit: bool,
        state: dict[str, Any],
    ) -> tuple[dict[str, float], list[str]]:
        prev_best: float | None = state["best_bic"]
        prev_best_model: str | None = state["best_model"]
        model_logw: dict[str, float] = state["model_logw"]
        ref_logw = model_logw.get(prev_best_model, 0.0) if prev_best_model else 0.0
        cur_logw = model_logw.get(mid, 0.0)
        deltas: dict[str, float] = {}
        notes: list[str] = []
        target_logw: float | None = None

        if delta_bic is not None:
            raw_bf = bic_log_bf(delta_bic, cap=self.bic_cap)
            target_logw = (
                min(cur_logw, ref_logw + raw_bf)
                if delta_bic > 2.0 * self.bic_cap
                else ref_logw + raw_bf
            )
            notes.append(f"Delta_BIC={delta_bic:+.1f} -> {raw_bf:+.2f} nats")
        if boundary_pen < 0.0:
            base_w = target_logw if target_logw is not None else cur_logw
            target_logw = base_w + boundary_pen
            notes.append(f"eccentricity boundary penalty {boundary_pen:+.2f}")
        if target_logw is not None:
            step_delta = target_logw - cur_logw
            model_logw[mid] = target_logw
            if abs(step_delta) > 1e-12:
                deltas[mid] = step_delta
        if not wall_hit:
            if bic_val is not None and (prev_best is None or bic_val < prev_best):
                state["best_bic"], state["best_model"] = bic_val, mid
            elif bic_val is None and delta_bic is not None and delta_bic < 0:
                state["best_model"] = mid
        return deltas, notes

    def score_action(
        self,
        action: ToolObservation,
        candidates: Sequence[Candidate],
        state: dict[str, Any],
    ) -> EvidenceUpdate:
        early = self._check_non_empirical_shortcut(action)
        if early is not None:
            return early

        ok_exec, clean_result = unwrap_tool_execution(action)
        if not ok_exec:
            return EvidenceUpdate(
                "error", {}, "Non-zero exit code or execution traceback (Delta_ell = 0)"
            )
        if len(clean_result) > 64_000:
            clean_result = clean_result[:32_000] + "\n" + clean_result[-32_000:]
        if (
            self.sub_domain == "psychometrics"
            and not has_verified_statistical_execution(action)
        ):
            return EvidenceUpdate(
                "empirical",
                {},
                f"Shell/script step '{action.tool}' without verified statistical fit (Delta_ell = 0)",
                scale="zero_evidence",
                step_label=action.tool,
            )

        known_ids = {c.id for c in candidates}
        n_match = _SAMPLE_N_RE.search(clean_result)
        if n_match:
            state["sample_n"] = max(10, int(n_match.group(1)))
        sample_n = int(state.get("sample_n", 1000))

        null_bic_match = _NULL_BIC_RE.search(clean_result)
        if (
            self.sub_domain == "stargazer"
            and null_bic_match
            and state["best_bic"] is None
            and "0_planets" in known_ids
        ):
            nb = float(null_bic_match.group(1))
            state["best_bic"], state["best_model"] = nb, "0_planets"
            state["model_bics"]["0_planets"] = nb

        line_pairs = self._extract_line_scoped_bics(clean_result, known_ids, sample_n)
        if len(line_pairs) >= 2:
            deltas: dict[str, float] = {}
            notes: list[str] = []
            for p_mid, p_bic in line_pairs:
                self._apply_bic_pair(p_mid, p_bic, state, deltas, notes)
            return EvidenceUpdate(
                "empirical",
                deltas,
                "; ".join(notes) if notes else "Multi-model BIC table",
                scale="exact_formula" if deltas else "zero_evidence",
                step_label=f"BIC table ({len(line_pairs)})",
            )

        mid = self._model_id_from_text(clean_result, action.arguments, known_ids)
        boundary_pen, wall_hit = (0.0, False)
        if self.sub_domain == "stargazer" and mid:
            ecc_vals = [float(x) for x in _ECCENTRICITY_RE.findall(clean_result)]
            boundary_pen, wall_hit = _smooth_eccentricity_penalty(
                ecc_vals, wall=self.eccentricity_wall, max_penalty=self.boundary_penalty
            )

        bic_val = self._extract_single_bic(clean_result, action.tool, sample_n)
        if mid and bic_val is not None:
            state["model_bics"][mid] = bic_val

        delta_bic: float | None = None
        if bic_val is not None:
            if state["best_bic"] is None:
                if not wall_hit:
                    state["best_bic"], state["best_model"] = bic_val, mid
            else:
                delta_bic = bic_val - state["best_bic"]
        else:
            delta_match = _DELTA_BIC_RE.search(clean_result)
            if delta_match:
                delta_bic = float(delta_match.group(1))

        deltas, notes = (
            self._apply_single_model_update(
                mid, bic_val, delta_bic, boundary_pen, wall_hit, state
            )
            if mid
            else ({}, [])
        )
        return EvidenceUpdate(
            "empirical",
            deltas,
            "; ".join(notes)
            if notes
            else f"Empirical step '{action.tool}' (no comparative BIC drop)",
            scale="exact_formula" if deltas else "zero_evidence",
            step_label=mid or action.tool,
        )

    def resolve_answer(
        self,
        answer: str | None,
        candidates: Sequence[Candidate],
        state: Mapping[str, Any],
    ) -> tuple[
        tuple[str, ...], Literal["exact_candidate", "untested_bucket", "unresolved"]
    ]:
        del state
        if not answer or not answer.strip():
            return (), "unresolved"
        known = {c.id for c in candidates}
        mid = self._model_id_from_text(answer, {}, known)
        if mid and mid in known:
            return (mid,), "exact_candidate"
        return (), "unresolved"
