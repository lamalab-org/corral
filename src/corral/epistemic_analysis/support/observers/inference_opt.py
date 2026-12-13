"""Exact conjugate Beta-Binomial observer for ``tasks/inference_opt``."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, Literal

from corral.epistemic_analysis.bookkeeping import classify_tool_action
from corral.epistemic_analysis.support.math_core import (
    beta_binomial_log_bf,
    inference_opt_log_bf,
)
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


class InferenceOptObserver:
    """Exact conjugate Beta-Binomial observer for ``tasks/inference_opt``.

    Defaults to ``scoring="beta_binomial"`` (exact marginal Bayes factor integrating
    out ``p ~ Beta(1, 1)`` for finite-sample Occam shrinkage); set
    ``scoring="plugin_llr"`` for legacy plug-in binomial LLR.
    """

    name = "inference_opt"
    mode: EvidenceMode = "categorical"
    evidence_scale: EvidenceScale = "exact_formula"
    open_space = True

    def __init__(
        self,
        *,
        cap: float = 5.0,
        default_n_items: int = 30,
        scoring: Literal["beta_binomial", "plugin_llr"] = "beta_binomial",
    ) -> None:
        self.cap = float(cap)
        self.default_n_items = max(1, int(default_n_items))
        self.scoring = scoring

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
        return path or "policy"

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
            if tool not in {"evaluate_candidate", "submit_policy"}:
                continue
            parsed = try_parse_json(obs.result)
            raw_path = str(
                obs.arguments.get("policy_path")
                or (parsed.get("policy_dir") if isinstance(parsed, dict) else "")
                or "policy"
            ).strip()
            if tool == "evaluate_candidate" or raw_path not in latest_by_path:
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

    def _score_eval(
        self, action: ToolObservation, state: dict[str, Any]
    ) -> EvidenceUpdate:
        parsed = try_parse_json(action.result)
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

        scorer = (
            beta_binomial_log_bf
            if self.scoring == "beta_binomial"
            else inference_opt_log_bf
        )
        n_items = int(parsed.get("n_items") or self.default_n_items)
        model_llrs: list[float] = []
        model_deltas: list[float] = []
        crashed = False
        for mres in results.values():
            if not isinstance(mres, dict):
                continue
            raw_n_sub = mres.get("n_submitted")
            n_sub = n_items if raw_n_sub is None else int(raw_n_sub)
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
            model_llrs.append(scorer(acc, base, max(1, n_sub), cap=self.cap))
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
            state["best_delta"], state["best_cid"] = worst_delta, cid

        deltas = {cid: step_delta} if abs(step_delta) > 1e-12 else {}
        return EvidenceUpdate(
            "empirical",
            deltas,
            f"evaluate_candidate({key}): delta={worst_delta:+.3f} -> LLR={worst_llr:+.2f} nats",
            scale="exact_formula" if deltas else "zero_evidence",
            step_label=key[:16],
        )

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
        if action.is_error or is_answer_key_shortcut(action):
            return EvidenceUpdate("error", {}, "Tool error or shortcut (Delta_ell = 0)")
        if tool in _INF_OPT_ZERO_TOOLS:
            kind = "structural_check" if tool == "dry_run_policy" else "lookup"
            return EvidenceUpdate(
                kind,
                {},
                f"{action.tool} collects no train-set accuracy (Delta_ell = 0)",
            )
        if tool == "evaluate_candidate":
            return self._score_eval(action, state)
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
