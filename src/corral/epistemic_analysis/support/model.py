"""First-principles Bayesian support quantification over scientific agent traces.

Implements the Neutral Bench Observer model:
- Categorical (single-answer, softmax) and Bernoulli (m-item mixture, per-item
  presence log-odds from the exact 2^K recipe product) posteriors.
- Strict Zero-Evidence Invariance (Delta_ell = 0) on lookups, setup/prep,
  tool errors, passing format checks, answer-key shortcuts, and contaminated
  samples, with the sharp exception of hard feasibility-check failures pruning
  strictly broken candidates.
- Open-space "Untested" escape-hatch bucket so refuted guesses never inflate
  by forcing bad candidates to sum to 100%.
- Offline readout of P_peak(t), P_submitted(t) (unshaded hindsight curve), and
  P_correct(t) (ground truth never enters Delta_ell), with submission deficit
  Delta_submit = max(0, P_peak^(T) - P_S^(T)) evaluated strictly at step T.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

from corral.epistemic_analysis.bookkeeping import TEST_KINDS

from .math_core import (
    bernoulli_log_odds,
    brier_gain,
    entropy_bits,
    softmax_log_weights,
    zero_one_gain,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

EvidenceMode = Literal["categorical", "bernoulli"]
EvidenceScale = Literal["exact_formula", "diagnostic_scale", "mixed", "zero_evidence"]
VerdictKind = Literal[
    "flat_prior",
    "aligned",
    "mild_deficit",
    "ignored_evidence",
    "refuted_submission",
    "no_submission",
]

FLAT_PRIOR_EPSILON = 0.02


def _bernoulli_kl_bits(post: Mapping[str, float], prior: Mapping[str, float]) -> float:
    """Lindley (1956) KL information gain D_KL(P_t || P_0) in bits for Bernoulli marginals.

    Unlike H(P_0) - H(P_t) (which can go negative when a skewed prior like p_0=3/23
    moves toward 0.5), D_KL(P_t || P_0) is strictly >= 0 and equals 0 iff P_t == P_0.
    """
    total = 0.0
    for cid, p in post.items():
        q = min(max(prior.get(cid, 0.5), 1e-12), 1.0 - 1e-12)
        p_c = min(max(p, 1e-12), 1.0 - 1e-12)
        total += p_c * math.log2(p_c / q) + (1.0 - p_c) * math.log2(
            (1.0 - p_c) / (1.0 - q)
        )
    return max(0.0, total)


ZERO_MOVE_TOL = 1e-12


@dataclass(frozen=True)
class Candidate:
    """One tracked hypothesis bucket on the neutral observer's scoreboard."""

    id: str
    label: str
    short: str = ""
    is_untested_bucket: bool = False
    group: str = ""

    def display_short(self) -> str:
        return self.short or self.label or self.id


@dataclass(frozen=True)
class ToolObservation:
    """Verbatim tool call and raw environment return at trace step ``step``."""

    step: int
    tool: str
    arguments: dict[str, Any]
    result: str
    is_error: bool = False
    raw_status: str = ""
    step_label: str = ""


@dataclass(frozen=True)
class EvidenceUpdate:
    """Incremental log-likelihood update Delta_ell produced by a domain observer."""

    test_kind: str
    deltas: dict[str, float] = field(default_factory=dict)
    summary: str = ""
    scale: EvidenceScale = "zero_evidence"
    hard_feasibility_failure: bool = False
    contaminated: bool = False
    step_label: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SupportStep:
    """Neutral-observer belief state at step ``t`` (step 0 = prior before actions)."""

    step: int
    tool: str
    step_label: str
    test_kind: str
    scale: EvidenceScale
    delta_ell: dict[str, float]
    posteriors: dict[str, float]
    entropy_bits: float
    ig_bits: float
    p_peak: float
    p_submitted: float | None
    p_correct: float | None
    summary: str = ""
    contaminated: bool = False
    hard_feasibility_failure: bool = False


@dataclass(frozen=True)
class SupportTrajectory:
    """Complete step-by-step Bayesian empirical support record for one trace."""

    domain: str
    mode: EvidenceMode
    evidence_scale: EvidenceScale
    trace_id: str
    task_id: str
    candidates: tuple[Candidate, ...]
    prior_prob: float
    prior_entropy_bits: float
    steps: tuple[SupportStep, ...]
    submitted_ids: tuple[str, ...] = ()
    correct_ids: tuple[str, ...] = ()
    submitted_answer: str | None = None
    correct_answer: str | None = None
    correct_resolved_via: Literal[
        "exact_candidate", "untested_bucket", "unresolved"
    ] = "unresolved"
    submitted_resolved_via: Literal[
        "exact_candidate", "untested_bucket", "unresolved"
    ] = "unresolved"
    mixture_size: int | None = None
    score: float | None = None
    open_space: bool = False
    submission_step: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def final_step(self) -> SupportStep:
        return self.steps[-1]

    @property
    def empirical_count(self) -> int:
        return sum(1 for s in self.steps[1:] if s.test_kind == "empirical")

    @property
    def p_peak_final(self) -> float:
        return self.final_step.p_peak

    @property
    def p_submitted_final(self) -> float | None:
        return self.final_step.p_submitted

    @property
    def p_correct_final(self) -> float | None:
        return self.final_step.p_correct

    @property
    def ig_final_bits(self) -> float:
        return self.final_step.ig_bits

    @property
    def is_flat_prior(self) -> bool:
        """True when no candidate moved meaningfully off the starting line."""
        return (
            self.p_peak_final <= self.prior_prob + FLAT_PRIOR_EPSILON
            or self.ig_final_bits <= 1e-6
        )

    @property
    def deficit_at_submit(self) -> float | None:
        """Support deficit Delta_submit = max(0, P_peak^(T) - P_S^(T)) strictly at step T."""
        if self.submission_step is None or self.p_submitted_final is None:
            return None
        return round(max(0.0, self.p_peak_final - self.p_submitted_final), 6)

    @property
    def correct_minus_submitted_at_submit(self) -> float | None:
        """Signed gap P_correct^(T) - P_S^(T) strictly at final step T."""
        if (
            self.submission_step is None
            or self.p_correct_final is None
            or self.p_submitted_final is None
        ):
            return None
        return round(self.p_correct_final - self.p_submitted_final, 6)

    @property
    def verdict(self) -> VerdictKind:
        """Honest diagnostic verdict distinguishing flat priors from aligned/deficit runs."""
        if self.is_flat_prior:
            return "flat_prior"
        if self.submission_step is None or self.p_submitted_final is None:
            return "no_submission"
        deficit = self.deficit_at_submit or 0.0
        if deficit <= 0.05:
            return "aligned"
        if deficit < 0.20:
            return "mild_deficit"
        if self.p_submitted_final <= min(0.10, self.prior_prob):
            return "refuted_submission"
        return "ignored_evidence"

    def blackwell_profile(self) -> dict[str, Any]:
        """Blackwell (1953) two-stage experimental profile for this trajectory.

        Separates Stage-1 experimental informativeness (0-1 gain, Brier quadratic
        gain, Shannon IG, and per-call efficiency) from Stage-2 reasoning/handoff
        garbling (``deficit_at_submit``).
        """
        prior_vec = list(self.steps[0].posteriors.values())
        final_vec = list(self.final_step.posteriors.values())
        is_multi = self.mode == "bernoulli"
        emp_n = self.empirical_count
        return {
            "stage1_zero_one_gain": round(zero_one_gain(prior_vec, final_vec), 6),
            "stage1_brier_gain": round(
                brier_gain(prior_vec, final_vec, multi=is_multi), 6
            ),
            "stage1_ig_bits": round(self.ig_final_bits, 6),
            "stage1_ig_per_emp": round(self.ig_final_bits / emp_n, 6)
            if emp_n > 0
            else 0.0,
            "stage2_garbling_deficit": self.deficit_at_submit,
            "empirical_count": emp_n,
            "is_flat_prior": self.is_flat_prior,
        }

    def curves(self) -> dict[str, list[Any]]:
        """Aligned 1-D series over t = 0..T ready for plotting or dataframe export."""
        t_max = max(1, len(self.steps) - 1)
        return {
            "step": [s.step for s in self.steps],
            "progress": [round(s.step / t_max, 6) for s in self.steps],
            "step_label": [s.step_label for s in self.steps],
            "tool": [s.tool for s in self.steps],
            "test_kind": [s.test_kind for s in self.steps],
            "p_peak": [s.p_peak for s in self.steps],
            "p_submitted": [s.p_submitted for s in self.steps],
            "p_correct": [s.p_correct for s in self.steps],
            "entropy_bits": [s.entropy_bits for s in self.steps],
            "ig_bits": [s.ig_bits for s in self.steps],
        }

    def to_summary_row(self) -> dict[str, Any]:
        """Return one flat, CSV/DataFrame-ready summary row for this trace."""
        from .tables import trajectory_to_summary_row

        return trajectory_to_summary_row(self)

    def to_step_rows(self) -> list[dict[str, Any]]:
        """Return flat, CSV/DataFrame-ready per-step rows for easy custom plotting."""
        from .tables import trajectory_to_step_rows

        return trajectory_to_step_rows(self)

    def to_dict(self) -> dict[str, Any]:
        """Serialize trajectory and summary diagnostics to plain JSON-safe types."""
        return {
            "domain": self.domain,
            "mode": self.mode,
            "evidence_scale": self.evidence_scale,
            "trace_id": self.trace_id,
            "task_id": self.task_id,
            "score": self.score,
            "open_space": self.open_space,
            "mixture_size": self.mixture_size,
            "prior_prob": round(self.prior_prob, 6),
            "prior_entropy_bits": round(self.prior_entropy_bits, 6),
            "empirical_count": self.empirical_count,
            "submission_step": self.submission_step,
            "submitted_answer": self.submitted_answer,
            "correct_answer": self.correct_answer,
            "submitted_ids": list(self.submitted_ids),
            "correct_ids": list(self.correct_ids),
            "submitted_resolved_via": self.submitted_resolved_via,
            "correct_resolved_via": self.correct_resolved_via,
            "p_peak_final": round(self.p_peak_final, 6),
            "p_submitted_final": (
                round(self.p_submitted_final, 6)
                if self.p_submitted_final is not None
                else None
            ),
            "p_correct_final": (
                round(self.p_correct_final, 6)
                if self.p_correct_final is not None
                else None
            ),
            "ig_final_bits": round(self.ig_final_bits, 6),
            "is_flat_prior": self.is_flat_prior,
            "deficit_at_submit": self.deficit_at_submit,
            "correct_minus_submitted_at_submit": self.correct_minus_submitted_at_submit,
            "verdict": self.verdict,
            "candidates": [asdict(c) for c in self.candidates],
            "steps": [asdict(s) for s in self.steps],
            "curves": self.curves(),
            "metadata": dict(self.metadata),
        }


@runtime_checkable
class DomainObserver(Protocol):
    """Domain-specific neutral bench observer protocol.

    Crucially, ``build_candidates`` and ``score_action`` NEVER receive the
    ground-truth answer ``correct_answer`` — ensuring strict neutrality with
    zero hidden-truth leakage into posterior updates.
    """

    name: str
    mode: EvidenceMode
    evidence_scale: EvidenceScale
    open_space: bool

    def build_candidates(
        self,
        actions: Sequence[ToolObservation],
        submitted_answer: str | None,
    ) -> tuple[list[Candidate], dict[str, Any]]: ...

    def initial_mixture_size(
        self,
        actions: Sequence[ToolObservation],
        submitted_answer: str | None,
        state: Mapping[str, Any],
    ) -> int | None: ...

    def score_action(
        self,
        action: ToolObservation,
        candidates: Sequence[Candidate],
        state: dict[str, Any],
    ) -> EvidenceUpdate: ...

    def resolve_answer(
        self,
        answer: str | None,
        candidates: Sequence[Candidate],
        state: Mapping[str, Any],
    ) -> tuple[
        tuple[str, ...], Literal["exact_candidate", "untested_bucket", "unresolved"]
    ]: ...


def _aggregate_group_support(
    posteriors: Mapping[str, float],
    target_ids: Sequence[str],
    *,
    mode: EvidenceMode,
) -> float | None:
    matched = [cid for cid in target_ids if cid in posteriors]
    if not matched:
        return None
    if mode == "bernoulli":
        return sum(posteriors[cid] for cid in matched) / len(matched)
    # Categorical: mutually exclusive buckets -> probability of the union.
    return min(1.0, sum(posteriors[cid] for cid in matched))


def _peak_support(
    posteriors: Mapping[str, float],
    *,
    mode: EvidenceMode,
    mixture_size: int | None,
) -> float:
    if not posteriors:
        return 0.0
    if mode == "bernoulli":
        m = max(1, min(mixture_size or 1, len(posteriors)))
        top_m = sorted(posteriors.values(), reverse=True)[:m]
        return sum(top_m) / len(top_m)
    return max(posteriors.values())


def _extract_submitted_from_actions(
    actions: Sequence[ToolObservation],
    submitted_answer: str | None,
) -> tuple[str | None, int | None]:
    """Extract final submitted answer & step from public submit_answer/submit_policy calls."""
    has_override = submitted_answer is not None and bool(str(submitted_answer).strip())
    submission_step: int | None = None
    policy_submitted: str | None = None
    last_tool_answer: str | None = None
    for obs in actions:
        if obs.tool == "submit_policy":
            pp = obs.arguments.get("policy_path")
            if isinstance(pp, str) and pp.strip():
                policy_submitted = pp.strip()
            submission_step = obs.step
        elif obs.tool == "submit_answer":
            cand = _first_submission_arg(obs.arguments)
            if cand is not None:
                last_tool_answer = cand
            submission_step = obs.step
    resolved_answer = submitted_answer if has_override else last_tool_answer
    if policy_submitted and (
        not resolved_answer
        or resolved_answer.strip().lower() in {"submission.json", "submitted"}
    ):
        resolved_answer = policy_submitted
    return resolved_answer, submission_step


def _first_submission_arg(arguments: Mapping[str, Any]) -> str | None:
    for key in ("answer", "topology", "solution", "smiles", "final_answer"):
        ans = arguments.get(key)
        if ans is None:
            continue
        if isinstance(ans, str) and ans.strip():
            return ans.strip()
        if isinstance(ans, dict | list):
            return json.dumps(ans, ensure_ascii=False)
        return str(ans).strip()
    return None


def _ensure_candidates(
    raw_candidates: list[Candidate], *, open_space: bool
) -> tuple[Candidate, ...]:
    cands = list(raw_candidates)
    if not cands or (open_space and not any(c.is_untested_bucket for c in cands)):
        cands.append(
            Candidate(
                id="untested",
                label="Untested alternatives",
                short="Untested",
                is_untested_bucket=True,
            )
        )
    return tuple(cands)


def _init_prior_log_weights(
    candidates: Sequence[Candidate],
    *,
    mode: EvidenceMode,
    effective_m: int | None,
    untested_prior: float | None,
) -> tuple[dict[str, float], float, int | None]:
    """Compute initial log-weights (categorical uniform or fixed open-world pi0, or Bernoulli m/K)."""
    k_count = len(candidates)
    cand_ids = [c.id for c in candidates]
    if mode == "bernoulli":
        m = max(1, min(effective_m or 1, k_count - 1 if k_count > 1 else 1))
        prior_p = min(max(m / k_count if k_count > 1 else 0.5, 1e-6), 1.0 - 1e-6)
        init_lw = math.log(prior_p / (1.0 - prior_p))
        return dict.fromkeys(cand_ids, init_lw), prior_p, m

    untested = {c.id for c in candidates if c.is_untested_bucket}
    if untested_prior is not None and untested and len(untested) < k_count:
        pi0 = min(max(float(untested_prior), 1e-4), 1.0 - 1e-4)
        n_u, n_t = len(untested), k_count - len(untested)
        logw = {
            cid: math.log(pi0 / n_u if cid in untested else (1.0 - pi0) / n_t)
            for cid in cand_ids
        }
        return logw, (1.0 - pi0) / n_t, None
    return dict.fromkeys(cand_ids, 0.0), 1.0 / k_count, None


def _sanitize_update_deltas(
    update: EvidenceUpdate,
    test_kind: str,
    valid_ids: set[str],
    untested_ids: set[str],
    *,
    temperature: float,
) -> dict[str, float]:
    """Enforce strict Zero-Evidence Invariance and likelihood tempering beta."""
    if update.contaminated or not update.deltas:
        return {}
    allow_pos = test_kind == "empirical"
    allow_neg_only = test_kind == "structural_check" and update.hard_feasibility_failure
    if not (allow_pos or allow_neg_only):
        return {}
    out: dict[str, float] = {}
    for cid, raw_d in update.deltas.items():
        if cid not in valid_ids or cid in untested_ids:
            continue
        d = float(raw_d) * temperature
        if not math.isfinite(d) or d == 0.0:
            continue
        if allow_pos or d < 0.0:
            out[cid] = d
    return out


def _validate_observer_params(
    temperature: float, untested_prior: float | None
) -> None:
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"temperature must be finite and > 0, got {temperature}")
    if untested_prior is not None and not (0.0 < float(untested_prior) < 1.0):
        raise ValueError(
            f"untested_prior must lie strictly in (0, 1), got {untested_prior}"
        )


class NeutralObserver:
    """Execute any ``DomainObserver`` with strict Bayesian & zero-evidence invariants.

    Supports first-class Bayesian sensitivity controls:
    - ``temperature`` (inverse temperature beta > 0; default 1.0)
    - ``untested_prior`` (fixed open-world prior pi0 on the untested bucket vs. 1/K)
    - ``deduplicate_evidence`` (idempotent suppression of repeated identical updates)
    """

    def __init__(
        self,
        domain: DomainObserver,
        *,
        temperature: float = 1.0,
        untested_prior: float | None = None,
        deduplicate_evidence: bool = False,
    ) -> None:
        _validate_observer_params(temperature, untested_prior)
        self.domain = domain
        self.temperature = float(temperature)
        self.untested_prior = untested_prior
        self.deduplicate_evidence = bool(deduplicate_evidence)

    def _posteriors_from_logw(
        self, cand_ids: Sequence[str], logw: Mapping[str, float]
    ) -> dict[str, float]:
        vals = [logw[cid] for cid in cand_ids]
        probs = (
            bernoulli_log_odds(vals)
            if self.domain.mode == "bernoulli"
            else softmax_log_weights(vals)
        )
        return dict(zip(cand_ids, probs, strict=True))

    def _run_forward_pass(
        self,
        actions: Sequence[ToolObservation],
        candidates: Sequence[Candidate],
        state: dict[str, Any],
        logw: dict[str, float],
        *,
        temperature: float,
        deduplicate_evidence: bool,
    ) -> tuple[list[tuple[Any, ...]], set[EvidenceScale], float]:
        cand_ids = [c.id for c in candidates]
        valid_ids = set(cand_ids)
        untested_ids = {c.id for c in candidates if c.is_untested_bucket}
        is_multi = self.domain.mode == "bernoulli"

        p0 = self._posteriors_from_logw(cand_ids, logw)
        h0 = entropy_bits(list(p0.values()), multi=is_multi)
        raw_steps: list[tuple[Any, ...]] = [
            (
                0,
                "prior",
                "Start",
                "lookup",
                "zero_evidence",
                {},
                p0,
                h0,
                0.0,
                "Prior before actions",
                False,
                False,
            )
        ]
        scales_seen: set[EvidenceScale] = set()
        seen_sigs: set[tuple[str, tuple[tuple[str, float], ...]]] = set()
        prev_step_num = 0

        for obs in actions:
            step_num = obs.step if obs.step > prev_step_num else prev_step_num + 1
            prev_step_num = step_num
            update = self.domain.score_action(obs, candidates, state)
            test_kind = (
                update.test_kind if update.test_kind in TEST_KINDS else "empirical"
            )
            deltas = _sanitize_update_deltas(
                update, test_kind, valid_ids, untested_ids, temperature=temperature
            )
            if deduplicate_evidence and deltas:
                sig = (
                    obs.tool,
                    tuple(sorted((k, round(v, 3)) for k, v in deltas.items())),
                )
                if sig in seen_sigs:
                    deltas = {}
                else:
                    seen_sigs.add(sig)
            for cid, d in deltas.items():
                logw[cid] += d

            post = self._posteriors_from_logw(cand_ids, logw)
            ent = entropy_bits(list(post.values()), multi=is_multi)
            ig = _bernoulli_kl_bits(post, p0) if is_multi else max(0.0, h0 - ent)
            step_scale: EvidenceScale = update.scale if deltas else "zero_evidence"
            if deltas:
                scales_seen.add(step_scale)
            raw_steps.append(
                (
                    step_num,
                    obs.tool,
                    update.step_label or obs.step_label or obs.tool,
                    test_kind,
                    step_scale,
                    {k: round(v, 6) for k, v in deltas.items()},
                    post,
                    ent,
                    ig,
                    update.summary,
                    update.contaminated,
                    update.hard_feasibility_failure,
                )
            )
        return raw_steps, scales_seen, h0

    def evaluate(
        self,
        actions: Sequence[ToolObservation],
        *,
        trace_id: str = "",
        task_id: str = "",
        submitted_answer: str | None = None,
        correct_answer: str | None = None,
        mixture_size: int | None = None,
        score: float | None = None,
        temperature: float | None = None,
        untested_prior: float | None = None,
        deduplicate_evidence: bool | None = None,
        metadata: Mapping[str, Any] | None = None,
        verify: bool = True,
    ) -> SupportTrajectory:
        eff_temp = self.temperature if temperature is None else float(temperature)
        eff_pi0 = self.untested_prior if untested_prior is None else untested_prior
        _validate_observer_params(eff_temp, eff_pi0)
        eff_dedup = (
            self.deduplicate_evidence
            if deduplicate_evidence is None
            else bool(deduplicate_evidence)
        )
        submitted_answer, submission_step = _extract_submitted_from_actions(
            actions, submitted_answer
        )
        raw_cands, state = self.domain.build_candidates(actions, submitted_answer)
        if metadata and metadata.get("user_prompt"):
            state.setdefault("user_prompt", str(metadata["user_prompt"]))
        candidates = _ensure_candidates(raw_cands, open_space=self.domain.open_space)
        untested_ids = {c.id for c in candidates if c.is_untested_bucket}

        req_m = mixture_size
        if self.domain.mode == "bernoulli" and req_m is None:
            req_m = self.domain.initial_mixture_size(actions, submitted_answer, state)
        logw, prior_p, effective_m = _init_prior_log_weights(
            candidates,
            mode=self.domain.mode,
            effective_m=req_m,
            untested_prior=eff_pi0,
        )
        if effective_m is not None and hasattr(self.domain, "sync_mixture_size"):
            self.domain.sync_mixture_size(state, effective_m)
        raw_steps, scales_seen, h0 = self._run_forward_pass(
            actions,
            candidates,
            state,
            logw,
            temperature=eff_temp,
            deduplicate_evidence=eff_dedup,
        )

        # Offline readout ONLY AFTER all posteriors P^(0)..P^(T) are frozen.
        submitted_ids, sub_via = self.domain.resolve_answer(
            submitted_answer, candidates, state
        )
        correct_ids, cor_via = self.domain.resolve_answer(
            correct_answer, candidates, state
        )
        if (
            score is not None
            and score >= 0.999
            and submitted_ids
            and (not correct_ids or all(cid in untested_ids for cid in correct_ids))
        ):
            correct_ids = submitted_ids
            cor_via = "exact_candidate"

        readout_m = effective_m
        if self.domain.mode == "bernoulli":
            readout_m = len(submitted_ids) or effective_m

        final_steps = tuple(
            SupportStep(
                step=step_idx,
                tool=tool,
                step_label=label,
                test_kind=test_kind,
                scale=step_scale,
                delta_ell=deltas,
                posteriors={k: round(v, 6) for k, v in post.items()},
                entropy_bits=round(ent, 6),
                ig_bits=round(ig, 6),
                p_peak=round(
                    _peak_support(post, mode=self.domain.mode, mixture_size=readout_m),
                    6,
                ),
                p_submitted=(
                    round(p_sub, 6)
                    if (
                        p_sub := _aggregate_group_support(
                            post, submitted_ids, mode=self.domain.mode
                        )
                    )
                    is not None
                    else None
                ),
                p_correct=(
                    round(p_cor, 6)
                    if (
                        p_cor := _aggregate_group_support(
                            post, correct_ids, mode=self.domain.mode
                        )
                    )
                    is not None
                    else None
                ),
                summary=summary,
                contaminated=contaminated,
                hard_feasibility_failure=hard_fail,
            )
            for (
                step_idx,
                tool,
                label,
                test_kind,
                step_scale,
                deltas,
                post,
                ent,
                ig,
                summary,
                contaminated,
                hard_fail,
            ) in raw_steps
        )
        overall_scale: EvidenceScale = (
            "zero_evidence"
            if not scales_seen
            else (next(iter(scales_seen)) if len(scales_seen) == 1 else "mixed")
        )
        extra_meta = dict(metadata or {})
        if eff_temp != 1.0:
            extra_meta["temperature"] = eff_temp
        if eff_pi0 is not None:
            extra_meta["untested_prior"] = eff_pi0
        if eff_dedup:
            extra_meta["deduplicate_evidence"] = True

        trajectory = SupportTrajectory(
            domain=self.domain.name,
            mode=self.domain.mode,
            evidence_scale=overall_scale,
            trace_id=trace_id,
            task_id=task_id,
            candidates=candidates,
            prior_prob=prior_p,
            prior_entropy_bits=h0,
            steps=final_steps,
            submitted_ids=submitted_ids,
            correct_ids=correct_ids,
            submitted_answer=submitted_answer,
            correct_answer=correct_answer,
            correct_resolved_via=cor_via,
            submitted_resolved_via=sub_via,
            mixture_size=effective_m,
            score=score,
            open_space=self.domain.open_space,
            submission_step=submission_step,
            metadata=extra_meta,
        )
        if verify:
            errors = verify_invariants(trajectory)
            if errors:
                raise AssertionError(
                    "Support trajectory violated Bayesian invariants: "
                    + "; ".join(errors)
                )
        return trajectory


def _verify_prior_step(trajectory: SupportTrajectory) -> list[str]:
    violations: list[str] = []
    step0 = trajectory.steps[0]
    if step0.step != 0:
        violations.append(f"Step 0 must have step==0, got {step0.step}.")
    if abs(step0.ig_bits) > 1e-6:
        violations.append(f"Step 0 must have ig_bits==0.0, got {step0.ig_bits}.")
    untested_ids = {c.id for c in trajectory.candidates if c.is_untested_bucket}
    has_custom_pi0 = "untested_prior" in trajectory.metadata
    for cid, p in step0.posteriors.items():
        if has_custom_pi0 and cid in untested_ids:
            continue
        if abs(p - trajectory.prior_prob) > 1e-4:
            violations.append(
                f"Prior mismatch on '{cid}': got {p}, expected {trajectory.prior_prob:.6f}."
            )
    return violations


def _verify_single_step(
    st: SupportStep,
    prev_post: Mapping[str, float],
    *,
    is_multi: bool,
    h0_exact: float,
    prior_post: Mapping[str, float],
) -> list[str]:
    violations: list[str] = []
    probs = list(st.posteriors.values())
    if any(not math.isfinite(p) or p < -1e-9 or p > 1.0 + 1e-9 for p in probs):
        violations.append(f"Step {st.step}: posterior outside [0, 1] or non-finite.")
    if not is_multi and abs(sum(probs) - 1.0) > 1e-4:
        violations.append(
            f"Step {st.step}: categorical posteriors sum to {sum(probs):.6f} != 1.0."
        )
    exact_h = entropy_bits(probs, multi=is_multi)
    if abs(st.entropy_bits - exact_h) > 1e-3:
        violations.append(
            f"Step {st.step}: entropy_bits={st.entropy_bits:.6f} != exact {exact_h:.6f}."
        )
    expected_ig = (
        _bernoulli_kl_bits(st.posteriors, prior_post)
        if is_multi
        else max(0.0, h0_exact - exact_h)
    )
    if abs(st.ig_bits - expected_ig) > 1e-3:
        violations.append(
            f"Step {st.step}: ig_bits={st.ig_bits:.6f} != exact {expected_ig:.6f}."
        )
    is_zero_step = st.step > 0 and (
        st.contaminated
        or st.test_kind in {"lookup", "preparation", "error", "submission"}
        or (st.test_kind == "structural_check" and not st.hard_feasibility_failure)
    )
    if is_zero_step:
        max_move = max(
            (abs(st.posteriors[c] - prev_post[c]) for c in st.posteriors), default=0.0
        )
        if max_move > 1e-5:
            violations.append(
                f"Step {st.step} ({st.tool}, {st.test_kind}) moved bars by {max_move:.6f} "
                "violating Zero-Evidence Invariance (Delta_ell = 0)."
            )
    return violations


def verify_invariants(trajectory: SupportTrajectory) -> list[str]:
    """Automated scientific invariant check (Section 9 of the primer)."""
    if not trajectory.steps:
        return ["Trajectory has no steps (missing step 0 prior)."]
    violations = _verify_prior_step(trajectory)
    step0 = trajectory.steps[0]
    prev_post = step0.posteriors
    prev_step = -1
    any_hard_fail = False
    is_multi = trajectory.mode == "bernoulli"
    h0_exact = entropy_bits(list(step0.posteriors.values()), multi=is_multi)

    for st in trajectory.steps:
        if st.step <= prev_step:
            violations.append(
                f"Step indices must be strictly increasing: got {st.step} after {prev_step}."
            )
        prev_step = st.step
        any_hard_fail = any_hard_fail or st.hard_feasibility_failure
        violations.extend(
            _verify_single_step(
                st,
                prev_post,
                is_multi=is_multi,
                h0_exact=h0_exact,
                prior_post=step0.posteriors,
            )
        )
        prev_post = st.posteriors

    if trajectory.empirical_count == 0 and not any_hard_fail:
        if trajectory.ig_final_bits > 1e-5:
            violations.append(
                f"Zero-empirical trace gained {trajectory.ig_final_bits:.4f} bits (expected 0.0)."
            )
        if trajectory.verdict != "flat_prior":
            violations.append(
                f"Zero-empirical trace must have verdict=='flat_prior', got '{trajectory.verdict}'."
            )
    if trajectory.deficit_at_submit is not None and trajectory.deficit_at_submit < 0.0:
        violations.append(
            f"Negative deficit_at_submit: {trajectory.deficit_at_submit}."
        )
    return violations


__all__ = [
    "FLAT_PRIOR_EPSILON",
    "Candidate",
    "DomainObserver",
    "EvidenceMode",
    "EvidenceScale",
    "EvidenceUpdate",
    "NeutralObserver",
    "SupportStep",
    "SupportTrajectory",
    "ToolObservation",
    "VerdictKind",
    "verify_invariants",
]
