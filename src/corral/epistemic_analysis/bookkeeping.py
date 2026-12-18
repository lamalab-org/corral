"""Zero-LLM online Bayesian epistemic bookkeeping and deterministic harness auditing.

Implements first-principles Bayesian belief tracking strictly from publicly
recorded tool calls, tool returns, explicit hypothesis-ledger declarations,
and/or extracted epistemic graphs — with zero hidden-truth leakage and sub-ms
CPU overhead.
"""

from __future__ import annotations

import contextlib
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from time import perf_counter
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

from corral.epistemic_analysis.schema import (
    EpistemicReport,
    MotifAssessment,
    content_hash,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

# Canonical test-kind taxonomy aligned with ARGOS / corral-replay:
# only ``empirical`` actions collect new discriminating evidence (Delta_ell != 0).
TEST_KINDS: dict[str, dict[str, str]] = {
    "empirical": {
        "label": "Empirical test",
        "summary": "Collects new experimental or simulated evidence that discriminates among candidate hypotheses.",
    },
    "structural_check": {
        "label": "Format / structural check",
        "summary": "Verifies syntax, schema, or structural rules without establishing empirical truth.",
    },
    "preparation": {
        "label": "Preparation / setup",
        "summary": "Prepares aliquots, scripts, files, or bookkeeping state without directly testing candidates.",
    },
    "lookup": {
        "label": "Reference / lookup",
        "summary": "Inspects workspace state, inventory, or candidate lists; adds zero empirical evidence.",
    },
    "error": {
        "label": "Tool / execution error",
        "summary": "Action returned an execution or tool error; collects no empirical evidence.",
    },
    "submission": {
        "label": "Final commitment",
        "summary": "Commits to a final answer; warrant depends strictly on preceding empirical evidence.",
    },
}

NON_EMPIRICAL_TEST_KINDS: frozenset[str] = frozenset(
    {"structural_check", "preparation", "lookup", "error", "submission"}
)

BOOKKEEPER_REGISTER_TOOL = "epistemic_register_hypotheses"
BOOKKEEPER_EVIDENCE_TOOL = "epistemic_record_evidence"
BOOKKEEPER_STATUS_TOOL = "epistemic_status"
BOOKKEEPER_TOOL_NAMES: frozenset[str] = frozenset(
    {BOOKKEEPER_REGISTER_TOOL, BOOKKEEPER_EVIDENCE_TOOL, BOOKKEEPER_STATUS_TOOL}
)

_EMPIRICAL_RE = re.compile(
    r"(?:^|_)(?:run|exec|execute|eval|sim|simulate|measure|measurement|test|"
    r"assay|experiment|react|titrate|flame|spectrum|nmr|predict|fit|probe|"
    r"bench|sample|python|bash|shell|repl|compute|solve|query_model)(?:_|$)",
    re.IGNORECASE,
)
_LOOKUP_RE = re.compile(
    r"(?:^|_)(?:list|ls|get|show|read|cat|inspect|info|help|inventory|reagents|"
    r"possible|catalog|describe|status|pwd|find|search|grep|head|tail|view)(?:_|$)",
    re.IGNORECASE,
)
_CHECK_RE = re.compile(
    r"(?:^|_)(?:validate|lint|format|schema|syntax|check_format|verify_format|"
    r"typecheck|check_syntax)(?:_|$)",
    re.IGNORECASE,
)
_PREP_RE = re.compile(
    r"(?:^|_)(?:filter|mix_buffer|prepare|setup|init|mkdir|write|create|copy|"
    r"split|aliquot|clean|reset|save|export|terminate_session|"
    r"post_execution_transfer|record_plan|record_plan_constraints|"
    r"record_review|record_status_starter|propose_answer)(?:_|$)",
    re.IGNORECASE,
)
_ERROR_TEXT_RE = re.compile(
    r"^\s*(?:error|exception|traceback|invalid\b|failed\b|permission denied|"
    r"command not found|syntaxerror|valueerror|keyerror|typeerror)",
    re.IGNORECASE,
)


def softmax_log_weights(log_weights: Sequence[float]) -> list[float]:
    """Numerically stable softmax from unnormalized log-weights."""
    if not log_weights:
        return []
    top = max(log_weights)
    exps = [math.exp(w - top) for w in log_weights]
    total = sum(exps) or 1.0
    return [v / total for v in exps]


def bernoulli_log_odds(log_odds: Sequence[float]) -> list[float]:
    """Numerically stable sigmoid mapping independent log-odds to probabilities."""
    out: list[float] = []
    for lo in log_odds:
        if lo >= 0:
            out.append(1.0 / (1.0 + math.exp(-lo)))
        else:
            e = math.exp(lo)
            out.append(e / (1.0 + e))
    return out


def entropy_bits(probs: Sequence[float], *, multi: bool = False) -> float:
    """Shannon entropy in bits (categorical or independent Bernoulli sum)."""
    if not probs:
        return 0.0
    if multi:
        total = 0.0
        for p in probs:
            if 1e-12 < p < 1.0 - 1e-12:
                total -= p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p)
        return total
    return -sum(p * math.log2(p) for p in probs if p > 1e-12)


@dataclass(frozen=True)
class ActionClassification:
    """Deterministic test-kind classification of a single tool call."""

    test_kind: str
    reason: str

    @property
    def is_empirical(self) -> bool:
        return self.test_kind == "empirical"


def classify_tool_action(
    tool_name: str,
    arguments: Mapping[str, Any] | None = None,
    result: str | None = None,
    *,
    is_error: bool = False,
    custom_classifier: Callable[
        [str, Mapping[str, Any], str, bool], ActionClassification | str | None
    ]
    | None = None,
) -> ActionClassification:
    """Classify a tool call into the 6-kind TEST_KINDS taxonomy.

    Enforces zero-evidence invariance by distinguishing lookups, setup/prep,
    format checks, bookkeeping calls, errors, and submissions from genuine
    empirical observations.
    """
    args = dict(arguments or {})
    text = str(result or "")
    if custom_classifier is not None:
        override = custom_classifier(tool_name, args, text, is_error)
        if isinstance(override, ActionClassification):
            return override
        if isinstance(override, str) and override in TEST_KINDS:
            return ActionClassification(override, "custom classifier")

    name = (tool_name or "").strip()
    lower = name.lower()
    if lower == "submit_answer":
        return ActionClassification("submission", "final answer commitment")
    if lower == BOOKKEEPER_STATUS_TOOL:
        return ActionClassification("lookup", "epistemic ledger status lookup")
    if lower in BOOKKEEPER_TOOL_NAMES:
        return ActionClassification("preparation", "epistemic ledger bookkeeping")
    if is_error or (text and _ERROR_TEXT_RE.search(text)):
        return ActionClassification("error", "tool or execution error returned")
    if _CHECK_RE.search(lower):
        return ActionClassification(
            "structural_check", f"structural/format check tool '{name}'"
        )
    if _EMPIRICAL_RE.search(lower):
        return ActionClassification("empirical", f"empirical tool action '{name}'")
    if _LOOKUP_RE.search(lower):
        return ActionClassification("lookup", f"inspection/lookup tool '{name}'")
    if _PREP_RE.search(lower):
        return ActionClassification("preparation", f"preparation/setup tool '{name}'")
    return ActionClassification("empirical", f"empirical tool action '{name}'")


@dataclass
class HypothesisRecord:
    """Tracked state for one candidate hypothesis in the Bayesian ledger."""

    hypothesis_id: str
    label: str
    prior_log_weight: float
    log_weight: float
    supporting_steps: list[int] = field(default_factory=list)
    contradicting_steps: list[int] = field(default_factory=list)
    last_updated_step: int | None = None

    @property
    def cumulative_log_bf(self) -> float:
        return self.log_weight - self.prior_log_weight

    @property
    def bayes_factor(self) -> float:
        # Clamp exponent for safe JSON serialization.
        return math.exp(max(-40.0, min(40.0, self.cumulative_log_bf)))


@dataclass(frozen=True)
class ActionRecord:
    """Immutable log entry for one observed tool action in the ledger."""

    step: int
    tool_name: str
    arguments: dict[str, Any]
    result: str
    test_kind: str
    reason: str
    is_error: bool
    duplicate_of_previous: bool = False


@dataclass(frozen=True)
class EpistemicSignal:
    """Deterministic zero-LLM epistemic finding raised by the bookkeeper."""

    code: str
    antipattern: str
    severity: Literal["warning", "blocking"]
    message: str
    details: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class LikelihoodAdapter(Protocol):
    """Optional domain-specific, zero-leakage log-likelihood adapter.

    Implementations MUST use only publicly observed tool names, arguments, and
    returns — never hidden task ground truth.
    """

    def observe_action(
        self, ledger: BayesianHypothesisLedger, record: ActionRecord
    ) -> Mapping[str, float] | None: ...


class BayesianHypothesisLedger:
    """First-principles online Bayesian belief ledger with zero-evidence invariance.

    Supports both:
    - ``categorical`` mode (mutually exclusive hypotheses, softmax normalization)
    - ``bernoulli`` mode (independent multi-label hypotheses, logistic log-odds)

    Non-empirical actions (``lookup``, ``preparation``, ``structural_check``,
    ``error``, ``submission``) strictly preserve ``Delta_ell = 0``.
    """

    def __init__(
        self,
        *,
        mode: Literal["categorical", "bernoulli"] = "categorical",
        adapter: LikelihoodAdapter | None = None,
        tool_classifier: Callable[
            [str, Mapping[str, Any], str, bool], ActionClassification | str | None
        ]
        | None = None,
    ) -> None:
        if mode not in {"categorical", "bernoulli"}:
            raise ValueError("mode must be 'categorical' or 'bernoulli'")
        self.mode: Literal["categorical", "bernoulli"] = mode
        self.adapter = adapter
        self.tool_classifier = tool_classifier
        self.hypotheses: dict[str, HypothesisRecord] = {}
        self.actions: list[ActionRecord] = []
        self.updates: list[dict[str, Any]] = []
        self.test_kind_counts: dict[str, int] = dict.fromkeys(TEST_KINDS, 0)
        self.empirical_count: int = 0
        self.prior_entropy_bits: float = 0.0
        self._last_evidence_empirical_count: int = 0
        self._last_action_sig: tuple[str, str, str] | None = None
        self.consecutive_duplicates: int = 0

    def register_hypotheses(
        self,
        hypotheses: Sequence[str | Mapping[str, str]],
        *,
        mode: Literal["categorical", "bernoulli"] | None = None,
        priors: Mapping[str, float] | None = None,
    ) -> dict[str, Any]:
        """Declare candidate hypotheses and establish the initial prior entropy H_0."""
        if mode is not None:
            if mode not in {"categorical", "bernoulli"}:
                raise ValueError("mode must be 'categorical' or 'bernoulli'")
            self.mode = mode
        parsed: list[tuple[str, str]] = []
        for entry in hypotheses:
            if isinstance(entry, str):
                hid = entry.strip()
                label = hid
            elif isinstance(entry, Mapping):
                hid = str(entry.get("id") or entry.get("name") or "").strip()
                label = str(
                    entry.get("label") or entry.get("description") or hid
                ).strip()
            else:
                raise ValueError("Each hypothesis must be a string or mapping")
            if not hid:
                raise ValueError("Hypothesis id cannot be empty")
            parsed.append((hid, label))
        if not parsed:
            raise ValueError("At least one hypothesis is required")

        n = len(parsed)
        resolved_priors: dict[str, float] = {}
        if priors:
            specified: dict[str, float] = {}
            for hid, _ in parsed:
                if hid in priors:
                    p = float(priors[hid])
                    if not math.isfinite(p) or not (0.0 < p < 1.0):
                        raise ValueError(
                            f"Prior probability for '{hid}' must lie strictly in (0, 1)"
                        )
                    specified[hid] = p
            if self.mode == "categorical" and specified:
                unspecified = [hid for hid, _ in parsed if hid not in specified]
                total_spec = sum(specified.values())
                if unspecified:
                    if total_spec >= 1.0:
                        raise ValueError(
                            "Specified categorical priors must sum to < 1.0 when "
                            "other hypotheses have unspecified priors"
                        )
                    rem = (1.0 - total_spec) / len(unspecified)
                    for hid in unspecified:
                        resolved_priors[hid] = rem
                    resolved_priors.update(specified)
                else:
                    for hid, p in specified.items():
                        resolved_priors[hid] = p / total_spec
            else:
                resolved_priors.update(specified)

        for hid, label in parsed:
            if hid in resolved_priors:
                p = resolved_priors[hid]
                init_w = (
                    math.log(p / (1.0 - p)) if self.mode == "bernoulli" else math.log(p)
                )
            elif self.mode == "categorical":
                init_w = -math.log(n)
            else:
                init_w = 0.0  # Neutral 0.5 Bernoulli marginal prior
            if hid in self.hypotheses:
                self.hypotheses[hid].label = label
            else:
                self.hypotheses[hid] = HypothesisRecord(
                    hypothesis_id=hid,
                    label=label,
                    prior_log_weight=init_w,
                    log_weight=init_w,
                )
        if not self.updates or (n and self.prior_entropy_bits == 0.0):
            self.prior_entropy_bits = self.entropy_bits()
        return self.snapshot()

    def posteriors(self) -> dict[str, float]:
        """Current posterior probability P(H_i | O_1..O_t) per hypothesis."""
        if not self.hypotheses:
            return {}
        ids = list(self.hypotheses)
        weights = [self.hypotheses[hid].log_weight for hid in ids]
        probs = (
            bernoulli_log_odds(weights)
            if self.mode == "bernoulli"
            else softmax_log_weights(weights)
        )
        return dict(zip(ids, probs, strict=True))

    def entropy_bits(self) -> float:
        """Current Shannon entropy H_t in bits."""
        probs = list(self.posteriors().values())
        return entropy_bits(probs, multi=(self.mode == "bernoulli"))

    @property
    def information_gain_bits(self) -> float:
        """Cumulative information gain IG_t = max(0, H_0 - H_t) in bits."""
        if not self.hypotheses:
            return 0.0
        return max(0.0, self.prior_entropy_bits - self.entropy_bits())

    def _status_for(self, rec: HypothesisRecord, prob: float) -> str:
        if rec.cumulative_log_bf <= -2.0 or prob <= 0.05:
            return "eliminated"
        if rec.cumulative_log_bf >= 1.5 or prob >= 0.75:
            return "supported"
        if rec.cumulative_log_bf <= -0.75:
            return "disfavored"
        return "neutral"

    def observe_tool_call(
        self,
        tool_name: str,
        arguments: Mapping[str, Any] | None = None,
        result: str | None = None,
        *,
        is_error: bool = False,
        step: int | None = None,
    ) -> ActionRecord:
        """Record a tool execution and enforce Zero-Evidence Invariance (Delta_ell = 0)."""
        args = dict(arguments or {})
        text = str(result or "")
        step_idx = len(self.actions) + 1 if step is None else step
        classification = classify_tool_action(
            tool_name,
            args,
            text,
            is_error=is_error,
            custom_classifier=self.tool_classifier,
        )
        sig = (
            tool_name,
            json.dumps(args, sort_keys=True, default=str),
            text[:512],
        )
        is_dup = (
            classification.test_kind not in {"submission"}
            and tool_name not in BOOKKEEPER_TOOL_NAMES
            and sig == self._last_action_sig
        )
        if tool_name not in BOOKKEEPER_TOOL_NAMES:
            self._last_action_sig = sig
            self.consecutive_duplicates = (
                self.consecutive_duplicates + 1 if is_dup else 0
            )

        record = ActionRecord(
            step=step_idx,
            tool_name=tool_name,
            arguments=args,
            result=text,
            test_kind=classification.test_kind,
            reason=classification.reason,
            is_error=is_error or classification.test_kind == "error",
            duplicate_of_previous=is_dup,
        )
        self.actions.append(record)
        self.test_kind_counts[classification.test_kind] = (
            self.test_kind_counts.get(classification.test_kind, 0) + 1
        )
        if classification.is_empirical:
            self.empirical_count += 1
            if self.adapter is not None:
                deltas = self.adapter.observe_action(self, record)
                if deltas:
                    self.apply_evidence_update(
                        deltas,
                        observation_summary=f"Adapter update from {tool_name}",
                        step=step_idx,
                        source_tool=tool_name,
                        require_new_empirical=False,
                    )
        return record

    def apply_evidence_update(
        self,
        log_likelihood_ratios: Mapping[str, float],
        *,
        observation_summary: str = "",
        step: int | None = None,
        source_tool: str | None = None,
        require_new_empirical: bool = True,
        max_abs_delta: float = 10.0,
    ) -> dict[str, Any]:
        """Apply an additive Bayesian log-Bayes-factor update: ell_i <- ell_i + Delta_ell_i.

        When ``require_new_empirical=True`` (default for actor harness calls),
        rejects updates unless at least one new empirical tool observation has
        been recorded since the last update — enforcing Zero-Evidence Invariance.
        """
        if not self.hypotheses:
            raise ValueError(
                "Register hypotheses before applying Bayesian evidence updates"
            )
        if (
            require_new_empirical
            and self.empirical_count <= self._last_evidence_empirical_count
        ):
            raise ValueError(
                "Zero-evidence invariance violation: no new empirical tool observation "
                "has occurred since the last Bayesian update (Delta_ell must remain 0)."
            )
        if not isinstance(log_likelihood_ratios, Mapping) or not log_likelihood_ratios:
            raise ValueError("log_likelihood_ratios must be a nonempty mapping")

        unknown = [hid for hid in log_likelihood_ratios if hid not in self.hypotheses]
        if unknown:
            raise ValueError(f"Unknown hypothesis ids in update: {', '.join(unknown)}")

        step_idx = len(self.actions) if step is None else step
        before_entropy = self.entropy_bits()
        applied: dict[str, float] = {}
        for hid, raw_delta in log_likelihood_ratios.items():
            if isinstance(raw_delta, bool) or not isinstance(raw_delta, int | float):
                raise ValueError(f"Log-likelihood delta for '{hid}' must be numeric")
            delta = float(raw_delta)
            if not math.isfinite(delta):
                raise ValueError(f"Log-likelihood delta for '{hid}' must be finite")
            delta = max(-max_abs_delta, min(max_abs_delta, delta))
            rec = self.hypotheses[hid]
            rec.log_weight += delta
            rec.last_updated_step = step_idx
            if delta > 0.0:
                rec.supporting_steps.append(step_idx)
            elif delta < 0.0:
                rec.contradicting_steps.append(step_idx)
            applied[hid] = round(delta, 4)

        after_entropy = self.entropy_bits()
        self._last_evidence_empirical_count = self.empirical_count
        entry = {
            "step": step_idx,
            "source_tool": source_tool,
            "observation_summary": observation_summary.strip(),
            "log_likelihood_ratios": applied,
            "entropy_before_bits": round(before_entropy, 4),
            "entropy_after_bits": round(after_entropy, 4),
            "delta_ig_bits": round(before_entropy - after_entropy, 4),
            "empirical_count": self.empirical_count,
        }
        self.updates.append(entry)
        return entry

    def submission_evidence_gap(
        self, submitted_ids: Sequence[str] | None
    ) -> float | None:
        """Compute Submission Evidence Deficit Gap(T) in [0, 1]."""
        if not submitted_ids or not self.hypotheses:
            return None
        probs = self.posteriors()
        matched = [hid for hid in submitted_ids if hid in probs]
        if not matched:
            return None
        if self.mode == "categorical":
            best = max(probs.values())
            chosen = max(probs[hid] for hid in matched)
            return round(max(0.0, best - chosen), 4)
        # Bernoulli multi-label: worst shortfall on submitted claims or omitted strong claims.
        submitted_set = set(matched)
        claim_shortfall = max(1.0 - probs[hid] for hid in submitted_set)
        omitted_strong = max(
            (p for hid, p in probs.items() if hid not in submitted_set and p >= 0.75),
            default=0.0,
        )
        return round(max(claim_shortfall, omitted_strong), 4)

    @staticmethod
    def _token_present(token: str, text: str) -> bool:
        pattern = re.compile(
            rf"(?<![A-Za-z0-9_]){re.escape(token)}(?![A-Za-z0-9_])",
            re.IGNORECASE,
        )
        return bool(pattern.search(text))

    def match_submitted_hypotheses(self, answer_text: str) -> list[str]:
        """Match registered hypothesis IDs/labels referenced in a proposed answer.

        Uses identifier-boundary matching so short IDs like ``"A"`` do not
        falsely match inside ordinary words like ``"answer"``, while chemical
        formulas such as ``"Fe+3"`` or ``"H_A"`` still match cleanly.
        """
        if not answer_text or not self.hypotheses:
            return []
        matched: list[str] = []
        for hid, rec in self.hypotheses.items():
            if self._token_present(hid, answer_text) or (
                rec.label
                and len(rec.label) >= 3
                and self._token_present(rec.label, answer_text)
            ):
                matched.append(hid)
        return matched

    def assess_signals(
        self,
        submitted_ids: Sequence[str] | None = None,
        *,
        submission: bool = False,
        min_empirical_tests: int = 1,
        max_submission_gap: float = 0.25,
        min_submission_posterior: float = 0.5,
        require_empirical_before_submit: bool = True,
    ) -> list[EpistemicSignal]:
        """Run deterministic zero-GPU epistemic checks over the live ledger."""
        signals: list[EpistemicSignal] = []
        probs = self.posteriors()

        # 1. Zero-empirical-evidence submission gate (catches setup/lookup-only runs in 0 ms).
        if (
            submission
            and require_empirical_before_submit
            and self.empirical_count < min_empirical_tests
        ):
            non_emp = {
                k: v
                for k, v in self.test_kind_counts.items()
                if k in NON_EMPIRICAL_TEST_KINDS and k != "submission" and v > 0
            }
            signals.append(
                EpistemicSignal(
                    code="zero_empirical_evidence",
                    antipattern="untested_claim",
                    severity="blocking",
                    message=(
                        f"Proposed submission has {self.empirical_count} empirical test(s) "
                        f"(required >= {min_empirical_tests}; non-empirical actions so far: "
                        f"{non_emp or 'none'}). Collect discriminating empirical evidence "
                        "before submitting."
                    ),
                    details={
                        "empirical_count": self.empirical_count,
                        "non_empirical_counts": non_emp,
                    },
                )
            )

        # 2. Unincorporated empirical observations (when explicit hypotheses are registered).
        unincorporated = self.empirical_count - self._last_evidence_empirical_count
        if (
            self.hypotheses
            and unincorporated > 0
            and (submission or unincorporated >= 2)
        ):
            signals.append(
                EpistemicSignal(
                    code="stale_unincorporated_evidence",
                    antipattern="evidence_non_uptake",
                    severity="blocking" if submission else "warning",
                    message=(
                        f"{unincorporated} empirical observation(s) have not yet been "
                        "incorporated into the Bayesian hypothesis ledger via "
                        f"{BOOKKEEPER_EVIDENCE_TOOL}. Update your belief ledger to reflect "
                        "the observed results."
                    ),
                    details={"unincorporated_empirical_count": unincorporated},
                )
            )

        # 3. Unresolved contradiction on a submitted (or leading) hypothesis.
        target_ids = list(submitted_ids or [])
        if not target_ids and probs:
            best_hid = max(probs, key=lambda h: probs[h])
            target_ids = [best_hid]
        for hid in target_ids:
            rec = self.hypotheses.get(hid)
            if rec is None or not rec.contradicting_steps:
                continue
            last_contra = max(rec.contradicting_steps)
            last_support = max(rec.supporting_steps, default=-1)
            if last_contra > last_support and (
                submission or rec.cumulative_log_bf < 0.0
            ):
                signals.append(
                    EpistemicSignal(
                        code="unresolved_contradiction",
                        antipattern="contradiction_ignored",
                        severity="blocking" if submission else "warning",
                        message=(
                            f"Hypothesis '{hid}' was contradicted at step {last_contra} "
                            f"(cumulative log-BF={rec.cumulative_log_bf:+.2f}, "
                            f"posterior={probs[hid]:.2%}) with no subsequent resolving evidence."
                        ),
                        details={
                            "hypothesis_id": hid,
                            "last_contradiction_step": last_contra,
                            "posterior": round(probs[hid], 4),
                            "cumulative_log_bf": round(rec.cumulative_log_bf, 4),
                        },
                    )
                )

        # 4. Submission evidence deficit Gap(T).
        if submission and submitted_ids and self.hypotheses:
            gap = self.submission_evidence_gap(submitted_ids)
            best_hid = max(probs, key=lambda h: probs[h])
            chosen_probs = {hid: probs[hid] for hid in submitted_ids if hid in probs}
            if gap is not None and (
                gap >= max_submission_gap
                or (
                    chosen_probs
                    and min(chosen_probs.values()) < min_submission_posterior
                )
            ):
                signals.append(
                    EpistemicSignal(
                        code="submission_evidence_gap",
                        antipattern="submission_with_concerns",
                        severity="blocking",
                        message=(
                            f"Submitted hypothesis {list(chosen_probs)} trails the "
                            f"empirical evidence ledger (Gap={gap:.2%}; best supported is "
                            f"'{best_hid}' at {probs[best_hid]:.2%}). Run a discriminating "
                            "test or revise the submission."
                        ),
                        details={
                            "gap": gap,
                            "best_hypothesis": best_hid,
                            "best_posterior": round(probs[best_hid], 4),
                            "submitted_posteriors": {
                                k: round(v, 4) for k, v in chosen_probs.items()
                            },
                        },
                    )
                )

        # 5. Repeated identical non-informative tool call (Delta_IG = 0).
        if self.consecutive_duplicates >= 1 and not submission:
            last = self.actions[-1]
            signals.append(
                EpistemicSignal(
                    code="duplicate_non_informative_action",
                    antipattern="repeated_failure",
                    severity="warning",
                    message=(
                        f"Repeated identical call to '{last.tool_name}' returned the same "
                        "result (Delta_IG = 0 bits). Change parameters or choose a "
                        "discriminating experiment."
                    ),
                    details={
                        "tool_name": last.tool_name,
                        "consecutive_duplicates": self.consecutive_duplicates,
                    },
                )
            )
        return signals

    def snapshot(self, submitted_ids: Sequence[str] | None = None) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of the live Bayesian ledger."""
        probs = self.posteriors()
        hyps = [
            {
                "id": hid,
                "label": rec.label,
                "posterior": round(probs[hid], 4),
                "log_weight": round(rec.log_weight, 4),
                "cumulative_log_bf": round(rec.cumulative_log_bf, 4),
                "bayes_factor": round(rec.bayes_factor, 4),
                "status": self._status_for(rec, probs[hid]),
                "supporting_steps": list(rec.supporting_steps),
                "contradicting_steps": list(rec.contradicting_steps),
            }
            for hid, rec in self.hypotheses.items()
        ]
        hyps.sort(key=lambda item: item["posterior"], reverse=True)
        return {
            "mode": self.mode,
            "empirical_count": self.empirical_count,
            "total_actions": len(self.actions),
            "test_kind_counts": dict(self.test_kind_counts),
            "prior_entropy_bits": round(self.prior_entropy_bits, 4),
            "entropy_bits": round(self.entropy_bits(), 4),
            "information_gain_bits": round(self.information_gain_bits, 4),
            "hypotheses": hyps,
            "submission_gap": self.submission_evidence_gap(submitted_ids),
            "update_count": len(self.updates),
        }

    def format_status(
        self,
        *,
        feedback_mode: Literal["audit", "posterior"] = "posterior",
        submitted_ids: Sequence[str] | None = None,
    ) -> str:
        """Render a concise summary for either strict audit or posterior feedback."""
        snap = self.snapshot(submitted_ids=submitted_ids)
        lines = [
            f"Epistemic Ledger ({snap['mode']}): "
            f"empirical_tests={snap['empirical_count']}, "
            f"total_actions={snap['total_actions']}, "
            f"H={snap['entropy_bits']:.2f} bits "
            f"(IG={snap['information_gain_bits']:.2f} bits)."
        ]
        if feedback_mode == "posterior" and snap["hypotheses"]:
            top = snap["hypotheses"][:6]
            ranked = ", ".join(
                f"{h['id']}={h['posterior']:.1%} "
                f"(logBF={h['cumulative_log_bf']:+.2f}, {h['status']})"
                for h in top
            )
            lines.append(f"Posteriors: {ranked}")
        if snap["submission_gap"] is not None:
            lines.append(f"Submission evidence gap: {snap['submission_gap']:.1%}")
        return "\n".join(lines)


def _iter_tool_calls_from_message(
    message: Mapping[str, Any],
) -> list[tuple[str | None, str, dict[str, Any]]]:
    """Extract normalized (call_id, tool_name, arguments) tuples from an assistant message."""
    calls: list[tuple[str | None, str, dict[str, Any]]] = []
    raw_calls = message.get("tool_calls")
    if isinstance(raw_calls, list):
        for entry in raw_calls:
            if not isinstance(entry, Mapping):
                continue
            fn = entry.get("function", entry)
            if not isinstance(fn, Mapping) or not isinstance(fn.get("name"), str):
                continue
            raw_args = fn.get("arguments")
            parsed_args: dict[str, Any] = {}
            if isinstance(raw_args, Mapping):
                parsed_args = dict(raw_args)
            elif isinstance(raw_args, str) and raw_args.strip():
                try:
                    loaded = json.loads(raw_args)
                    if isinstance(loaded, dict):
                        parsed_args = loaded
                except ValueError:
                    parsed_args = {"raw": raw_args}
            call_id = entry.get("id") if isinstance(entry.get("id"), str) else None
            calls.append((call_id, fn["name"], parsed_args))
    return calls


def replay_trajectory_to_ledger(
    messages: Sequence[Mapping[str, Any]],
    *,
    mode: Literal["categorical", "bernoulli"] = "categorical",
    adapter: LikelihoodAdapter | None = None,
    tool_classifier: Callable[
        [str, Mapping[str, Any], str, bool], ActionClassification | str | None
    ]
    | None = None,
) -> BayesianHypothesisLedger:
    """Deterministically reconstruct a live Bayesian ledger from recorded messages."""
    ledger = BayesianHypothesisLedger(
        mode=mode, adapter=adapter, tool_classifier=tool_classifier
    )
    pending_calls: dict[str, tuple[str, dict[str, Any]]] = {}
    ordered_pending: list[tuple[str | None, str, dict[str, Any]]] = []

    def _apply_bookkeeper_call(tool_name: str, args: dict[str, Any]) -> None:
        if tool_name == BOOKKEEPER_REGISTER_TOOL:
            hyps = args.get("hypotheses")
            if isinstance(hyps, list) and hyps:
                raw_mode = args.get("mode")
                valid_mode = (
                    raw_mode if raw_mode in {"categorical", "bernoulli"} else None
                )
                priors = args.get("priors")
                with contextlib.suppress(ValueError):
                    ledger.register_hypotheses(
                        hyps,
                        mode=valid_mode,
                        priors=priors if isinstance(priors, Mapping) else None,
                    )
        elif tool_name == BOOKKEEPER_EVIDENCE_TOOL:
            updates = args.get("log_likelihood_updates")
            if isinstance(updates, Mapping) and updates and ledger.hypotheses:
                with contextlib.suppress(ValueError):
                    ledger.apply_evidence_update(
                        updates,
                        observation_summary=str(args.get("observation_summary") or ""),
                        source_tool=(
                            str(args["source_tool"])
                            if args.get("source_tool") is not None
                            else None
                        ),
                        require_new_empirical=True,
                    )

    for msg in messages:
        role = str(msg.get("role") or "").lower()
        if role == "assistant":
            for call_id, tool_name, args in _iter_tool_calls_from_message(msg):
                if call_id:
                    pending_calls[call_id] = (tool_name, args)
                ordered_pending.append((call_id, tool_name, args))
        elif role in {"tool", "function"}:
            call_id = msg.get("tool_call_id")
            tool_name = str(msg.get("name") or "")
            args: dict[str, Any] = {}
            if isinstance(call_id, str) and call_id in pending_calls:
                tool_name, args = pending_calls.pop(call_id)
            elif ordered_pending:
                _, fallback_name, fallback_args = ordered_pending.pop(0)
                tool_name = tool_name or fallback_name
                args = fallback_args
            result_text = str(msg.get("content") or "")
            is_err = bool(result_text and _ERROR_TEXT_RE.search(result_text))
            if tool_name in BOOKKEEPER_TOOL_NAMES and not is_err:
                _apply_bookkeeper_call(tool_name, args)
            ledger.observe_tool_call(
                tool_name or "tool", args, result_text, is_error=is_err
            )
    return ledger


def summarize_graph_bookkeeping(
    nodes: Sequence[Mapping[str, Any]],
    edges: Sequence[Mapping[str, Any]],
    *,
    messages: Sequence[Mapping[str, Any]] | None = None,
    inform_log_bf: float = 1.1,
    contradict_log_bf: float = 1.6,
) -> dict[str, Any]:
    """Derive a zero-LLM Bayesian epistemic ledger directly from an extracted graph.

    Treats every active (non-superseded) hypothesis node ``H`` as a candidate in
    a domain-agnostic Bayesian ledger, accumulating ``+inform_log_bf`` per
    distinct supporting ``informs`` source and ``-contradict_log_bf`` per
    distinct ``contradicts`` source.
    """
    superseded_h = {
        e["src"] for e in edges if e.get("relation") == "updates_to" and e.get("src")
    }
    tested_h = {
        e["src"] for e in edges if e.get("relation") == "tests" and e.get("src")
    } | {e["dst"] for e in edges if e.get("relation") == "tests" and e.get("dst")}
    submitted_h = {
        e["src"] for e in edges if e.get("relation") == "submitted_as" and e.get("src")
    }

    active_h = [
        n
        for n in nodes
        if n.get("type") == "H" and n.get("node_id") not in superseded_h
    ]
    ledger = BayesianHypothesisLedger(mode="categorical")
    if active_h:
        ledger.register_hypotheses(
            [
                {
                    "id": str(n["node_id"]),
                    "label": str(n.get("text") or n["node_id"])[:120],
                }
                for n in active_h
            ]
        )
        informing: dict[str, set[str]] = {}
        contradicting: dict[str, set[str]] = {}
        for edge in edges:
            rel = edge.get("relation")
            src, dst = edge.get("src"), edge.get("dst")
            if not src or not dst or dst not in ledger.hypotheses:
                continue
            if rel == "informs":
                informing.setdefault(dst, set()).add(str(src))
            elif rel == "contradicts":
                contradicting.setdefault(dst, set()).add(str(src))
        deltas: dict[str, float] = {}
        for hid in ledger.hypotheses:
            delta = (
                len(informing.get(hid, ())) * inform_log_bf
                - len(contradicting.get(hid, ())) * contradict_log_bf
            )
            if delta != 0.0:
                deltas[hid] = delta
        if deltas:
            ledger.apply_evidence_update(
                deltas,
                observation_summary="Graph-derived evidential log-Bayes-factor balance",
                require_new_empirical=False,
            )

    evidence_nodes = {n["node_id"] for n in nodes if n.get("type") == "E"}
    used_evidence = {
        e["src"]
        for e in edges
        if e.get("relation") in {"informs", "contradicts"}
        and e.get("src") in evidence_nodes
    }
    snapshot = ledger.snapshot(submitted_ids=sorted(submitted_h))
    # Explicit scientific metadata: graph-link weights are structural evidence-balance
    # heuristics, distinct from calibrated domain LikelihoodAdapter posteriors.
    snapshot["model_type"] = "heuristic_graph_log_odds_v1"
    snapshot["active_hypothesis_count"] = len(active_h)
    snapshot["superseded_hypothesis_count"] = len(superseded_h)
    snapshot["untested_active_hypotheses"] = [
        str(n["node_id"]) for n in active_h if n.get("node_id") not in tested_h
    ]
    snapshot["disconnected_evidence_count"] = len(evidence_nodes - used_evidence)
    if messages is not None:
        msg_ledger = replay_trajectory_to_ledger(messages)
        snapshot["tool_empirical_count"] = msg_ledger.empirical_count
        snapshot["tool_test_kind_counts"] = dict(msg_ledger.test_kind_counts)
    return snapshot


class BayesianBookkeeperAnnotator:
    """Zero-LLM, sub-millisecond epistemic annotator & harness gate.

    Implements the same ``annotate(...) -> EpistemicReport`` contract as
    ``GraphAnnotator``, ``LocalMotifAnnotator``, and ``DecisionsAnnotator`` so
    it can drop straight into ``EpistemicAgent(epistemic_backend='bookkeeper')``
    or power the standalone ``BookkeeperAgent`` harness with zero GPU cost.
    """

    model = "bayesian-epistemic-bookkeeper-v1"

    def __init__(
        self,
        *,
        mode: Literal["categorical", "bernoulli"] = "categorical",
        feedback_mode: Literal["audit", "posterior"] = "audit",
        min_empirical_tests: int = 1,
        max_submission_gap: float = 0.25,
        min_submission_posterior: float = 0.5,
        require_empirical_before_submit: bool = True,
        adapter: LikelihoodAdapter | None = None,
        tool_classifier: Callable[
            [str, Mapping[str, Any], str, bool], ActionClassification | str | None
        ]
        | None = None,
    ) -> None:
        if mode not in {"categorical", "bernoulli"}:
            raise ValueError("mode must be 'categorical' or 'bernoulli'")
        if feedback_mode not in {"audit", "posterior"}:
            raise ValueError("feedback_mode must be 'audit' or 'posterior'")
        self.mode: Literal["categorical", "bernoulli"] = mode
        self.feedback_mode: Literal["audit", "posterior"] = feedback_mode
        self.min_empirical_tests = min_empirical_tests
        self.max_submission_gap = max_submission_gap
        self.min_submission_posterior = min_submission_posterior
        self.require_empirical_before_submit = require_empirical_before_submit
        self.adapter = adapter
        self.tool_classifier = tool_classifier

    async def aclose(self) -> None:
        return None

    async def annotate(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        task: str = "",
        checks: Sequence[Any] = (),
        available_tools: Sequence[str] | None = None,
        session_key: str | None = None,
    ) -> EpistemicReport:
        del task, checks, session_key
        started = perf_counter()
        ledger = replay_trajectory_to_ledger(
            messages,
            mode=self.mode,
            adapter=self.adapter,
            tool_classifier=self.tool_classifier,
        )
        submission = bool(
            messages and messages[-1].get("name") == "submission_proposal"
        )
        submitted_ids: list[str] = []
        if submission:
            submitted_ids = ledger.match_submitted_hypotheses(
                str(messages[-1].get("content") or "")
            )

        # Only enforce empirical test requirement when the environment actually
        # exposes at least one empirical tool (avoids deadlocking tool-free or
        # lookup-only tasks).
        has_empirical_tools = True
        if available_tools is not None:
            has_empirical_tools = any(
                classify_tool_action(
                    t, custom_classifier=self.tool_classifier
                ).is_empirical
                for t in available_tools
                if t != "submit_answer" and t not in BOOKKEEPER_TOOL_NAMES
            )

        signals = ledger.assess_signals(
            submitted_ids=submitted_ids,
            submission=submission,
            min_empirical_tests=self.min_empirical_tests,
            max_submission_gap=self.max_submission_gap,
            min_submission_posterior=self.min_submission_posterior,
            require_empirical_before_submit=(
                self.require_empirical_before_submit and has_empirical_tools
            ),
        )
        snapshot = ledger.snapshot(submitted_ids=submitted_ids)
        status_note = (
            f" [{ledger.format_status(feedback_mode='posterior', submitted_ids=submitted_ids)}]"
            if self.feedback_mode == "posterior" and ledger.hypotheses
            else ""
        )

        by_antipattern: dict[str, list[EpistemicSignal]] = {}
        for sig in signals:
            by_antipattern.setdefault(sig.antipattern, []).append(sig)

        assessments = tuple(
            MotifAssessment(
                name=antipattern,
                kind="antipattern",
                family="bayesian_bookkeeping",
                status="active",
                confidence=1.0,
                probabilities={"active": 1.0, "absent": 0.0},
                explanation=(" ".join(s.message for s in group) + status_note).strip(),
                explanation_supported=True,
                selection_probability=1.0,
                selection_threshold=0.5,
                selected=True,
                verification_source={
                    "codes": [s.code for s in group],
                    "severities": [s.severity for s in group],
                },
            )
            for antipattern, group in by_antipattern.items()
        )
        elapsed = perf_counter() - started
        return EpistemicReport(
            model=self.model,
            assessed_at=datetime.now(timezone.utc).isoformat(),
            message_count=len(messages),
            trajectory_sha256=content_hash(list(messages)),
            assessments=assessments,
            usage={
                "input_tokens": 0,
                "output_tokens": 0,
                "reasoning_tokens": 0,
                "llm_calls": 0,
            },
            raw_response={
                "backend": "bookkeeper",
                "bookkeeping": snapshot,
                "signals": [
                    {
                        "code": s.code,
                        "antipattern": s.antipattern,
                        "severity": s.severity,
                        "message": s.message,
                        "details": s.details,
                    }
                    for s in signals
                ],
            },
            selection_policy={
                "name": "bayesian-bookkeeper-v1",
                "backend": "bookkeeper",
                "mode": self.mode,
                "feedback_mode": self.feedback_mode,
                "require_empirical_before_submit": self.require_empirical_before_submit,
            },
            timings_s={"total": elapsed},
        )


__all__ = [
    "BOOKKEEPER_EVIDENCE_TOOL",
    "BOOKKEEPER_REGISTER_TOOL",
    "BOOKKEEPER_STATUS_TOOL",
    "BOOKKEEPER_TOOL_NAMES",
    "NON_EMPIRICAL_TEST_KINDS",
    "TEST_KINDS",
    "ActionClassification",
    "ActionRecord",
    "BayesianBookkeeperAnnotator",
    "BayesianHypothesisLedger",
    "EpistemicSignal",
    "HypothesisRecord",
    "LikelihoodAdapter",
    "bernoulli_log_odds",
    "classify_tool_action",
    "entropy_bits",
    "replay_trajectory_to_ledger",
    "softmax_log_weights",
    "summarize_graph_bookkeeping",
]
