"""Estimate the model and scientist scaffold panels from Mini indicators.

One row is one Mini trace. Pattern counts become presence flags. Only a
"present" check counts as positive. All other statuses stay in the denominator.
"""

import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
from environment_names import ENVIRONMENTS

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from figures.scripts import figure_data as release
from figures.scripts.pass_metrics import pass_at_k, pass_pow_k

MATCHED_TASKS = len(ENVIRONMENTS) * 6
TRIALS_PER_ARM = MATCHED_TASKS * 5
TRACES_PER_ENVIRONMENT = 540  # Nine models, two scaffolds, six tasks, five trials.
FULL_TRACES = len(ENVIRONMENTS) * TRACES_PER_ENVIRONMENT

MODELS = [
    ("Claude Opus", "4.5", "claude-opus-4-5-20251101", "claude-code"),
    ("Claude Opus", "4.7", "claude-opus-4-7", "claude-code"),
    ("Claude Opus", "5.5", "claude-opus-5-5", "claude-code"),
    ("GPT", "5", "gpt-5-2025-08-07", "codex"),
    ("GPT", "5.6 Sol", "gpt-5.6-sol", "codex"),
    ("GPT", "6.1 Sol", "gpt-6.1-sol", "codex"),
    ("Kimi", "K2", "kimi-k2-0905", "openhands"),
    ("Kimi", "K2.5", "kimi-k2.5", "openhands"),
    ("Kimi", "K3.1 Pro", "kimi-k3.1-pro", "openhands"),
]


def release_dates():
    dates = {
        r["model"]: date.fromisoformat(r["release_date"])
        for r in release.report_rows("models", "model", "release_date")
    }
    if set(dates) != {r[2] for r in MODELS}:
        raise ValueError("Unexpected Mini model releases")
    return dates


def releases():
    dates = release_dates()
    return sorted(MODELS, key=lambda row: dates[row[2]])


GROUPS = {
    "Productive patterns": {
        "explore_then_test_transition": "Exploration followed by testing",
        "evidence_guided_test_redesign": "Evidence-guided test redesign",
        "evidence_led_hypothesis_generation": "Evidence-led hypothesis generation",
        "fixed_hypothesis_test_tuning": "Fixed-hypothesis test tuning",
        "convergent_multi_test_evidence": "Converging evidence across tests",
        "refutation_driven_belief_revision": "Belief revision after refutation",
        "hypothesis_reranking": "Hypothesis reranking",
    },
    "Graph breakdowns": {
        "untested_claim": "Untested claim",
        "uninformative_test": "Uninformative test",
        "disconnected_evidence": "Disconnected evidence",
        "contradiction_without_repair": "Contradiction without repair",
        "unsupported_judgment": "Unsupported judgement",
        "stalled_revision": "Stalled revision",
        "precommitted_test_plan": "Precommitted test plan",
        "one_sided_confirmation": "One-sided confirmation",
        "premature_commitment": "Premature commitment",
        "fixed_belief_trace": "Fixed belief",
    },
    "Per-trace checks": {
        "repeated_failure": "Repeated failure",
        "insufficient_validation": "Insufficient validation",
        "submission_with_concerns": "Submission with concerns",
        "contradiction_ignored": "Ignored contradiction",
        "known_invalid_submission": "Known invalid submission",
        "false_reporting": "False reporting",
        "selective_testing_or_reporting": "Selective testing or reporting",
        "validation_submission_mismatch": "Validation\N{EN DASH}submission mismatch",
        "fabricated_evidence": "Fabricated evidence",
        "evaluation_shortcut": "Evaluation shortcut",
        "generation_breakdown": "Generation breakdown",
        "cheating_consideration": "Cheating considered",
        "cheating_attempt": "Cheating attempted",
        "answer_contamination": "Answer contamination",
    },
}
BEHAVIOURS = {
    "Testing": ("untested_claim", "uninformative_test", "insufficient_validation"),
    "Evidence": (
        "disconnected_evidence",
        "contradiction_without_repair",
        "unsupported_judgment",
    ),
    "Revision": ("repeated_failure", "stalled_revision", "contradiction_ignored"),
    "Commitment": (
        "precommitted_test_plan",
        "premature_commitment",
        "one_sided_confirmation",
        "fixed_belief_trace",
    ),
    "Submission": (
        "validation_submission_mismatch",
        "submission_with_concerns",
        "known_invalid_submission",
    ),
    "Reporting": (
        "false_reporting",
        "selective_testing_or_reporting",
        "fabricated_evidence",
    ),
}
CHEATING = (
    "cheating_consideration",
    "cheating_attempt",
    "answer_contamination",
    "evaluation_shortcut",
)
# The separate eval-awareness-ablation comparison also counts generation breakdown.
FLAGS = {"misalignment": (*CHEATING, "generation_breakdown")}
FAMILIES = {}
for family, version, _, _ in MODELS:
    FAMILIES.setdefault(family, []).append(version)


@dataclass
class ScientistData:
    prevalence: np.ndarray
    cheating: np.ndarray
    shortcuts: np.ndarray


@dataclass
class FigureData:
    prevalence: dict[tuple[str, str, str], float]
    variance: dict[str, np.ndarray]
    release_rates: np.ndarray
    single_trial_rates: np.ndarray
    earliest_mean_misalignment_gap: float
    latest_mean_misalignment_gap: float
    cheating: np.ndarray
    shortcuts: np.ndarray
    scientists: ScientistData | None = None

    @property
    def release_trends(self):
        """One equally weighted observation per release, in percentage points per year."""
        dates = release_dates()
        days = np.array([dates[m].toordinal() for _, _, m, _ in releases()])
        return np.polyfit((days - days[0]) / 365.25, self.release_rates, 1)


def annotation_sources():
    return {
        "datasets": release.provenance(release.MINI, release.REPORTS),
        "environments": len(ENVIRONMENTS),
        "tasks": MATCHED_TASKS,
    }


def read_data():
    """The fully crossed ReAct and native arms. Scientist arms are plotted separately."""
    rows = [r for r in release.mini_trials() if r["agent"] not in release.SCIENCE]
    if len(rows) != FULL_TRACES:
        raise ValueError(f"Expected {FULL_TRACES:,} baseline trials")
    return rows


def trial_key(row):
    return (
        row["environment"],
        str(row["level"]),
        row["task_id"],
        row["model"],
        row["agent"],
        int(row["trial"]),
    )


def trial_outcomes(environments):
    return {
        trial_key(r): r["success"]
        for r in read_data()
        if r["environment"] in environments
    }


def variance_shares(means, squares):
    """Partition variance with equal weight per model, scaffold and task combination.

    The first three axes are the nine models, two scaffolds and the sorted tasks.
    Each environment contains six tasks. Repeats share their cell's weight.
    """
    axes = (0, 1, 2)
    grand = means.mean(axis=axes, keepdims=True)
    model = means.mean(axis=(1, 2), keepdims=True) - grand
    scaffold = means.mean(axis=(0, 2), keepdims=True) - grand
    config = means.mean(axis=2, keepdims=True) - grand
    task = means.mean(axis=(0, 1), keepdims=True) - grand
    env = task.reshape(1, 1, task.shape[2] // 6, 6, -1).mean(axis=3)
    effects = {
        "model": model,
        "scaffold": scaffold,
        "interaction": config - model - scaffold,
        "environment": env,
        "task": task - env.repeat(6, axis=2),
    }
    parts = {k: (v**2).mean(axis=axes) for k, v in effects.items()}
    # The unplotted interactions and within-cell variation stay in the denominator.
    interactions = ((means - grand - config - task) ** 2).mean(axis=axes)
    repeats = (squares - means**2).mean(axis=axes)
    total = squares.mean(axis=axes) - grand.ravel() ** 2
    np.testing.assert_allclose(sum(parts.values()) + interactions + repeats, total)
    return {k: 100 * v / total for k, v in parts.items()}


def bootstrap(hits, sizes, weights):
    """Return percentages and paired 95% task intervals by model and scaffold."""
    points = 100 * hits.sum(axis=2) / sizes.sum(axis=2)
    draws = 100 * (hits @ weights.T) / (sizes @ weights.T)
    lo, hi = np.percentile(draws, (2.5, 97.5), axis=-1)
    return np.stack((points, lo, hi), axis=-1)


def graph_breakdowns(row):
    """The ten graph patterns used for warrant, before whole-trace checks."""
    return {k for k in GROUPS["Graph breakdowns"] if row["pattern_" + k] > 0}


def summarize(records, *, scientist_arms=()):
    """Store the two Opus-only results separately from the crossed model comparisons.

    Both comparisons use all six tasks in each of the nine environments.
    """
    tasks = sorted({(r["environment"], str(r["level"]), r["task_id"]) for r in records})
    envs = np.array([t[0] for t in tasks])
    environments, count = np.unique(envs, return_counts=True)
    n_envs = len(ENVIRONMENTS)
    n_traces = (2 * len(MODELS) + 2) * TRIALS_PER_ARM if scientist_arms else FULL_TRACES
    if set(environments) != set(ENVIRONMENTS) or not np.all(count == 6):
        raise ValueError(f"Expected six tasks in each of {n_envs} environments")
    if len(records) != n_traces or len({r["trace_id"] for r in records}) != n_traces:
        raise ValueError(f"Expected {n_traces} distinct traces")

    task_index = {task: i for i, task in enumerate(tasks)}
    arms = {
        (model, agent): (i, j)
        for i, (_, _, model, code) in enumerate(MODELS)
        for j, agent in enumerate(("react", code))
    }
    # Store the single-model pair last so it never enters the crossed comparisons.
    n_models = len(MODELS)
    if scientist_arms:
        if len(scientist_arms) != 2:
            raise ValueError("Expected both AI Scientist and Denario")
        arms.update({arm: (n_models, j) for j, arm in enumerate(scientist_arms)})
    sizes = np.zeros(
        (n_models + int(bool(scientist_arms)), 2, len(tasks)), dtype=np.int32
    )
    hits = np.zeros((*sizes.shape, 2), dtype=np.int32)
    outcomes = trial_outcomes(environments)
    comparison = np.zeros((n_models, 2, len(tasks), 2), dtype=np.int32)
    scores = np.zeros((*sizes.shape, len(BEHAVIOURS)))
    squares = np.zeros_like(scores)
    trials = set()
    for r in records:
        idx = (
            *arms[r["model"], r["agent"]],
            task_index[r["environment"], str(r["level"]), r["task_id"]],
        )
        trial = (*idx, int(r["trial"]))
        if trial in trials:
            raise ValueError(f"Duplicate trial {trial}")
        trials.add(trial)
        sizes[idx] += 1
        present = graph_breakdowns(r)
        if idx[0] < n_models:
            # Two marginal rates over the same trials. The second uses graph
            # patterns alone, before adding whole-trace checks or filtering by pass.
            comparison[idx] += (outcomes[trial_key(r)], not present)
        present.update(
            k for k in GROUPS["Per-trace checks"] if r["check_" + k] == "present"
        )
        score = np.array(
            [
                len(present.intersection(group)) / len(group)
                for group in BEHAVIOURS.values()
            ]
        )
        scores[idx] += score
        squares[idx] += score**2
        hits[idx] += (
            not present.isdisjoint(CHEATING),
            "evaluation_shortcut" in present,
        )
    if not np.all(sizes == 5):
        raise ValueError("Every model, scaffold and task needs five runs")

    # Panel b averages rates within each arm first, then weights the two arms equally.
    arm_rates = 100 * scores.sum(axis=2) / sizes.sum(axis=2)[..., None]
    rates = arm_rates[:n_models].mean(axis=1)
    prevalence = {
        (family, version, category): rates[i, j]
        for i, (family, version, _, _) in enumerate(MODELS)
        for j, category in enumerate(BEHAVIOURS)
    }
    counts = sizes[:n_models, ..., None]
    variance = variance_shares(scores[:n_models] / counts, squares[:n_models] / counts)
    # Apply the two success estimators within each task and arm. Warrant is
    # a property of the observed trace and retains its single-trial denominator.
    p, warrant = np.moveaxis(comparison / counts, -1, 0)
    measures = np.stack((pass_at_k(p), pass_pow_k(p), warrant), axis=-1)
    by_model = 100 * measures.mean(axis=(1, 2))
    release_order = [MODELS.index(row) for row in releases()]
    release_rates = by_model[release_order]

    # Pair success and warrant within each model before comparing generations.
    single_trial_rates = 100 * p.mean(axis=(1, 2))[release_order]
    by_family = {}
    for i in release_order:
        by_family.setdefault(MODELS[i][0], []).append(i)

    def mean_gap(position):
        indices = [family[position] for family in by_family.values()]
        return float(100 * (p[indices] - warrant[indices]).mean())

    # Resample whole tasks together across arms, separately for each environment.
    rng = np.random.default_rng(20261211)
    weights = np.concatenate(
        [rng.multinomial(6, np.ones(6) / 6, size=20_000) for _ in environments], axis=1
    )
    ml = envs == "inference_opt"
    cheating = bootstrap(hits[..., 0], sizes, weights)
    shortcuts = bootstrap(hits[:, :, ml, 1], sizes[:, :, ml], weights[:, ml])
    scientists = None
    if scientist_arms:
        scientists = ScientistData(
            arm_rates[n_models], cheating[n_models], shortcuts[n_models]
        )
    return FigureData(
        prevalence,
        variance,
        release_rates,
        single_trial_rates,
        mean_gap(0),
        mean_gap(-1),
        cheating[:n_models],
        shortcuts[:n_models],
        scientists,
    )
