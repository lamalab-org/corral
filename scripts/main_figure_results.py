"""Numerical results for the main plots, used by export_paper_results.py all.

The annotation and feedback estimates use the pinned releases and trial indexes
from their plotting scripts. The frontier reads both local series. The evidence
counts are a copy of analysis/hypothesis_falsification/cross_environment/data/
challenge_summary.csv at FALSIFICATION_REVISION, the same revision used for S8.
"""

import csv
import hashlib
import sys

from scripts.export_paper_results import ROOT, count, percent

# The figure entry points import sibling modules by name. As in feedback.py,
# sources locates the common annotation code before we import aggregate.
sys.path.insert(0, str(ROOT / "figures/epistemic-scaffold/scripts"))
sys.path.insert(0, str(ROOT / "figures/cost-frontier"))
sys.path.insert(0, str(ROOT / "figures/hypothesis-falsification/scripts"))
import sources

# isort: split
import aggregate
import metrics
import scientist_baselines as scientists
from draw_by_agent import HERE as FALSIFICATION
from draw_by_agent import interval
from plot_pass5_vs_trace_cost_by_release import frontier_points

# TeX control words cannot contain digits, dots or hyphens.
MODELS = {
    "claude-opus-4-5-20251101": "OpusFourFive",
    "claude-opus-4-7": "OpusFourSeven",
    "claude-opus-5-5": "OpusFiveFive",
    "gpt-5-2025-08-07": "GPTFive",
    "gpt-5.6-sol": "GPTFiveSix",
    "gpt-6.1-sol": "GPTSixOne",
    "kimi-k2-0905": "KimiKTwo",
    "kimi-k2.5": "KimiKTwoFive",
    "kimi-k3.1-pro": "KimiKThreeOne",
}
ARMS = {
    "react": "ReAct",
    "native": "Native",
    "epistemic": "Epistemic",
    "ai-scientist": "AIScientist",
    "denario": "Denario",
}
NUMBERS = [
    "Zero",
    "One",
    "Two",
    "Three",
    "Four",
    "Five",
    "Six",
    "Seven",
    "Eight",
    "Nine",
    "Ten",
]
FALSIFICATION_REVISION = "8bc4ad33ee555483af1f4cdda21d59bfc39a57de"
CHALLENGE_SUMMARY = FALSIFICATION / "data/challenge_summary.csv"
SUMMARY_SHA256 = "59aa37060f81b4e69a73ae9406bd8f6d1183d9836f26cbcd2f9108e72aece1aa"


def estimates(namespace, name, values, *, gap=False):
    """Plots use 0-100 rates. Raw percentages are fractions and gaps stay in points."""
    point, low, high = map(float, values)
    if not low <= point <= high:
        raise ValueError(f"Invalid interval for {name}: {values}")
    for suffix, value in (("", point), ("Low", low), ("High", high)):
        if gap:
            item = count(namespace, name + suffix, value, "percentage_points")
            signed = "0.0" if abs(value) < 0.05 else f"{value:+.1f}"
            item.update(precision=1, formatted=rf"\ensuremath{{{signed}}}\,pp")
            yield item
        else:
            yield percent(namespace, name + suffix, value / 100)


def annotation_results():
    """Five-panel annotation figure, using the default matched non-AFM cohort."""
    ns = "main_annotation"
    groups = scientists.matched_mini()
    rows = [r for group in groups.values() for r in group]
    data = aggregate.summarize(
        rows, scientist_arms=[(scientists.OPUS, agent) for agent in scientists.LABELS]
    )
    yield count(ns, "AnnotationTraces", len(rows))
    yield count(ns, "AnnotationTasks", len({scientists.slot(r)[:3] for r in rows}))
    yield count(ns, "AnnotationEnvironments", len({r["environment"] for r in rows}))

    for j, category in enumerate(aggregate.BEHAVIOURS):
        for family, version, model, _ in aggregate.MODELS:
            value = data.prevalence[family, version, category]
            yield percent(ns, f"Annotation{category}{MODELS[model]}", value / 100)
        for k, arm in enumerate(scientists.LABELS):
            value = data.scientists.prevalence[k, j]
            yield percent(ns, f"Annotation{category}{ARMS[arm]}", value / 100)
        for factor, shares in data.variance.items():
            yield percent(
                ns, f"Annotation{category}Variance{factor.title()}", shares[j] / 100
            )

    for label, series, extra in (
        ("Cheating", data.cheating, data.scientists.cheating),
        ("Shortcuts", data.shortcuts, data.scientists.shortcuts),
    ):
        for (_, _, model, _), pair in zip(aggregate.MODELS, series, strict=True):
            for arm, values in zip(("ReAct", "Native"), pair, strict=True):
                yield from estimates(
                    ns, f"Annotation{label}{MODELS[model]}{arm}", values
                )
        for arm, values in zip(scientists.LABELS, extra, strict=True):
            yield from estimates(ns, f"Annotation{label}{ARMS[arm]}", values)


def scaffold_results():
    """Panels c-f use feedback.py's paired task draws and model weighting."""
    ns = "main_scaffold"
    performance, panels, checks, depth, extra, categories = metrics.measurements()
    models = [MODELS[m] for m in sources.MODELS] + ["Mean"]
    arms = [ARMS[a] for a in sources.AGENTS]
    baselines = [ARMS[a] for a in scientists.LABELS]
    yield count(ns, "ScaffoldComparedModels", len(sources.MODELS))

    def comparisons(label, row, result):
        for j, arm in enumerate(arms):
            yield from estimates(ns, label + arm, [v[row, j] for v in result.rates])
        for j, arm in enumerate(arms[:2]):
            yield from estimates(
                ns, label + "Vs" + arm, [v[row, j] for v in result.gaps], gap=True
            )

    for i, model in enumerate(models):
        for j, arm in enumerate(arms[:2]):
            yield from estimates(
                ns,
                f"ScaffoldPassAllFive{model}Vs{arm}",
                [v[i, j] for v in performance],
                gap=True,
            )
    for j, arm in enumerate(baselines):
        yield from estimates(
            ns,
            f"ScaffoldPassAllFive{MODELS[scientists.OPUS]}Vs{arm}",
            extra["performance"][:, j],
            gap=True,
        )

    yield count(ns, "ScaffoldCategoryTasks", categories.tasks)
    for i, category in enumerate(metrics.CATEGORIES):
        label = "Scaffold" + category
        for factor, shares in categories.variance.items():
            yield percent(ns, label + "Variance" + factor.title(), shares[i] / 100)
        for j, arm in enumerate(arms):
            yield percent(ns, label + arm, categories.rates[j, i] / 100)

    for measure, result in zip(("interpreted", "followup"), panels, strict=True):
        label = "Scaffold" + measure.title()
        for i, model in enumerate(models):
            yield from comparisons(label + model, i, result)
        for j, arm in enumerate(baselines):
            yield from estimates(
                ns, label + MODELS[scientists.OPUS] + arm, extra[measure][:, j]
            )

    for check, result in zip(sources.ERRORS, checks, strict=True):
        label = "Scaffold" + check.title().replace("_", "")
        yield from comparisons(label, -1, result)
    for j, arm in enumerate(arms):
        for i, threshold in enumerate(metrics.THRESHOLDS):
            yield from estimates(
                ns,
                f"ScaffoldAtLeast{NUMBERS[threshold]}Tests{arm}",
                [v[j, i] for v in depth],
            )


def frontier_results():
    """Coordinates for the selected agent and the equal-weight agent average."""
    ns = "main_frontier"
    selected, means = frontier_points()
    for label, points in (("Best", selected), ("Average", means)):
        if len(points) != len(MODELS) or set(points.model) != MODELS.keys():
            raise ValueError(f"Unexpected {label} frontier releases")
        yield count(ns, f"Frontier{label}ParetoReleases", int(points.pareto.sum()))
        for row in points.itertuples():
            name = "Frontier" + label + MODELS[row.model]
            yield percent(ns, name + "PassAllFive", row.pass_hat_5)
            cost = float(row.mean_usd_per_trace)
            item = count(ns, name + "Cost", cost, "USD/trace")
            item.update(precision=2, formatted=rf"\${cost:.2f}")
            yield item
            if label == "Average":
                yield count(ns, name + "Agents", row.agent_count)


def falsification_results():
    """Recover the five plotted ratios and 95% Wilson bounds from the frozen counts."""
    ns = "main_falsification"
    if hashlib.sha256(CHALLENGE_SUMMARY.read_bytes()).hexdigest() != SUMMARY_SHA256:
        raise ValueError(f"{CHALLENGE_SUMMARY} does not match {FALSIFICATION_REVISION}")
    with CHALLENGE_SUMMARY.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if [r["environment"] for r in rows] != ["WetLab", "Spectra", "Psyco"]:
        raise ValueError("Check the environments in the evidence follow-up summary")
    fields = {
        "eligible": "Eligible",
        "resolved": "Resolved",
        "failed_resolved": "FailedResolved",
        "failed_total": "Failed",
        "checked_failures": "CheckedFailures",
        "conflict": "Conflict",
        "after_one": "AfterOne",
        "after_three": "AfterThree",
    }
    for field, label in fields.items():
        yield count(ns, "EvidenceTotal" + label, sum(int(r[field]) for r in rows))
    for row in rows:
        prefix = "Evidence" + row["environment"]
        median = float(row["median_later"])
        yield count(
            ns,
            prefix + "MedianLaterCalls",
            int(median) if median.is_integer() else median,
        )
        for field, label in fields.items():
            yield count(ns, prefix + label, int(row[field]))
        for numerator, denominator in (
            ("resolved", "eligible"),
            ("failed_resolved", "resolved"),
            ("after_one", "conflict"),
            ("after_three", "conflict"),
            ("conflict", "checked_failures"),
        ):
            n, d = int(row[numerator]), int(row[denominator])
            if not 0 <= n <= d or not d:
                raise ValueError(f"Invalid counts for {prefix} {numerator}")
            name = prefix + fields[numerator] + "Rate"
            low, high = interval(n, d)
            yield percent(ns, name, n / d)
            yield percent(ns, name + "Low", low)
            yield percent(ns, name + "High", high)


def main_figures():
    """Yield the source details and numerical results for each main figure."""
    yield (
        "main_annotation",
        {
            "figure": "figures/epistemic-annotation/five-panel-source-data/draw.py",
            "revision": aggregate.REVISION,
            "include_afm": False,
        },
        list(annotation_results()),
    )
    yield (
        "main_scaffold",
        {
            "figure": "figures/epistemic-scaffold/scripts/feedback.py",
            "mini_revision": sources.MINI[1],
            "epistemic_revision": sources.EPI[1],
            "trials_revision": sources.PERFORMANCE_TRIALS,
            "annotation_trials_revision": sources.TRIALS,
            "panel_c_bootstrap_samples": metrics.PERFORMANCE_SAMPLES,
            "panel_c_error_bars": "Mean ± 1 paired bootstrap SE, stratified by environment and level",
        },
        list(scaffold_results()),
    )
    yield (
        "main_frontier",
        {
            "figure": "figures/cost-frontier/plot_pass5_vs_trace_cost_by_release.py",
            "cohort": "mini-v2-shared-seven",
        },
        list(frontier_results()),
    )
    yield (
        "main_falsification",
        {
            "figure": "analysis/hypothesis_falsification/cross_environment/plots.py",
            "revision": FALSIFICATION_REVISION,
            "summary_sha256": SUMMARY_SHA256,
        },
        list(falsification_results()),
    )
