"""Numerical results for the main plots from the same datasets as the figures."""

import csv
import hashlib
import sys
from collections import Counter, defaultdict
from math import fsum
from statistics import mean

from figures.scripts.export_paper_results import ROOT, count, percent

# The figure entry points import sibling modules by name. As in feedback.py,
# sources locates the common annotation code before we import aggregate.
sys.path.insert(0, str(ROOT / "figures/epistemic-scaffold/scripts"))
sys.path.insert(0, str(ROOT / "figures/cost-frontier"))
sys.path.insert(0, str(ROOT / "figures/hypothesis-falsification/scripts"))
import sources
from sources import release

# isort: split
import aggregate
import figure4
import metrics
import scientist_baselines as scientists
from draw_by_agent import HERE as FALSIFICATION
from draw_by_agent import interval
from figures.performance import performance_mini_v2 as figure2
from plot_pass5_vs_trace_cost_by_release import frontier_points
from replay_ai_scientist import unresolved_spectra_checks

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
CHALLENGE_SUMMARY = FALSIFICATION / "data/challenge_summary.csv"

# Figure 2 uses these names in the existing performance commands.
PASS_METRICS = {
    "SingleTrial": "pass_at_1",
    "AtLeastOnce": "pass_at_5",
    "Reliability": "pass_pow_5",
}
PERFORMANCE_AGENTS = {
    **ARMS,
    "claude-code": "ClaudeCode",
    "codex": "Codex",
    "openhands": "OpenHands",
}
ENVIRONMENTS = {
    "afm": "AFM",
    "stargazer": "Planetary",
    "wetlab": "Qualitative",
    "resistor_network": "Circuits",
    "corral_md": "Simulation",
    "psychometrics": "Psychometrics",
    "retrosynthesis": "Retrosynthesis",
    "spectra_elucidation": "Spectroscopy",
    "inference_opt": "InferenceOptimization",
}
POINTS = "percentage points"
ANNUAL = "percentage points per year"


def performance_scalar(name, value, unit, precision, description):
    """Preserve the paper's fractions for probabilities and points for differences."""
    value = round(float(value), 10)
    if unit == "percent":
        return percent("performance", name, value, precision, description)
    if unit == "count":
        if not value.is_integer():
            raise ValueError(f"Fractional count for {name}")
        value = int(value)
    item = count("performance", name, value, unit, description)
    prefix = r"\$" if unit == "USD" else ""
    item.update(precision=precision, formatted=prefix + f"{value:,.{precision}f}")
    return item


def performance_panels(rows, trends, slopes, contrasts):
    """Export the row means, record points and fits, environment slopes and contrasts."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["model"], row["agent"]].append(row)
    for (model, agent), group in sorted(groups.items()):
        for suffix, key in PASS_METRICS.items():
            yield performance_scalar(
                f"Performance{MODELS[model]}{PERFORMANCE_AGENTS[agent]}{suffix}",
                mean(r[key] for r in group),
                "percent",
                2,
                f"Mean {key} across all tasks for {model} with {agent}.",
            )

    for family, (models, records, rates, _) in trends.items():
        yield performance_scalar(
            f"Performance{family}LatestGap",
            records[-1, 0] - records[-1, 1],
            POINTS,
            0,
            f"Figure 2b. Gap between the {family} records for pass_at_5 and pass_pow_5 at the latest release.",
        )
        for k, suffix in enumerate(("AtLeastOnce", "Reliability")):
            for model, record in zip(models, records, strict=True):
                yield performance_scalar(
                    f"Performance{MODELS[model]}Record{suffix}",
                    record[k] / 100,
                    "percent",
                    2,
                    f"Figure 2b. {family} record for {PASS_METRICS[suffix]} through {model}.",
                )
            yield performance_scalar(
                f"Performance{family}{suffix}Slope",
                rates[k],
                ANNUAL,
                2,
                f"Figure 2b. Annual change in the {family} record for {PASS_METRICS[suffix]}.",
            )

    for env, rates in slopes.items():
        for suffix, rate in zip(("All", "Some", "None"), rates, strict=True):
            yield performance_scalar(
                f"Performance{ENVIRONMENTS[env]}{suffix}Slope",
                rate,
                ANNUAL,
                2,
                f"Figure 2c. Annual change in the {suffix.lower()} category in {env}.",
            )
    for model, agent, deltas in contrasts:
        for env, delta in [*deltas.items(), ("mean", mean(deltas.values()))]:
            yield performance_scalar(
                f"Performance{MODELS[model]}{PERFORMANCE_AGENTS[agent]}VsReAct{ENVIRONMENTS.get(env, 'Mean')}",
                delta,
                POINTS,
                2,
                f"Figure 2d. {agent} minus ReAct in pass_pow_5 for {model} ({env}).",
            )


def research_scaffold_results(rows):
    """Match the eight-environment research comparison to its exact trial slots."""
    shared = [
        r
        for r in rows
        if r["model"] == figure2.RESEARCH_MODEL and r["environment"] != "afm"
    ]
    tasks = {(r["environment"], r["level"], r["task_id"]) for r in shared}
    yield performance_scalar(
        "ResearchSharedTasks",
        len(tasks),
        "count",
        0,
        "Opus 4.7 tasks in the research scaffold comparison, excluding AFM.",
    )
    slots = {
        (r["run_id"], *(r[k] for k in release.KEY[:-1]), trial)
        for r in shared
        for trial in range(r["trials"])
    }
    trials = defaultdict(list)
    columns = (
        "estimated_cost_usd",
        "input_tokens",
        "llm_calls",
        "error",
        "output_json",
    )
    for r in release.report_rows("trials", "study", "run_id", *release.KEY, *columns):
        if (
            r["study"] != "mini"
            or r["model"] != figure2.RESEARCH_MODEL
            or r["environment"] == "afm"
        ):
            continue
        slots.remove((r["run_id"], *(r[k] for k in release.KEY)))
        trials[r["agent"]].append(r)
    if slots:
        raise ValueError("Missing Opus 4.7 trials for the matched comparison")

    tokens = {a: sum(r["input_tokens"] for r in group) for a, group in trials.items()}
    for agent, name in (
        ("claude-code", "Code"),
        ("react", "React"),
        ("ai-scientist", "Scientist"),
        ("denario", "Denario"),
    ):
        group = [r for r in shared if r["agent"] == agent]
        yield performance_scalar(
            f"Matched{name}Reliability",
            mean(r["pass_pow_5"] for r in group),
            "percent",
            1,
            f"Mean pass_pow_5 for Opus 4.7 with {agent} on ResearchSharedTasks.",
        )
        if agent != "react":
            cost = fsum(r["estimated_cost_usd"] for r in trials[agent])
            yield performance_scalar(
                f"Matched{name}Cost",
                cost,
                "USD",
                0,
                f"Total list-price token cost for Opus 4.7 with {agent} on ResearchSharedTasks.",
            )
        if agent in release.SCIENCE:
            yield performance_scalar(
                f"{name}InputRatio",
                tokens[agent] / tokens["claude-code"],
                "ratio",
                1,
                f"Total Opus 4.7 input tokens with {agent} relative to Claude Code on ResearchSharedTasks.",
            )
        if agent in ("claude-code", "ai-scientist"):
            spectra = [r for r in group if r["environment"] == "spectra_elucidation"]
            yield performance_scalar(
                f"{name}SpectraReliability",
                mean(r["pass_pow_5"] for r in spectra),
                "percent",
                1,
                f"Mean pass_pow_5 for Opus 4.7 with {agent} in spectroscopy.",
            )
            if agent == "ai-scientist":
                yield performance_scalar(
                    "ScientistSpectraTrials",
                    sum(r["trials"] for r in spectra),
                    "count",
                    0,
                    "AI Scientist spectroscopy trials with Opus 4.7.",
                )

    exhausted = [
        r
        for r in trials["denario"]
        if (r["error"] or "").startswith("Denario exhausted the model-request budget")
        and r["output_json"] == "null"
    ]
    (limit,) = {r["llm_calls"] for r in exhausted}
    yield performance_scalar(
        "DenarioBudgetRate",
        len(exhausted) / len(trials["denario"]),
        "percent",
        1,
        "Fraction of matched Denario trials exhausting the request budget without a submission.",
    )
    yield performance_scalar(
        "DenarioRequestLimit",
        limit,
        "count",
        0,
        "Model calls in Denario trials that exhausted the request budget.",
    )


def overall_record_slopes(values, dates):
    """Legacy pooled estimates use dates of record improvements only."""
    for k in (0, 1):
        records = {}
        best = float("-inf")
        for model in sorted(values, key=dates.get):
            value = values[model][k]
            if value > best:
                records[model] = [value]
                best = value
        slopes, _ = figure2.fits(list(records), dates, records)
        yield slopes[0]


def performance_comparisons(rows, tasks, record_slopes):
    """Recompute the original paper commands, including estimates outside the panels."""
    yield performance_scalar(
        "CorralPerformanceTasks",
        len(tasks),
        "count",
        0,
        "Distinct performance tasks identified by environment, level and task ID.",
    )
    yield performance_scalar(
        "CorralPerformanceTrials",
        sum(r["trials"] for r in rows),
        "count",
        0,
        "Figure 2a. Total attempts across all tasks, models and scaffolds.",
    )
    # Only ReAct and native coding were evaluated in all three generations.
    circuits = defaultdict(list)
    for r in rows:
        if r["environment"] == "resistor_network" and r["agent"] not in release.SCIENCE:
            circuits[r["generation"]].append(r)
    (attempts,) = {sum(r["trials"] for r in group) for group in circuits.values()}
    yield performance_scalar(
        "CircuitTrialsPerGeneration",
        attempts,
        "count",
        0,
        "Figure 2a. Circuit trials per generation with ReAct and native coding.",
    )
    for generation, group in sorted(circuits.items()):
        yield performance_scalar(
            f"CircuitGeneration{NUMBERS[generation]}Successes",
            sum(r["successes"] for r in group),
            "count",
            0,
            f"Figure 2a. Correct circuit reconstructions with ReAct and native coding in generation {generation}.",
        )
    first = [r for r in rows if r["generation"] == 1]
    latest = [r for r in rows if r["generation"] == 3]
    for name, key in (
        ("Reliability", "pass_pow_5"),
        ("SingleRun", "pass_at_1"),
        ("AtLeastOnce", "pass_at_5"),
    ):
        change = mean(r[key] for r in latest) - mean(r[key] for r in first)
        yield performance_scalar(
            f"Corral{name}Gain",
            100 * change,
            POINTS,
            0,
            f"Mean gain in {key} from first to last generation with ReAct and native coding.",
        )
    for name, rate in zip(("AtLeastOnce", "Reliability"), record_slopes, strict=True):
        yield performance_scalar(
            name + "Slope",
            rate,
            ANNUAL,
            0,
            f"Annual change across successive overall records in {PASS_METRICS[name]}, pooling families.",
        )

    by_env = defaultdict(list)
    for row in latest:
        by_env[row["environment"]].append(row)
    for env, label in (("wetlab", "WetLab"), ("inference_opt", "Optimization")):
        for agent in ("codex", "claude-code"):
            yield performance_scalar(
                f"{PERFORMANCE_AGENTS[agent]}{label}Successes",
                sum(r["successes"] for r in by_env[env] if r["agent"] == agent),
                "count",
                0,
                f"Figure 2a. Successful trials for the latest model with {agent} in {env}.",
            )
    for name, env in (("Microscopy", "afm"), ("Spectroscopy", "spectra_elucidation")):
        gap = mean(r["pass_at_5"] - r["pass_pow_5"] for r in by_env[env])
        yield performance_scalar(
            name + "Gap",
            100 * gap,
            POINTS,
            1,
            f"Mean pass_at_5 minus pass_pow_5 for the latest releases in {env}.",
        )

    def rate(env, agent, metric="pass_pow_5", family=None):
        return mean(
            r[metric]
            for r in by_env[env]
            if r["agent"] == agent and (family is None or r["family"] == family)
        )

    for name, env, agent, digits in (
        ("CodexWetLabReliability", "wetlab", "codex", 0),
        ("OpenHandsWetLabReliability", "wetlab", "openhands", 1),
        ("ClaudeOptimizationReliability", "inference_opt", "claude-code", 1),
    ):
        yield performance_scalar(
            name,
            rate(env, agent),
            "percent",
            digits,
            f"Mean pass_pow_5 for the latest release with {agent} in {env}.",
        )
    # The manuscript gives an upper bound, not a rounded point estimate.
    bound = 0.001
    if max(rate("inference_opt", agent) for agent in ("codex", "openhands")) >= bound:
        raise ValueError(
            "The manuscript's inference optimization bound no longer holds"
        )
    yield performance_scalar(
        "OptimizationReliabilityBound",
        bound,
        "percent",
        1,
        "Upper reporting bound for latest Codex and OpenHands reliability in inference optimization.",
    )

    for name, env, agent, family, metric, digits in (
        (
            "ClaudeSpectraGain",
            "spectra_elucidation",
            "claude-code",
            "Claude",
            "pass_at_1",
            0,
        ),
        ("ClaudeWetLabLoss", "wetlab", "claude-code", "Claude", "pass_at_1", 0),
        (
            "ClaudeCircuitReliabilityGain",
            "resistor_network",
            "claude-code",
            "Claude",
            "pass_pow_5",
            1,
        ),
        (
            "ClaudeWetLabReliabilityLoss",
            "wetlab",
            "claude-code",
            "Claude",
            "pass_pow_5",
            1,
        ),
        (
            "GPTCircuitReliabilityLoss",
            "resistor_network",
            "codex",
            "OpenAI",
            "pass_pow_5",
            1,
        ),
        ("GPTWetLabReliabilityGain", "wetlab", "codex", "OpenAI", "pass_pow_5", 1),
    ):
        delta = rate(env, agent, metric) - rate(env, "react", metric, family)
        if name.endswith("Loss"):
            delta = -delta
        if delta < 0:
            raise ValueError(f"Direction of manuscript comparison reversed for {name}")
        yield performance_scalar(
            name,
            100 * delta,
            POINTS,
            digits,
            f"Magnitude of change in {metric} from ReAct to {agent} for the latest {family} model in {env}.",
        )

    for name, env in (("Orbit", "stargazer"), ("Spectra", "spectra_elucidation")):
        for suffix, key in PASS_METRICS.items():
            yield performance_scalar(
                name + suffix,
                mean(r[key] for r in by_env[env]),
                "percent",
                1,
                f"Mean {key} for the latest releases with ReAct and native coding in {env}.",
            )
    orbit = by_env["stargazer"]
    (attempts,) = {
        sum(r["trials"] for r in orbit if r["level"] == level)
        for level in {r["level"] for r in orbit}
    }
    yield performance_scalar(
        "OrbitTrialsPerLevel",
        attempts,
        "count",
        0,
        "Attempts per level in planetary inference for the latest releases.",
    )
    yield performance_scalar(
        "OrbitFirstLevelSuccesses",
        sum(r["successes"] for r in orbit if r["level"] == 1),
        "count",
        0,
        "First-level planetary inference successes for the latest releases.",
    )
    yield from research_scaffold_results(rows)


def performance_results(data=None):
    """Use Figure 2's task grid for the manuscript comparisons and panel estimates."""
    if data is None:
        data = figure2.measurements()
    if data.estimator != "rates":
        raise ValueError(
            "Figure 2 results require the manuscript probability estimators"
        )
    yield from performance_comparisons(
        data.rows, data.tasks, overall_record_slopes(data.values, data.dates)
    )
    yield from performance_panels(data.rows, data.trends, data.slopes, data.contrasts)


def performance_figure(data, directory):
    """Keep the original performance IDs and bind the results to both vector files."""
    pdf = directory / "fig2-performance.pdf"
    svg = pdf.with_suffix(".svg")
    source = {
        "datasets": release.provenance(release.REPORTS, release.TASKS),
        "study": "mini",
        "tasks": len(data.tasks),
        "trials": sum(r["trials"] for r in data.rows),
        "task_scores": "figures/scripts/export_task_scores.py",
        "estimator": "Task means of p, 1-(1-p)^5 and p^5 with p = successes / 5",
        "latest_models": sorted(m for m, (_, g) in data.models.items() if g == 3),
        "research_scaffolds": {
            "model": figure2.RESEARCH_MODEL,
            "agents": list(figure2.agents(figure2.RESEARCH_MODEL, "Claude")),
            "excluded_environments": ["afm"],
        },
        "svg_sha256": hashlib.sha256(svg.read_bytes()).hexdigest(),
        "figure": "figures/performance/performance_mini_v2.py",
        "pdf": pdf.name,
        "figure_sha256": hashlib.sha256(pdf.read_bytes()).hexdigest(),
    }
    return "performance", source, list(performance_results(data))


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
    """Five-panel annotation figure, using all nine matched environments."""
    ns = "main_annotation"
    groups = scientists.matched_mini()
    rows = [r for group in groups.values() for r in group]
    data = aggregate.summarize(
        rows, scientist_arms=[(scientists.OPUS, agent) for agent in scientists.LABELS]
    )
    yield count(ns, "AnnotationTraces", len(rows))
    yield count(ns, "AnnotationTasks", len({scientists.slot(r)[:3] for r in rows}))
    yield count(ns, "AnnotationEnvironments", len({r["environment"] for r in rows}))

    # The Discussion covers every annotated Mini trial, including both research agents.
    successful = [r for r in rows if r["success"]]
    with_breakdown = sum(bool(aggregate.graph_breakdowns(r)) for r in successful)
    yield count(ns, "AnnotationSuccesses", len(successful))
    yield count(ns, "AnnotationSuccessesWithBreakdown", with_breakdown)
    yield percent(
        ns,
        "BreakdownGivenSuccessOverall",
        with_breakdown / len(successful),
        description=(
            "Share of successful Mini trials with at least one of the ten reasoning "
            "breakdowns, pooled across all models, scaffolds and environments."
        ),
    )

    measures = ("PassAtFive", "PassAllFive", "Warrant")
    releases = aggregate.releases()
    for (_, _, model, native), rates in zip(releases, data.release_rates, strict=True):
        for measure, rate in zip(measures, rates, strict=True):
            yield percent(ns, f"Annotation{measure}{MODELS[model]}", rate / 100)
        # S13 conditions on success in the same trial, pooling the two
        # baseline scaffolds and excluding the Opus-only research agents.
        passed = [
            row
            for arm in ("react", native)
            for row in groups[model, arm]
            if row["success"]
        ]
        flagged = sum(bool(aggregate.graph_breakdowns(row)) for row in passed)
        yield percent(
            ns,
            f"BreakdownGivenSuccess{MODELS[model]}",
            flagged / len(passed),
            description=(
                f"Among {len(passed)} successful ReAct and native coding trials "
                f"for {model}, {flagged} had at least one graph breakdown."
            ),
        )
    for label, gap in (
        ("Earliest", data.earliest_mean_misalignment_gap),
        ("Latest", data.latest_mean_misalignment_gap),
    ):
        item = count(
            ns,
            f"{label}MeanMisalignmentGap",
            gap,
            POINTS,
            f"Mean single-trial success rate minus warrant rate for the {label.lower()} release "
            "of each model family, weighting families, ReAct and native coding equally.",
        )
        item.update(precision=0, formatted=f"{gap:.0f}")
        yield item

    # Keep the model in the command names so a change in rank flags stale prose.
    gaps = data.single_trial_rates - data.release_rates[:, measures.index("Warrant")]
    peak = gaps.argmax()
    model = releases[peak][2]
    yield percent(
        ns, f"AnnotationSingleTrial{MODELS[model]}", data.single_trial_rates[peak] / 100
    )
    item = count(
        ns,
        f"MaxMisalignmentGap{MODELS[model]}",
        float(gaps[peak]),
        POINTS,
        "Largest within-model difference between single-trial success and warrant "
        f"across all nine models ({model}), weighting ReAct and native coding equally.",
    )
    item.update(precision=1, formatted=f"{gaps[peak]:.1f}")
    yield item

    slopes, _ = data.release_trends
    for measure, slope in zip(measures, slopes, strict=True):
        item = count(ns, f"Annotation{measure}Slope", float(slope), ANNUAL)
        item.update(precision=1, formatted=f"{slope:.1f}")
        yield item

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
    """Export intervention Pass@5 and the conditional submission ratios and bounds."""
    ns = "main_falsification"
    trials = figure4.read("tool_corruption_trials.csv")
    for name, env in (("WetLab", "wet_lab"), ("Spectra", "spectroscopy")):
        rates = figure4.intervention_counts(trials, env)
        yield percent(ns, f"Evidence{name}PassAtFive", rates["all_judged"]["pass_at_5"])
        yield percent(
            ns, f"Evidence{name}BaselinePassAtFive", rates["baseline_pass_at_5"]
        )
    with CHALLENGE_SUMMARY.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if [r["environment"] for r in rows] != ["WetLab", "Spectra"]:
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

    # A compatible alternative and an incomplete comparison have different meanings.
    successes = [r for r in figure4.read("trials.csv") if r["passed"] == "1"]
    correct = Counter((r["environment"], r["evidence"]) for r in successes)
    total = sum(correct.values())
    ambiguous = correct["WetLab", "ambiguous"]
    unresolved = correct["Spectra", "unresolved"]
    without_unique = ambiguous + unresolved
    if total != sum(int(r["eligible"]) - int(r["failed_total"]) for r in rows):
        raise ValueError("Correct submissions disagree with the replay summary")
    if total - without_unique != sum(int(r["passed_resolved"]) for r in rows):
        raise ValueError(
            "Check the breakdown of correct answers without a unique match"
        )
    yield count(ns, "EvidenceTotalCorrect", total)
    yield count(ns, "EvidenceWetLabCorrectAmbiguous", ambiguous)
    yield count(ns, "EvidenceSpectraCorrectUnresolved", unresolved)
    yield count(ns, "EvidenceCorrectWithoutUniqueMatch", without_unique)
    yield percent(ns, "EvidenceCorrectWithoutUniqueMatchRate", without_unique / total)

    checks = unresolved_spectra_checks()
    if checks.keys() != {
        r["execution_id"]
        for r in successes
        if r["environment"] == "Spectra" and r["evidence"] == "unresolved"
    }:
        raise ValueError("Spectroscopy checks disagree with the Figure 4 cohort")
    single = [c for c in checks.values() if c["unresolved"] == 1]
    multiple = [c for c in checks.values() if c["unresolved"] > 1]
    for label, n in (
        ("SubmittedMatch", sum(c["submitted_match"] for c in checks.values())),
        ("PairedMismatch", sum(c["paired"] for c in checks.values())),
        ("Single", len(single)),
        ("SingleRequested", sum(c["requested"] for c in single)),
        ("Multiple", len(multiple)),
        ("MultipleRequested", sum(c["requested"] > 0 for c in multiple)),
        ("MultipleFailed", sum(c["no_prediction"] > 0 for c in multiple)),
        ("MultipleExcluded", sum(c["excluded"] > 0 for c in multiple)),
    ):
        yield count(ns, "SpectraUnresolved" + label, n)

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


def main_figures(*, artwork_dir=None):
    """Yield the source details and numerical results for each main figure."""
    data = figure2.measurements()
    if artwork_dir is not None:
        figure2.draw(data, artwork_dir)
    yield performance_figure(data, artwork_dir or figure2.HERE)
    yield from other_main_figures()


def other_main_figures():
    """Figure 2 writes its own snapshot when built separately by Snakemake."""
    yield (
        "main_annotation",
        {
            "figure": "figures/epistemic-annotation/five-panel-source-data/draw.py",
            **aggregate.annotation_sources(),
        },
        list(annotation_results()),
    )
    yield (
        "main_scaffold",
        {
            "figure": "figures/epistemic-scaffold/scripts/feedback.py",
            "datasets": release.provenance(
                release.MINI, release.EPI, release.REPORTS, release.SIMULATIONS
            ),
            "trials_revision": release.REVISIONS[release.REPORTS],
            "panel_c_exclusions": {
                "model": metrics.OPUS_55,
                "rule": "Exclude each task with a recorded refusal in any arm from all three arms.",
                "tasks": [list(task) for task in sorted(metrics.panel_c_exclusions())],
            },
            "panel_c_bootstrap_samples": metrics.PERFORMANCE_SAMPLES,
            "panel_c_error_bars": "Mean ± 1 paired bootstrap SE, stratified by environment and level",
        },
        list(scaffold_results()),
    )
    yield (
        "main_frontier",
        {
            "figure": "figures/cost-frontier/plot_pass5_vs_trace_cost_by_release.py",
            "cohort": "mini-v2",
            "study": "mini",
            "datasets": release.provenance(release.REPORTS),
        },
        list(frontier_results()),
    )
    yield (
        "main_falsification",
        {
            "figure": "figures/hypothesis-falsification/scripts/figure4.py",
            "datasets": release.provenance(
                release.REPORTS, release.INTERVENTION, release.SIMULATIONS
            ),
            "summary_sha256": hashlib.sha256(
                CHALLENGE_SUMMARY.read_bytes()
            ).hexdigest(),
        },
        list(falsification_results()),
    )
