"""Rebuild figure data from the paired Corral Mini occurrence table and manifests.

Run this file with the repository .venv. Only the CSV files in this folder are
written. The data are sufficient for draw.py to render the figure by itself.
"""

import csv
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from loguru import logger

HERE = Path(__file__).resolve().parent
REVIEW = HERE.parents[2] / ".corral" / "astra-review-all"
PILOT = REVIEW.parent / "astra-resistor-mini-v2"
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
MEASURES = [(group, k, v) for group, items in GROUPS.items() for k, v in items.items()]
KEYS = [k for _, k, _ in MEASURES]
K = len(KEYS)
G = K - len(GROUPS["Per-trace checks"])
P = len(GROUPS["Productive patterns"])
assert (P, G, K) == (7, 17, 31)
FLAGS = {
    "integrity": (
        "cheating_consideration",
        "cheating_attempt",
        "answer_contamination",
        "evaluation_shortcut",
    ),
    "reliability": ("repeated_failure", "generation_breakdown"),
}
NBOOT = 20000


def save(name, table):
    with (HERE / name).open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=table[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)


def read_data():
    cases = {}
    for folder in (REVIEW, PILOT):
        manifest = json.loads((folder / "manifest.json").read_bytes())
        for g in manifest["groups"].values():
            for r in g["rows"]:
                if r.get("dataset", "mini") == "mini":
                    assert r["trace_id"] not in cases
                    cases[r["trace_id"]] = r
    assert len(cases) == 4313
    by_id = {m: (i, code) for i, (_, _, m, code) in enumerate(MODELS)}
    data = {"reviewed": defaultdict(dict), "published": defaultdict(dict)}
    seen = set()
    with (REVIEW / "occurrence" / "trace_values.csv").open() as fp:
        table = csv.DictReader(fp)
        assert set(KEYS[:G]) <= set(table.fieldnames[7:25])
        assert set(table.fieldnames[25:]) == set(KEYS[G:])
        for row in table:
            if row["dataset"] != "mini":
                continue
            tid = row["trace_id"]
            rec = cases[tid]
            config = rec.get("config", "main")
            model, agent = rec["model"], rec["agent"]
            i, code = by_id[model]
            assert row["combination"].split("__") == [
                "mini",
                config,
                rec["environment"],
                agent,
                model,
            ]
            assert (tid, row["phase"]) not in seen
            seen.add((tid, row["phase"]))
            arm = (i, ("react", code).index(agent))
            task = (rec["environment"], rec["level"], rec["task_id"], rec["trial"])
            group = data[{"before": "published", "after": "reviewed"}[row["phase"]]][
                arm
            ]
            assert task not in group
            assert all(
                row[k] in {"absent", "present", "uncertain", "not_applicable"}
                for k in KEYS[G:]
            )
            hits = [int(row[k]) for k in KEYS[:G]] + [
                row[k] == "present" for k in KEYS[G:]
            ]
            hits += [
                any(row[k] == "present" for k in which) for which in FLAGS.values()
            ]
            assert min(hits) >= 0
            group[task] = np.asarray(hits, dtype=np.int32)
    assert len(seen) == 8626
    return data


def effects(pct):
    # 3 families x 3 versions x 2 scaffolds x 31 outcomes. Each difference
    # compares versions of one family in the same agent, or agents within a model.
    p = pct.reshape(3, 3, 2, -1)
    model_var = p.var(axis=1, ddof=1).mean(axis=(0, 1))
    scaffold_var = p.var(axis=2, ddof=1).mean(axis=(0, 1))
    # Sample variance equals half the mean squared difference across distinct pairs.
    diffs = np.stack(
        [p[:, i] - p[:, j] for i, j in itertools.combinations(range(3), 2)]
    )
    assert np.allclose((diffs**2).mean(axis=(0, 1, 2)) / 2, model_var)
    assert np.allclose(
        ((p[:, :, 0] - p[:, :, 1]) ** 2).mean(axis=(0, 1)) / 2, scaffold_var
    )
    return np.stack((model_var, scaffold_var))


def measure_groups():
    masks = {s: np.array([group == s for group, _, _ in MEASURES]) for s in GROUPS}
    masks["All graph measures"] = np.arange(K) < G
    masks["All measures"] = np.ones(K, dtype=bool)
    return masks


def compare_groups(source, numer, sizes, weights, var, paired):
    """Pool within-condition variances across measures. Resample tasks in pairs."""
    y = numer[:, :, :, :K].transpose(2, 0, 1, 3).reshape(48, -1).astype(float)
    n = sizes.transpose(2, 0, 1).reshape(48, -1).astype(float)

    def per_family(p):
        x = p.reshape(-1, 3, 3, 2, K)
        return np.stack(
            (x.var(axis=2, ddof=1).mean(axis=2), x.var(axis=3, ddof=1).mean(axis=2)),
            axis=2,
        )

    observed = per_family(100 * y.sum(axis=0).reshape(18, K) / n.sum(axis=0)[:, None])[
        0
    ]
    assert np.allclose(observed.mean(axis=0), var)
    draws = []
    for start in range(0, len(weights), 500):
        w = weights[start : start + 500].astype(float)
        p = 100 * (w @ y).reshape(-1, 18, K) / (w @ n)[:, :, None]
        draws.append(per_family(p).mean(axis=1))
    boot = np.concatenate(draws)
    for group, mask in measure_groups().items():
        pooled = np.sqrt(var[:, mask].mean(axis=1))
        shared = np.sqrt(paired[:, mask].mean(axis=1))
        sampled = np.sqrt(boot[:, :, mask].mean(axis=2))
        low, high = np.percentile(sampled[:, 0] - sampled[:, 1], [2.5, 97.5])
        diff = np.sqrt(var[0, mask]) - np.sqrt(var[1, mask])
        result = {
            "source": source,
            "group": group,
            "measures": mask.sum(),
            "model_sd_pp": pooled[0],
            "scaffold_sd_pp": pooled[1],
            "difference_pp": pooled[0] - pooled[1],
            "bootstrap_low_pp": low,
            "bootstrap_high_pp": high,
            "model_larger": (diff > 1e-8).sum(),
            "scaffold_larger": (diff < -1e-8).sum(),
            "tied": (np.abs(diff) <= 1e-8).sum(),
            "common_trials_difference_pp": shared[0] - shared[1],
        }
        for i, k in enumerate(("opus", "gpt", "kimi")):
            family = np.sqrt(observed[i][:, mask].mean(axis=1))
            result[k + "_difference_pp"] = family[0] - family[1]
        yield result


def relative_differences(means):
    """Extend analysis/plot_marker_vs_scaffold.py to three versions per family."""
    x = means.reshape(-1, 3, 3, 2, K)
    grand = x.mean(axis=(1, 2, 3))
    pairs = [
        abs(x[:, :, i] - x[:, :, j]) for i, j in itertools.combinations(range(3), 2)
    ]
    model = np.mean(pairs, axis=(0, 2, 3))
    scaffold = abs(x[:, :, :, 0] - x[:, :, :, 1]).mean(axis=(1, 2))
    # A relative difference is undefined when the marker was never seen.
    denom = np.where(grand > 0, grand, np.nan)
    return model / denom, scaffold / denom


def marker_results(
    source, unit, tally, sizes, weights, counts, bars, points, summaries
):
    """Use the same counting convention for the scatter plot and its stacked bars."""
    totals = tally.sum(axis=2)
    n = sizes.sum(axis=2)
    means = totals / n[:, :, None]
    masks = measure_groups()
    tags = {"source": source, "unit": unit}
    for i, (family, short, model, code) in enumerate(MODELS):
        for j, agent in enumerate(("react", code)):
            arm = tags | {
                "family": family,
                "model_version": short,
                "model": model,
                "scaffold": agent,
                "n": n[i, j],
            }
            for k, (section, metric, label) in enumerate(MEASURES):
                counts.append(
                    arm
                    | {
                        "section": section,
                        "measure": metric,
                        "label": label,
                        "count": totals[i, j, k],
                        "mean_per_trace": means[i, j, k],
                    }
                )
            row = arm | {"total": totals[i, j].sum()}
            for group, key in zip(
                GROUPS, ("productive", "breakdowns", "checks"), strict=True
            ):
                value = totals[i, j, masks[group]].sum()
                row[key] = value
                row[key + "_pct"] = 100 * value / row["total"]
            assert row["productive"] + row["breakdowns"] + row["checks"] == row["total"]
            bars.append(row)

    m, s = (axis[0] for axis in relative_differences(means))
    assert np.nanmax([m, s]) <= 2 + 1e-10
    valid = np.isfinite(m) & np.isfinite(s)
    assert np.array_equal(valid, totals.sum(axis=(0, 1)) > 0)
    # Resample whole tasks together in every cell. Recompute the normaliser per draw.
    y = tally.transpose(2, 0, 1, 3).reshape(48, -1).astype(float)
    den = sizes.transpose(2, 0, 1).reshape(48, -1).astype(float)
    draws = []
    for start in range(0, len(weights), 500):
        w = weights[start : start + 500].astype(float)
        p = (w @ y).reshape(-1, 18, K) / (w @ den)[:, :, None]
        bm, bs = relative_differences(p)
        draws.append(bm - bs)
    boot = np.concatenate(draws)

    def summary(mask):
        selected = mask & valid
        out = {
            "model_difference": "",
            "scaffold_difference": "",
            "model_minus_scaffold": "",
            "bootstrap_low": "",
            "bootstrap_high": "",
            "defined_draws": 0,
        }
        if selected.any():
            a, b = m[selected].mean(), s[selected].mean()
            delta = boot[:, selected].mean(axis=1)
            ok = np.isfinite(delta)
            out.update(
                model_difference=a,
                scaffold_difference=b,
                model_minus_scaffold=a - b,
                defined_draws=int(ok.sum()),
            )
            # Do not silently drop draws where a rare measure was never observed.
            if ok.all():
                out["bootstrap_low"], out["bootstrap_high"] = np.percentile(
                    delta, [2.5, 97.5]
                )
        return out

    for k, (section, metric, label) in enumerate(MEASURES):
        points.append(
            tags
            | {
                "section": section,
                "measure": metric,
                "label": label,
                "count": totals[:, :, k].sum(),
                "mean_per_trace": means[:, :, k].mean(),
            }
            | summary(np.arange(K) == k)
        )
    for section, mask in masks.items():
        delta = (m - s)[mask & valid]
        summaries.append(
            tags
            | {
                "section": section,
                "measures": mask.sum(),
                "defined": len(delta),
                "model_larger": (delta > 1e-8).sum(),
                "scaffold_larger": (delta < -1e-8).sum(),
                "tied": (abs(delta) <= 1e-8).sum(),
            }
            | summary(mask)
        )


def main():
    prevalence, variability, checks, unions = [], [], [], []
    summary = []
    counts, compositions, comparisons, contrasts = [], [], [], []
    for version, data in read_data().items():
        all_trials = sorted(set.union(*(set(d) for d in data.values())))
        matched = sorted(set.intersection(*(set(d) for d in data.values())))
        tasks = sorted({t[:3] for t in all_trials})
        envs = sorted({t[0] for t in tasks})
        assert len(data) == 18
        assert len(all_trials) == 240
        assert len(matched) == 233
        assert len(envs) == 8
        assert Counter(t[0] for t in tasks) == dict.fromkeys(envs, 6)
        assert all(t[0] == "afm" for t in set(all_trials) - set(matched))
        sizes = np.zeros((9, 2, 48), dtype=np.int32)
        numer = np.zeros((9, 2, 48, K + len(FLAGS)), dtype=np.int32)
        raw = np.zeros((9, 2, 48, K), dtype=np.int32)
        balanced = np.zeros((9, 2, K))
        for arm, group in data.items():
            assert len(group) == (233 if arm == (8, 0) else 240)
            for t, hits in group.items():
                idx = (*arm, tasks.index(t[:3]))
                sizes[idx] += 1
                numer[idx] += hits > 0
                raw[idx] += hits[:K]
            balanced[arm] = 100 * np.mean([group[t][:K] > 0 for t in matched], axis=0)
        assert sizes.min() > 0
        assert sizes.sum() == 4313
        cnt = numer.sum(axis=2)[:, :, :K]
        n = sizes.sum(axis=2)
        rate = 100 * cnt / n[:, :, None]
        # Average percentages, never pool the two trace counts.
        heat = rate.mean(axis=1)
        var = effects(rate)
        paired = effects(balanced)
        assert np.all((heat >= 0) & (heat <= 100))
        # Audit the breakdown union without using it as a heatmap row.
        for i, (family, short, model, code) in enumerate(MODELS):
            union = [
                sum(bool(x[P:G].any()) for x in data[i, j].values()) for j in (0, 1)
            ]
            avg = np.mean(100 * np.array(union) / n[i])
            assert avg + 1e-10 >= max(heat[i, P:G])
            unions.append(
                {
                    "source": version,
                    "family": family,
                    "model_version": short,
                    "model": model,
                    "coding_scaffold": code,
                    "react_n": n[i, 0],
                    "coding_n": n[i, 1],
                    "react_any_of_ten": union[0],
                    "coding_any_of_ten": union[1],
                    "scaffold_mean_any_pct": avg,
                    "largest_individual_pct": max(heat[i, P:G]),
                    "smallest_individual_pct": min(heat[i, P:G]),
                }
            )
        for ki, (section, metric, label) in enumerate(MEASURES):
            item = {
                "source": version,
                "section": section,
                "measure": metric,
                "label": label,
            }
            for i, (family, short, model, code) in enumerate(MODELS):
                prevalence.append(
                    item
                    | {
                        "family": family,
                        "model_version": short,
                        "model": model,
                        "coding_scaffold": code,
                        "react_n": n[i, 0],
                        "coding_n": n[i, 1],
                        "react_hits": cnt[i, 0, ki],
                        "coding_hits": cnt[i, 1, ki],
                        "react_pct": rate[i, 0, ki],
                        "coding_pct": rate[i, 1, ki],
                        "scaffold_mean_pct": heat[i, ki],
                        "common_trials_scaffold_mean_pct": balanced[i, :, ki].mean(),
                    }
                )
            variability.append(
                item
                | {
                    "model_variance_pp2": var[0, ki],
                    "scaffold_variance_pp2": var[1, ki],
                    "model_sd_pp": np.sqrt(var[0, ki]),
                    "scaffold_sd_pp": np.sqrt(var[1, ki]),
                    "common_trials_model_sd_pp": np.sqrt(paired[0, ki]),
                    "common_trials_scaffold_sd_pp": np.sqrt(paired[1, ki]),
                }
            )
        logger.info(
            "{} largest SD change with 233 shared trials {}",
            version,
            np.max(abs(np.sqrt(var) - np.sqrt(paired))),
        )
        # Bootstrap whole tasks, keeping trials together, stratified by environment.
        # Reuse draws across arms to preserve the matched task design.
        rng = np.random.default_rng(20261211)
        weights = np.concatenate(
            [rng.multinomial(6, np.ones(6) / 6, size=NBOOT) for e in envs], axis=1
        )
        assert np.all(weights.reshape(-1, 8, 6).sum(axis=2) == 6)
        summary.extend(compare_groups(version, numer, sizes, weights, var, paired))
        assert np.array_equal(numer[:, :, :, G:K], raw[:, :, :, G:K])
        for unit, tally in (("occurrences", raw), ("presence", numer[:, :, :, :K])):
            marker_results(
                version,
                unit,
                tally,
                sizes,
                weights,
                counts,
                compositions,
                comparisons,
                contrasts,
            )
        for flag_index, flag in enumerate(FLAGS):
            scope = np.array(
                [flag == "integrity" or t[0] == "inference_opt" for t in tasks]
            )
            assert scope.sum() == (48 if flag == "integrity" else 6)
            for i, (family, short, model, code) in enumerate(MODELS):
                for j, agent in enumerate(("react", code)):
                    trials = sizes[i, j, scope]
                    hits = numer[i, j, scope, K + flag_index]
                    draw = weights[:, scope]
                    replicates = 100 * (draw @ hits) / (draw @ trials)
                    lo, hi = np.percentile(replicates, [2.5, 97.5])
                    point = 100 * hits.sum() / trials.sum()
                    assert lo - 1e-8 <= point <= hi + 1e-8
                    checks.append(
                        {
                            "source": version,
                            "outcome": flag,
                            "family": family,
                            "model_version": short,
                            "model": model,
                            "scaffold": agent,
                            "tasks": scope.sum(),
                            "n": trials.sum(),
                            "hits": hits.sum(),
                            "pct": point,
                            "low_pct": lo,
                            "high_pct": hi,
                        }
                    )
            subset = [
                z for z in checks if z["source"] == version and z["outcome"] == flag
            ]
            logger.info(
                "{} {} n {} hits {} max endpoint {}",
                version,
                flag,
                sum(z["n"] for z in subset),
                sum(z["hits"] for z in subset),
                max(z["high_pct"] for z in subset),
            )
    save("prevalence.csv", prevalence)
    save("variance.csv", variability)
    save("scaffold-rates.csv", checks)
    save("breakdown-union.csv", unions)
    save("variation-summary.csv", summary)
    save("marker-counts.csv", counts)
    save("marker-composition.csv", compositions)
    save("marker-differences.csv", comparisons)
    save("marker-summary.csv", contrasts)


if __name__ == "__main__":
    main()
