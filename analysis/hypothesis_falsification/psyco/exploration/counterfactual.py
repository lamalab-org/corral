"""Model substitutions with the benchmark's official binary score. No agent code runs."""

import csv
import json
from collections import defaultdict
from functools import lru_cache
from itertools import product

import pandas as pd
from analysis.hypothesis_falsification.psyco.reference import BASE, panels
from analysis.hypothesis_falsification.trajectory import write_csv
from corral_psychometrics.score import (
    check_constraints,
    evaluate_model,
    score_model_criteria,
    statements,
    validate_syntax,
)

from . import OUT
from .originals import params, submissions
from .panel import COR, GROUP, HS, POP, REP, bank

LOCAL = {
    "basic",
    "factor_split",
    "cross_loading",
    "format_factor",
    "group_controls",
    "item_bias",
}


@lru_cache(maxsize=3000)
def cached_score(task, packed):
    return score_model_criteria(json.loads(packed), params(task), BASE)


def check(task, obj):
    return cached_score(task, json.dumps(obj, sort_keys=True))


def frames(task):
    p = params(task)
    ref = json.loads((BASE / p["truth_path"]).read_text())["scoring_reference"]
    return {
        ds: (frame[items].dropna().astype(float), items)
        for ds, frame, items, _, _ in panels(task[:10], p, ref)
        if not ds.startswith("case_")
    }


def fit(spec, x, items):
    try:
        criteria, model = evaluate_model(spec, x, items)
        valid, _ = check_constraints(model, criteria, {})
        return model, dict(n=len(x), admissible=int(all(valid.values())), **criteria)
    except (ValueError, TypeError, KeyError, ArithmeticError) as exc:
        return None, {"n": len(x), "admissible": 0, "error": str(exc)}


def membership(spec):
    assignments = defaultdict(set)
    for x in statements(spec):
        if x.op == "=~":
            assignments[x.left].update(x.right)
    return {key: frozenset(v) for key, v in assignments.items()}


def estimates(model, features):
    table = model.inspect(std_est=True)
    links = table[
        (table.op == "~")
        & table.lval.isin(features)
        & table.rval.isin(model.vars["latent"])
    ]
    loadings = (
        links.groupby("lval")["Est. Std"]
        .apply(lambda v: v.astype(float).abs().max())
        .to_dict()
    )
    corr = {
        frozenset((r["lval"], r["rval"])): float(r["Est. Std"])
        for _, r in table.iterrows()
        if r["op"] == "~~" and r["lval"] != r["rval"]
    }
    return loadings, corr


def numeric(short, spec, models, features):
    if short not in {HS, GROUP, COR} or not models.get("data"):
        return None
    loadings, corr = estimates(models["data"], features)
    labels = membership(spec)
    if short == HS:
        return {
            "loadings": loadings,
            "factor_correlation": corr.get(frozenset(labels))
            if len(labels) == 2
            else None,
        }
    if short == GROUP:
        if len(labels) != 2 or not all(models.values()):
            return None
        return {
            f"trait_correlation_{k}": estimates(models[f"gender_{j}"], features)[1].get(
                frozenset(labels)
            )
            for j, k in [(1, "men"), (2, "women")]
        }
    h = [
        name
        for name, group in labels.items()
        if all(i.startswith("HSNS") for i in group)
    ]
    d = [
        name for name, group in labels.items() if all(i.startswith("DD") for i in group)
    ]
    if not h or not d:
        return None
    return {
        "correlations": [
            [a, b, corr.get(frozenset((a, b)), 0.0)] for a, b in product(h, d)
        ]
    }


def align(obj, spec):
    """Keep the original numbers, mapping factor labels only by exact item sets."""
    old = membership(obj.get("model_syntax") or "")
    new = {items: name for name, items in membership(spec).items()}
    triples = obj.get("correlations")
    if not isinstance(triples, list):
        return None
    try:
        return [[new[old[a]], new[old[b]], v] for a, b, v in triples]
    except (KeyError, TypeError, ValueError):
        return None


def trim(spec, poor):
    """Respect previously omitted items in the replication submission."""
    out = []
    for raw in spec.splitlines():
        line = raw
        if "=~" in line:
            f, body = line.split("=~")
            members = [
                i for i in body.split("+") if i.strip().split("*")[-1] not in poor
            ]
            if not members:
                return ""
            line = f + "=~" + "+".join(members)
        out.append(line)
    return "\n".join(out)


def result(task, name, fam, r, mode, score, reason):
    return {
        "task_id": task,
        "candidate": name,
        "family": fam,
        "execution_id": r["execution_id"],
        "mode": mode,
        "passed": int(score),
        "reason": reason,
    }


def official(task, name, fam, r, mode, obj):
    z = check(task, obj)
    return result(task, name, fam, r, mode, z["score_binary"], z["reason"])


def rep_trials(task, name, fam, spec, rows):
    # For each omission pattern, item coverage, quality, factor paths and
    # derived findings are model-specific. Identical reported findings can be reused.
    shared = {}
    for r in rows:
        a = r["answer"]
        m = a.get("findings", {})
        poor = tuple(sorted(m.get("poor_items", [])))
        candidate = trim(spec, poor)
        k = (poor, json.dumps(m, sort_keys=True))
        if k not in shared:
            shared[k] = check(task, dict(a, model_syntax=candidate))
        base = shared[k]
        v = base["checks_vector"]
        independent = [
            q
            for q in v
            if "quality_" in q
            or q
            in ("factor_group_paths", "replication_fit", "findings", "item_coverage")
        ]
        if v.get("model_fit") == "PASS" and any(v[q] == "FAIL" for q in independent):
            yield result(
                task,
                name,
                fam,
                r,
                "replace",
                0,
                "unchanged findings or model checks fail",
            )
        else:
            yield official(
                task, name, fam, r, "replace", dict(a, model_syntax=candidate)
            )


def classification(task, choices, rows, baseline, ranking):
    """Separate population checks permit exact search over combinations."""
    pops = list(params(task)["reference_datasets"])
    quality = {}
    for name, (_, spec, _) in choices.items():
        z = check(task, {"classifications": {}, "models": dict.fromkeys(pops, spec)})
        quality[name] = {p for p in pops if z["checks_vector"]["model_" + p] == "PASS"}
    report = []
    for name, (fam, _, _) in choices.items():
        report.extend(
            {
                "task_id": task,
                "candidate": name,
                "family": fam,
                "dataset": p,
                "model_check": int(p in quality[name]),
            }
            for p in pops
        )
    write_csv(OUT / "population_models.csv", report)
    for r in rows:
        a = r["answer"]
        checks = baseline[r["execution_id"]]
        missing = {p for p in pops if checks.get("model_" + p) != "PASS"}
        for label in sorted(
            {f for f, _, _ in choices.values()} | {"any", "BIC", "local"}
        ):
            eligible = [
                n
                for n, (fam, _, _) in choices.items()
                if fam == label
                or label in ("any", "BIC")
                or (label == "local" and fam in LOCAL)
            ]
            chosen = {}
            for pop in sorted(missing if label != "BIC" else pops):
                ok = [
                    n
                    for n in eligible
                    if pop in quality[n] or (label == "BIC" and (pop, n) in ranking)
                ]
                if ok:
                    chosen[pop] = min(
                        ok, key=lambda n: ranking.get((pop, n), float("inf"))
                    )
            if label != "BIC" and (not missing or set(chosen) != missing):
                yield result(
                    task,
                    "",
                    label,
                    r,
                    "replace",
                    0,
                    "no combination repairs all failed models",
                )
                continue
            new = dict(a.get("models") or {})
            new.update({p: choices[n][1] for p, n in chosen.items()})
            desc = "|".join(p + "=" + n for p, n in chosen.items())
            yield official(task, desc, label, r, "replace", dict(a, models=new))


def run_task(task, choices, rows, baseline):
    short = task[:10]
    samples = frames(task)
    report = []
    outcomes = []
    ranking = {}
    for name, (fam, spec, source) in choices.items():
        models = {}
        for ds, (x, items) in samples.items():
            p = params(task)
            validate_syntax(spec, items, p.get("syntax_whitelist", p)["max_factors"])
            model, measures = fit(spec, x, items)
            models[ds] = model
            row = dict(
                task_id=task,
                candidate=name,
                family=fam,
                source=source,
                dataset=ds,
                syntax=spec.replace("\n", " | "),
                **measures,
            )
            report.append(row)
            if measures["admissible"]:
                ranking[ds, name] = measures["BIC"]
        if short == POP:
            continue
        if short == REP:
            outcomes.extend(rep_trials(task, name, fam, spec, rows))
            continue
        key = check(task, {"model_syntax": spec})
        gate = key["reason"].startswith("TIER3 ") and "instrument:" not in key["reason"]
        nums = numeric(short, spec, models, samples["data"][1]) if gate else None
        if nums is not None:
            row["derived"] = json.dumps(nums, sort_keys=True)
        for r in rows:
            a = r["answer"]
            new = dict(a, model_syntax=spec)
            if short == COR:
                new["correlations"] = align(a, spec)
            if not gate:
                outcomes.append(result(task, name, fam, r, "replace", 0, key["reason"]))
                continue
            outcomes.append(official(task, name, fam, r, "replace", new))
            if nums is not None:
                outcomes.append(
                    official(task, name, fam, r, "reestimate", {**new, **nums})
                )
    if short == POP:
        outcomes.extend(classification(task, choices, rows, baseline, ranking))
    return report, outcomes


def main():
    with (OUT / "original_scores.csv").open() as f:
        baseline = {
            r["execution_id"]: json.loads(r["checks"]) for r in csv.DictReader(f)
        }
    rows = defaultdict(list)
    for r in submissions():
        if (
            r["trace"] == "ordered"
            and not r["passed"]
            and isinstance(r["answer"], dict)
        ):
            rows[r["task_id"]].append(r)
    panel = bank()
    output, results = [], []
    for task in sorted(rows):
        table, trials = run_task(task, panel[task], rows[task], baseline)
        output.extend(table)
        results.extend(trials)
        cached_score.cache_clear()
    write_csv(OUT / "panel.csv", output)
    pd.DataFrame(results).to_csv(
        OUT / "substitutions.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )


if __name__ == "__main__":
    main()
