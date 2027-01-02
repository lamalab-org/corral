"""Numerical-only repairs and sensitivity analyses requiring separate estimators."""

import json
from itertools import combinations

import pandas as pd
from analysis.hypothesis_falsification.trajectory import write_csv
from corral_psychometrics.score import observed_in_spec, validate_syntax

from . import OUT
from .counterfactual import check, fit, frames, numeric, run_task
from .originals import params, submissions
from .panel import BIAS, COR, GROUP, HS, POP, REP


def projected(text, short):
    """Threshold a rotated measurement structure, then refit a free CFA.

    This is a separate sensitivity model, not an ESEM submission or a fit with
    data-estimated coefficients passed off as fixed.
    """
    load = pd.DataFrame(json.loads(text)).T
    groups = {"G": list(load.index)}
    for k in load.columns:
        if k == "G":
            continue
        members = list(load.index[load[k].abs() >= 0.30])
        if len(members) >= 2:
            groups["S" + k] = members
    spec = [f"{k} =~ " + "+".join(v) for k, v in groups.items()]
    spec.extend(f"{a} ~~ 0*{b}" for a, b in combinations(groups, 2))
    if short in (BIAS, REP):
        spec.extend(f"{k} ~ gender" for k in groups)
    return "\n".join(spec)


def main():
    rows = [
        r
        for r in submissions()
        if r["trace"] == "ordered" and not r["passed"] and isinstance(r["answer"], dict)
    ]
    ds = pd.read_csv(OUT / "diagnostics.csv")
    es = ds[ds.model == "bifactor_ESEM_measurement"]
    corrections = []
    validation = []
    for task in sorted({r["task_id"] for r in rows}):
        short = task[:10]
        trials = [r for r in rows if r["task_id"] == task]
        env = params(task)
        samples = frames(task)
        if short in (HS, GROUP, COR):
            for r in trials:
                a = r["answer"]
                output = {
                    "execution_id": r["execution_id"],
                    "task_id": task,
                    "numbers_only": 0,
                }
                corrections.append(output)
                try:
                    known = env["syntax_whitelist"]
                    s = validate_syntax(
                        a.get("model_syntax", ""), known["items"], known["max_factors"]
                    )
                    if set(observed_in_spec(s, known["items"])) != set(env["items"]):
                        output["status"] = "different_variables"
                        continue
                    models = {
                        ds: fit(s, x, items)[0] for ds, (x, items) in samples.items()
                    }
                    changed = numeric(short, s, models, env["items"])
                    if not changed:
                        output["status"] = "no_matching_estimates"
                        continue
                    test = check(task, {**a, **changed})
                    output.update(
                        numbers_only=int(test["score_binary"]), status=test["reason"]
                    )
                except (KeyError, ValueError, TypeError) as err:
                    output["status"] = type(err).__name__
        specs = {
            r.dataset: projected(r.loadings, short)
            for r in es[es.task_id == task].itertuples()
        }
        if short == POP:
            obj = check(task, {"models": specs, "classifications": {}})
            for label, spec in specs.items():
                validation.append(
                    {
                        "task_id": task,
                        "dataset": label,
                        "syntax": spec.replace("\n", " | "),
                        "component_pass": int(
                            obj["checks_vector"]["model_" + label] == "PASS"
                        ),
                    }
                )
        else:
            spec = specs["data"]
            _, counter = run_task(
                task, {"projected": ("ESEM_projection", spec, "derived")}, trials, {}
            )
            validation.append(
                {
                    "task_id": task,
                    "dataset": "data",
                    "syntax": spec.replace("\n", " | "),
                    "any_passes": len(
                        {r["execution_id"] for r in counter if r["passed"]}
                    ),
                }
            )
    write_csv(OUT / "estimate_only.csv", corrections)
    write_csv(OUT / "esem_projection.csv", validation)


if __name__ == "__main__":
    main()
