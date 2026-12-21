"""Refit submitted model specifications on the fixed analysis rows for each sample."""

import csv
import json
from collections import defaultdict

from analysis.hypothesis_falsification.trajectory import write_csv
from corral_psychometrics.score import (
    check_constraints,
    evaluate_model,
    observed_in_spec,
    validate_syntax,
)

from . import DATA
from .reference import BASE, panels


def refit(spec, x, items, max_factors):
    # Only the benchmark's allow-listed semopy grammar reaches the fitter.
    try:
        cleaned = validate_syntax(spec, items, max_factors)
        if set(observed_in_spec(cleaned, items)) != set(items):
            return {"status": "different_variables"}
    except (ValueError, TypeError) as error:
        return {"status": type(error).__name__}
    try:
        measures, model = evaluate_model(cleaned, x, items)
        checks, _ = check_constraints(model, measures, {})
        return dict(status="fit", admissible=int(all(checks.values())), **measures)
    except Exception as error:
        return {"status": type(error).__name__}


def main():
    grouped = defaultdict(list)
    with (DATA / "runs.csv").open() as f:
        for r in csv.DictReader(f):
            if r["submitted"] == "1":
                grouped[r["task_id"]].append(r)
    outputs = []
    for tid, records in sorted(grouped.items()):
        folder = BASE / "environments" / records[0]["level"] / "tasks_json"
        (task,) = json.loads((folder / f"task_{tid[8:10]}.json").read_text())
        assert task["id"] == tid
        params = task["scoring_params"]
        limit = params.get("syntax_whitelist", params)["max_factors"]
        truth = json.loads((BASE / params["truth_path"]).read_text())[
            "scoring_reference"
        ]
        for dataset, frame, items, _, _ in panels(tid[:10], params, truth):
            if dataset.startswith("case_"):
                continue
            key = dataset if dataset.startswith("population_") else "data"
            cache = {}
            x = frame[items].dropna().astype(float)
            for record in records:
                spec = json.loads(record["specs"]).get(key)
                if not spec:
                    continue
                if spec not in cache:
                    cache[spec] = refit(spec, x, items, limit)
                outputs.append(
                    dict(
                        execution_id=record["execution_id"],
                        task_id=tid,
                        dataset=dataset,
                        n=len(x),
                        **cache[spec],
                    )
                )
    write_csv(DATA / "submitted_fits.csv", outputs)


if __name__ == "__main__":
    main()
