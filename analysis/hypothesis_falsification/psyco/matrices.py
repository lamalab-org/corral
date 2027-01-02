"""Recognize complete labelled correlations and refit the displayed rounded matrices."""

import gzip
import json
from collections import defaultdict

import numpy as np
import pandas as pd
import semopy
from analysis.hypothesis_falsification.trajectory import write_csv
from corral_psychometrics.score import check_constraints, validate_syntax

from . import DATA
from .matches import read
from .prepare import CACHE
from .reference import BASE, panels


def tables(text, items):
    """Parse only complete labelled square tables. Truncation or missing cells fails."""
    n = len(items)
    lines = text.splitlines()
    for i, line in enumerate(lines):
        keys = line.split()
        if len(keys) != n or set(keys) != set(items):
            continue
        rows = {}
        for raw in lines[i + 1 : i + 1 + n]:
            parts = raw.split()
            if len(parts) != n + 1 or parts[0] not in keys:
                break
            try:
                rows[parts[0]] = dict(zip(keys, map(float, parts[1:]), strict=True))
            except ValueError:
                break
        if len(rows) != n:
            continue
        a = np.array([[rows[k][j] for j in items] for k in items])
        if (
            np.allclose(a, a.T, atol=1e-8)
            and np.allclose(np.diag(a), 1)
            and np.isfinite(a).all()
        ):
            yield a


def matrix_results(spec, items, values, n):
    matrix = pd.DataFrame(values, index=items, columns=items)
    try:
        model = semopy.Model(spec)
        result = model.fit(cov=matrix, n_samples=n)
        if not result.success:
            return None
        stats = semopy.calc_stats(model)
        degrees = float(stats["DoF"].iloc[0])
        checks, _ = check_constraints(model, {"df": degrees}, {})
        return {
            "BIC": round(
                float(stats["chi2"].iloc[0]) + len(model.param_vals) * np.log(n), 3
            ),
            "admissible": int(all(checks.values())),
        }
    except (ValueError, TypeError, np.linalg.LinAlgError, KeyError, FloatingPointError):
        return None


def main():
    bank = defaultdict(list)
    for task in sorted({r["task_id"] for r in read("psych_models")}):
        p = BASE / f"environments/level_{task[5]}/tasks_json/task_{task[8:10]}.json"
        params = json.loads(p.read_text())[0]["scoring_params"]
        ref = json.loads((BASE / params["truth_path"]).read_text())["scoring_reference"]
        for ds, frame, items, specs, _ in panels(task[:10], params, ref):
            x = frame[items].dropna().astype(float)
            bank[task].append((ds, items, specs, len(x), x.corr().to_numpy()))
    fits = []
    inputs = {}
    occurrences = []
    with gzip.open(CACHE, "rt") as f:
        for line in f:
            e = json.loads(line)
            task = e["task_id"]
            text = e["text"]
            for items in {tuple(a[1]) for a in bank[task]}:
                if not all(name in text for name in items):
                    continue
                for a in tables(text, items):
                    matched = [
                        u
                        for u in bank[task]
                        if tuple(u[1]) == items
                        and np.max(np.abs(u[4] - a)) <= 0.0050001
                    ]
                    if len(matched) != 1:
                        continue
                    ds, _, specs, n, actual = matched[0]
                    if np.linalg.eigvalsh(a).min() <= 0:
                        continue
                    key = (task, ds, a.tobytes())
                    if key not in inputs:
                        idx = len(inputs)
                        inputs[key] = idx
                        for cand, spec in specs.items():
                            fit = matrix_results(spec, items, a, n)
                            fits.append(
                                dict(
                                    matrix_id=idx,
                                    task_id=task,
                                    dataset=ds,
                                    candidate=cand,
                                    n=n,
                                    items=" ".join(items),
                                    correlations=json.dumps(a.tolist()),
                                    **(fit or {}),
                                )
                            )
                    occurrences.append(
                        {
                            "execution_id": e["execution_id"],
                            "step": e["step"],
                            "dataset": ds,
                            "matrix_id": inputs[key],
                            "max_rounding_error": float(np.max(abs(a - actual))),
                        }
                    )
    write_csv(DATA / "matrix_fits.csv", fits)
    write_csv(DATA / "matrix_calls.csv", occurrences)
    # Only independently validated, same-variable submissions can be refitted.
    by_id = {r["matrix_id"]: r for r in fits}
    specs = {r["execution_id"]: json.loads(r["specs"]) for r in read("runs")}
    eligible = {
        (r["execution_id"], r["dataset"])
        for r in read("submitted_fits")
        if r["status"] == "fit"
    }
    submitted = []
    seen = set()
    for r in occurrences:
        eid, ds, idx = r["execution_id"], r["dataset"], r["matrix_id"]
        if (eid, idx) in seen or (eid, ds) not in eligible:
            continue
        seen.add((eid, idx))
        m = by_id[idx]
        items = m["items"].split()
        raw = specs[eid][ds if ds.startswith("population_") else "data"]
        spec = validate_syntax(raw, items)
        fit = matrix_results(spec, items, json.loads(m["correlations"]), m["n"])
        if fit:
            submitted.append(dict(execution_id=eid, matrix_id=idx, dataset=ds, **fit))
    write_csv(DATA / "matrix_submitted.csv", submitted)


if __name__ == "__main__":
    main()
