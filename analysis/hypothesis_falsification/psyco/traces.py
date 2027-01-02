"""Look for numeric evidence in the observations. Never execute agent code."""

import csv
import json
import re
from collections import defaultdict

from analysis.hypothesis_falsification.trajectory import timeline, trials, write_csv

from corral.utils.json_text import parse_json_text

from . import DATA

COMPUTE = {"PythonREPL", "terminal", "Bash", "denario.execute_code"}
DECIMAL = re.compile(r"(?<![\w.])[+-]?(?:\d*\.\d+|\d+)(?:[eE][+-]?\d+)?(?![\w.])")
ITEM = re.compile(r"\bHSNS(10|[1-9])\b", re.I)


def observation(event):
    if not event.ok:
        return ""
    text = event.result
    if event.name == "terminal":
        try:
            body = json.loads(text)
        except ValueError:
            pass
        else:
            if isinstance(body, dict):
                if body.get("exit_code", 0) != 0 or body.get("timed_out"):
                    return ""
                text = str(body.get("output", ""))
    if "Traceback (most recent call last)" in text or text.startswith(
        ("Stopped:", "cannot pickle")
    ):
        return ""
    return text


def numbers(text):
    return [float(s) for s in DECIMAL.findall(text)]


def visible_fits(text, models):
    """Match chi-square, df and CFI in one short output window."""
    if (
        not re.search(r"chi[_²2 -]*2|chi²|χ[2²]", text, re.I)
        or "cfi" not in text.lower()
    ):
        return
    for hit in DECIMAL.finditer(text):
        value = float(hit[0])
        if value < 10:
            continue
        for model in models:
            chi = float(model["chi2"])
            if abs(value - chi) > max(0.02, 0.0001 * chi):
                continue
            window = text[max(0, hit.start() - 300) : hit.end() + 300]
            values = numbers(window)
            if (
                float(model["df"]) in values
                and "cfi" in window.lower()
                and any(abs(x - float(model["CFI"])) <= 0.001 for x in values)
            ):
                yield model["dataset"] + "/" + model["candidate"]


def hsns_match(text, target, rho, shift=0, tolerance=0.005):
    """Find the ten item-specific loadings and correlation in one output.

    A cyclic shift provides a negative control for accidental numeric matches.
    """
    matched = set()
    for line in text.splitlines():
        for hit in ITEM.finditer(line):
            i = int(hit[1])
            tail = ITEM.split(line[hit.end() : hit.end() + 85], maxsplit=1)[0]
            if any(
                abs(abs(x) - target[(i - 1 + shift) % 10 + 1]) <= tolerance
                for x in numbers(tail)
            ):
                matched.add(i)
    return len(matched) == 10 and any(abs(x - rho) <= tolerance for x in numbers(text))


def paired_fit(text, models):
    """Look for labelled CFI/RMSEA pairs near both all-item reference fits."""
    for dataset, label in [
        ("data", "dev(?:elopment)?"),
        ("replication", "rep(?:lication)?"),
    ]:
        ref = next(
            m
            for m in models
            if m["dataset"] == dataset and m["candidate"] == "reference"
        )
        for hit in re.finditer(rf"\b{label}\b([^\n]{{0,42}})", text, re.I):
            values = numbers(hit[1])
            if (
                len(values) >= 2
                and abs(values[0] - float(ref["CFI"])) <= 0.003
                and abs(values[1] - float(ref["RMSEA"])) <= 0.003
            ):
                break
        else:
            return False
    return True


def hsns_reference(model):
    """Use the larger absolute loading for a cross-loaded item."""
    coef = json.loads(model["standardized"])
    loadings = {
        i: max(abs(v) for key, v in coef.items() if key.startswith(f"HSNS{i}~"))
        for i in range(1, 11)
    }
    (rho,) = [v for k, v in coef.items() if "~~" in k]
    return loadings, rho


def submitted_distance(loadings, correlation, references):
    """Compare the final eleven numbers to each refit as a single vector."""
    result = {f"HSNS{i}": value for i, value in loadings.items()}
    result["factor_correlation"] = correlation
    distances = []
    for name, (target, rho) in references.items():
        error = max(
            abs(correlation - rho), *(abs(loadings[i] - target[i]) for i in target)
        )
        result[f"max_error_{name}"] = error
        distances.append(error)
    result["best_max_error"] = min(distances)
    return result


def scan(row, events, models, answer, submitted_checks=None):
    if events is None:
        row["trace"] = "unpaired"
        return
    row.update(trace="ordered", compute_calls=len(events), excluded_outputs=0)
    hits = {}
    hsns = row["task_id"].startswith("psy_l1_t01")
    if hsns:
        row["shifted_control"] = 0
        references = {
            model["candidate"]: hsns_reference(model)
            for model in models
            if model["candidate"] in ("reference", "cross_loading_9")
        }
        if row["passed"]:
            submitted = parse_json_text(answer)
            loadings = {
                i: float(submitted["loadings"][f"HSNS{i}"]) for i in range(1, 11)
            }
            correlation = float(submitted["factor_correlation"])
            if submitted_checks is not None:
                submitted_checks.append(
                    {
                        "execution_id": row["execution_id"],
                        **submitted_distance(loadings, correlation, references),
                    }
                )
    for step, event in enumerate(events, 1):
        text = observation(event)
        if not text:
            row["excluded_outputs"] += 1
            continue
        for name in visible_fits(text, models):
            hits.setdefault(name, step)
        if hsns and len(set(ITEM.findall(text))) == 10:
            if row["passed"] and hsns_match(text, loadings, correlation):
                row.setdefault("first_submission_pattern", step)
            for name, (target, rho) in references.items():
                if hsns_match(text, target, rho):
                    row.setdefault("first_hsns_pattern", step)
                    row.setdefault("hsns_model", name)
                if hsns_match(text, target, rho, tolerance=0.001):
                    row.setdefault("first_strict_pattern", step)
                if hsns_match(text, target, rho, shift=1):
                    row["shifted_control"] = 1
        if row["task_id"].startswith("psy_l2_t08") and paired_fit(text, models):
            row.setdefault("first_dev_rep_fit", step)
    row["panel_hits"] = len(hits)
    row["first_fit_steps"] = json.dumps(hits, sort_keys=True)
    by_data = defaultdict(list)
    for name, step in hits.items():
        by_data[name.split("/")[0]].append(step)
    comparisons = [sorted(v)[1] for v in by_data.values() if len(v) > 1]
    if comparisons:
        row["first_two_same_dataset"] = min(comparisons)


def main():
    models = defaultdict(list)
    with (DATA / "psych_models.csv").open() as f:
        for record in csv.DictReader(f):
            if record["converged"] == "1":
                models[record["task_id"]].append(record)
    rows, checks = [], []
    for row, trial in trials("psychometrics"):
        scan(
            row,
            timeline(trial, COMPUTE),
            models[row["task_id"]],
            (trial.get("output") or {}).get("answer"),
            checks,
        )
        rows.append(row)
    write_csv(DATA / "psych_trials.csv", rows)
    write_csv(DATA / "hsns_submitted.csv", checks)


if __name__ == "__main__":
    main()
