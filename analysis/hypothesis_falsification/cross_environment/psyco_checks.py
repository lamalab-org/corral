"""Psyco trace visibility and computations after evidence favored one model."""

import gzip
import json
import re
from collections import defaultdict
from functools import partial

import pandas as pd
from analysis.hypothesis_falsification.psyco import DATA as PSYCO
from analysis.hypothesis_falsification.psyco.analysis import conflicts, lookup, read

from . import DATA, MODELS

ID = "execution_id"


def observations(subset):
    """Align primary model comparisons with each pre-submission computation."""
    panel = defaultdict(lambda: defaultdict(dict))
    for m in [*read("psych_models"), *read("variants")]:
        panel[m["task_id"]][m["dataset"]][m["candidate"]] = m
    matrix = defaultdict(dict)
    for m in [*read("matrix_fits"), *read("matrix_variants")]:
        matrix[m["matrix_id"]][m["candidate"]] = m
    mat_calls = lookup("matrix_calls", ID, "step")
    calls = lookup("calls", ID)
    hits = lookup("matches", ID, "step")
    subs = lookup("submitted_fits", ID)
    rounded = {(m[ID], m["matrix_id"]): m for m in read("matrix_submitted")}
    for eid, r in subset.iterrows():
        task = panel[r.task_id]
        own = {m["dataset"]: m for m in subs[eid]}
        events = []
        for i, call in enumerate(calls[eid], 1):
            key = eid, call["step"]
            assert i == int(call["step"])
            matches = hits[key]
            events.append(
                {
                    "batch": int(call["batch"]),
                    "matches": matches,
                    "hits": {
                        (m["dataset"], m["candidate"])
                        for m in matches
                        if m["candidate"] in task[m["dataset"]]
                    },
                    "own": {
                        m["dataset"] for m in matches if m["candidate"] == "submitted"
                    },
                    "matrices": [
                        (m["dataset"], matrix[m["matrix_id"]]) for m in mat_calls[key]
                    ],
                }
            )
        compare = partial(
            conflicts,
            eid,
            panel=task,
            submitted=own,
            rounded=rounded,
            allow_matrix=True,
            gap=10,
        )
        yield eid, events, compare


def visibility(rows):
    """Weight shared task and agent combinations equally within each family."""
    cells = ["level", "task_id", "agent"]
    for family, versions in MODELS.items():
        group = rows[rows.model.isin(versions)]
        shared = group.groupby(cells).model.transform("nunique").eq(len(versions))
        for model, version in versions.items():
            runs = group[shared & group.model.eq(model)]
            visible = runs.assign(
                matrix=runs.matrix_calls.gt(0), fit=runs.printed_fits.gt(0)
            )
            means = visible.groupby(cells)[["matrix", "fit", "calls"]].mean().mean()
            yield dict(
                environment="Psyco",
                family=family,
                model=model,
                version=version,
                n=len(runs),
                n_matrix=visible.matrix.sum(),
                n_fit=visible.fit.sum(),
                **means.to_dict(),
            )


def followup(rows):
    """Describe later work on incorrect submissions after full discrimination."""
    from analysis.hypothesis_falsification.psyco.exploration import CALLS

    recognized = pd.read_csv(PSYCO / "exploration/fit_events.csv")
    recognized = set(zip(recognized[ID], recognized.step, strict=True))
    cases = set()
    with gzip.open(CALLS, "rt") as f:
        for line in f:
            event = json.loads(line)
            if event[ID] not in rows.index:
                continue
            if re.search(r"(?i)\bcase[_ ]?[123]\b", event["result"]):
                cases.add((event[ID], event["step"]))
    records = []
    details = []
    for eid, trace, compare in observations(rows):
        r = rows.loc[eid]
        stop = int(r.first_unique)
        pre = set().union(*(e["hits"] for e in trace[:stop]))
        seen = defaultdict(set)
        events = []
        for step, event in enumerate(trace[stop:], stop + 1):
            if event["batch"] <= trace[stop - 1]["batch"]:
                continue
            events.append(event)
            names, matches = event["hits"], event["matches"]
            for m in matches:
                if (m["dataset"], m["candidate"]) in names or m[
                    "candidate"
                ] == "submitted":
                    seen[m["dataset"]].add((int(float(m["df"])), float(m["chi2"])))
            pair = eid, step
            details.append(
                {
                    ID: eid,
                    "step": pair[1],
                    "case_label": int(pair in cases),
                    "fit_detected": int(pair in recognized or bool(matches)),
                    "submitted_fit": int(bool(event["own"])),
                    "matrix": int(bool(event["matrices"])),
                    "new_panel_fit": int(bool(names - pre)),
                    "matched_models": "|".join(f"{d}={m}" for d, m in sorted(names)),
                }
            )
        assert len(events) == r.later_batches
        compared = compare(events)
        multi = any(
            any(
                df != d2 or abs(a - b) > max(0.04, 0.0002 * a)
                for df, a in models
                for d2, b in models
            )
            for models in seen.values()
        )
        records.append(
            {
                ID: eid,
                "task_id": r.task_id,
                "rechecked": int(r.rechecked),
                "fresh_full": int(r.fresh_full),
                "later_own_conflict": int(any(z["loss"] for z in compared)),
                "later_own_comparable": int(bool(compared)),
                "two_fits_same_sample": int(multi),
            }
        )
    acts = pd.DataFrame(details)
    acts.to_csv(DATA / "psyco_later_calls.csv", index=False)
    return pd.DataFrame(records).merge(
        acts.groupby(ID).max(numeric_only=True).drop(columns="step"), on=ID
    )


def main():
    rows = (
        pd.read_csv(PSYCO / "trials.csv")
        .query('analysis=="available" and submitted==1 and evidence!="unpaired"')
        .set_index(ID, verify_integrity=True)
    )
    pd.DataFrame(visibility(rows)).to_csv(
        DATA / "psyco_visibility.csv", index=False, float_format="%.8f"
    )
    continued = rows[
        rows.evidence.eq("unique") & rows.passed.eq(0) & rows.later_batches.gt(0)
    ]
    followup(continued).to_csv(DATA / "psyco_followup.csv", index=False)


if __name__ == "__main__":
    main()
