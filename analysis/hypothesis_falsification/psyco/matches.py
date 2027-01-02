"""Find numerical model fits in archived outputs. Do not execute agent code."""

import bisect
import csv
import gzip
import json
import re
from collections import defaultdict

from analysis.hypothesis_falsification.trajectory import write_csv

from . import DATA
from .prepare import CACHE
from .traces import DECIMAL, numbers

CHI = re.compile(r"chi[_²2 -]*2|chi²|χ[2²]", re.I)
FIT = re.compile(r"CFI|RMSEA", re.I)


def read(name):
    with (DATA / f"{name}.csv").open() as f:
        yield from csv.DictReader(f)


def signatures(text, models, *, single_line=False):
    """Match chi-square, df and a fit index on the same local printout."""
    if not CHI.search(text) or not FIT.search(text):
        return {}
    pairs = sorted((float(m["chi2"]), i) for i, m in enumerate(models))
    found = {}
    for hit in DECIMAL.finditer(text):
        value = float(hit[0])
        if not 10 <= value <= 1000000:
            continue
        eps = max(0.02, 0.000101 * value)
        lo = bisect.bisect_left(pairs, (value - eps, -1))
        hi = bisect.bisect_right(pairs, (value + eps, len(models)))
        if lo == hi:
            continue
        window = text[max(0, hit.start() - 300) : hit.end() + 300]
        if single_line:
            left = text.rfind("\n", 0, hit.start()) + 1
            right = text.find("\n", hit.end())
            window = text[
                max(left, hit.start() - 300) : min(
                    len(text) if right == -1 else right, hit.end() + 300
                )
            ]
        if not CHI.search(window) or not FIT.search(window):
            continue
        vals = numbers(window)
        for chi, i in pairs[lo:hi]:
            m = models[i]
            if abs(chi - value) > max(0.02, 0.0001 * chi) or float(m["df"]) not in vals:
                continue
            for key in ["CFI", "RMSEA"]:
                if key.lower() in window.lower() and any(
                    abs(x - float(m[key])) <= 0.001 for x in vals
                ):
                    found.setdefault(i, (hit.start(), key))
                    break
    return found


def main():
    panel = defaultdict(list)
    extra = defaultdict(list)
    own = defaultdict(list)
    for r in [*read("psych_models"), *read("variants")]:
        if r["converged"] == "1":
            panel[r["task_id"]].append(r)
    for r in read("bifactor_fits"):
        if r["converged"] == "1":
            extra[r["task_id"]].append(r)
    for r in read("submitted_fits"):
        if r["status"] == "fit":
            own[r["execution_id"]].append(dict(r, candidate="submitted"))
    observations = []
    matches = []
    with gzip.open(CACHE, "rt") as f:
        for line in f:
            e = json.loads(line)
            text = e.pop("text")
            observations.append(e)
            models = panel[e["task_id"]] + own[e["execution_id"]]
            additions = extra[e["task_id"]]
            # Keep the original detector for the historical panel. For new
            # candidates, a table row must supply its own df and fit index.
            found = [(models[i], hit) for i, hit in signatures(text, models).items()]
            found.extend(
                (additions[i], hit)
                for i, hit in signatures(text, additions, single_line=True).items()
            )
            for m, (offset, metric) in found:
                matches.append(
                    dict(
                        **e,
                        dataset=m["dataset"],
                        candidate=m["candidate"],
                        index_name=metric,
                        chi2=m["chi2"],
                        df=m["df"],
                        BIC=m["BIC"],
                        admissible=m["admissible"],
                        offset=offset,
                    )
                )
    write_csv(DATA / "calls.csv", observations)
    write_csv(DATA / "matches.csv", matches)


if __name__ == "__main__":
    main()
