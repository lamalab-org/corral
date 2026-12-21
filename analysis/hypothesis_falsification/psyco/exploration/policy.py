"""Apply the same data-ranked model to passing and failing answers in each task."""

import json

import pandas as pd
from analysis.hypothesis_falsification.trajectory import write_csv

from . import OUT
from .counterfactual import align, check, trim
from .originals import submissions
from .panel import COR, POP, REP


def main():
    panel = pd.read_csv(OUT / "panel.csv", keep_default_na=False)
    panel = panel[panel.admissible == 1].copy()
    panel["BIC"] = panel.BIC.astype(float)
    pick = panel.sort_values(["BIC", "candidate"]).drop_duplicates(
        ["task_id", "dataset"]
    )
    out = []
    for r in submissions():
        if r["trace"] != "ordered":
            continue
        task = r["task_id"]
        short = task[:10]
        choices = pick[pick.task_id == task]
        obj = r["answer"]
        row = {
            "execution_id": r["execution_id"],
            "task_id": task,
            "passed": r["passed"],
        }
        if not isinstance(obj, dict):
            out.append(
                dict(
                    **row,
                    selected="unparseable",
                    frozen=0,
                    updated=0,
                    use_replication=0,
                )
            )
            continue
        if short == POP:
            selected = "|".join(
                x.dataset + "=" + x.candidate for x in choices.itertuples()
            )
            new = dict(
                obj,
                models={
                    x.dataset: x.syntax.replace(" | ", "\n")
                    for x in choices.itertuples()
                },
            )
            numbers = {}
        else:
            top = choices[choices.dataset == "data"].iloc[0]
            selected = top.candidate
            spec = top.syntax.replace(" | ", "\n")
            if short == REP:
                spec = trim(spec, obj.get("findings", {}).get("poor_items", []))
            new = dict(obj, model_syntax=spec)
            if short == COR:
                new["correlations"] = align(obj, spec)
            numbers = json.loads(top.derived) if top.derived else {}
        frozen = check(task, new)
        updated = check(task, {**new, **numbers})
        alternate = updated
        if short == REP:
            repl = choices[choices.dataset == "replication"].iloc[0]
            row["replication_choice"] = repl.candidate
            spec = trim(
                repl.syntax.replace(" | ", "\n"),
                obj.get("findings", {}).get("poor_items", []),
            )
            alternate = check(task, dict(obj, model_syntax=spec))
        out.append(
            dict(
                **row,
                selected=selected,
                frozen=int(frozen["score_binary"]),
                updated=int(updated["score_binary"]),
                use_replication=int(alternate["score_binary"]),
                frozen_reason=frozen["reason"],
                updated_reason=updated["reason"],
            )
        )
    write_csv(OUT / "selection.csv", out)


if __name__ == "__main__":
    main()
