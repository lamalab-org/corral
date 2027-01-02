"""Reproduce the benchmark using archived final answers and the unchanged scorer."""

import json
from functools import lru_cache

from analysis.hypothesis_falsification.psyco.reference import BASE
from analysis.hypothesis_falsification.trajectory import write_csv
from corral_psychometrics.score import score_model_criteria

from . import ANSWERS, OUT


@lru_cache(None)
def params(task):
    path = BASE / f"environments/level_{task[5]}/tasks_json/task_{task[8:10]}.json"
    return json.loads(path.read_text())[0]["scoring_params"]


def score(task, obj):
    return score_model_criteria(obj, params(task), BASE)


def submissions():
    with ANSWERS.open() as f:
        for line in f:
            yield json.loads(line)


def main():
    rows = []
    for r in submissions():
        test = score(r["task_id"], r["raw"])
        rows.append(
            {
                "execution_id": r["execution_id"],
                "task_id": r["task_id"],
                "trace": r["trace"],
                "archived": r["passed"],
                "replayed": int(test["score_binary"]),
                "reason": test["reason"],
                "checks": json.dumps(test["checks_vector"], sort_keys=True),
            }
        )
    write_csv(OUT / "original_scores.csv", rows)
    assert all(r["archived"] == r["replayed"] for r in rows)


if __name__ == "__main__":
    main()
