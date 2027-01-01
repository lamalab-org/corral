"""Export the paper's Figure 2 task-score columns from the pinned Mini release."""

import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from figures.scripts import figure_data as release
from figures.scripts.pass_metrics import pass_at_k, pass_pow_k

FIELDS = (
    "environment",
    "level",
    "family",
    "agent",
    "model",
    "generation",
    "task_id",
    "trials",
    "successes",
    "pass_at_1",
    "pass_at_5",
    "pass_pow_5",
    "run_id",
)


def scores():
    tasks = release.mini_tasks()
    family_names = {"claude": "Claude", "gpt": "OpenAI", "kimi": "Kimi"}
    models = {}
    generation = Counter()
    for r in sorted(
        release.report_rows("models", "model", "release_date"),
        key=lambda r: r["release_date"],
    ):
        model = r["model"]
        family = family_names[model.split("-")[0]]
        generation[family] += 1
        models[model] = (family, generation[family])

    # Require five distinct repeats and compare all three rates to the task records.
    by_task = defaultdict(dict)
    for r in release.report_rows("trials", "study", "run_id", *release.KEY, "success"):
        if r["study"] != "mini":
            continue
        key = (r["run_id"], *release.slot(r)[:-1])
        if r["trial"] in by_task[key]:
            raise ValueError(f"Duplicate attempt for {key}")
        by_task[key][r["trial"]] = r["success"]
    columns = [k for k in FIELDS if k not in {"family", "generation", "pass_pow_5"}]
    rows = []
    for r in release.report_rows("tasks", "study", *columns, "pass_hat_5"):
        if r.pop("study") != "mini":
            continue
        if (r["environment"], str(r["level"]), r["task_id"]) not in tasks:
            raise ValueError(f"Unknown Mini task {r['task_id']}")
        if r["agent"] in release.SCIENCE and r["model"] != "claude-opus-4-7":
            raise ValueError(f"Unexpected model for {r['agent']}")
        key = (r["run_id"], *(str(r[k]) for k in release.KEY[:-1]))
        attempts = by_task.pop(key)
        if (
            set(attempts) != set(range(5))
            or r["trials"] != 5
            or r["successes"] != sum(attempts.values())
        ):
            raise ValueError(f"Task and trial records disagree for {key}")
        p = r["successes"] / 5
        if (p, pass_at_k(p), pass_pow_k(p)) != (
            r["pass_at_1"],
            r["pass_at_5"],
            r["pass_hat_5"],
        ):
            raise ValueError(f"Unexpected score for {key}")
        r["pass_pow_5"] = r.pop("pass_hat_5")
        r["family"], r["generation"] = models[r["model"]]
        rows.append(r)
    counts = Counter((r["environment"], r["model"], r["agent"]) for r in rows)
    if (
        by_task
        or len({r["run_id"] for r in rows}) != 360
        or len({r["environment"] for r in rows}) != 9
        or len(counts) != 9 * 20
        or set(counts.values()) != {6}
    ):
        raise ValueError("Incomplete Mini benchmark")
    return sorted(
        rows,
        key=lambda r: (
            r["environment"],
            r["level"],
            r["agent"],
            r["model"],
            r["task_id"],
        ),
    )


if __name__ == "__main__":
    rows = scores()
    writer = csv.DictWriter(sys.stdout, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
