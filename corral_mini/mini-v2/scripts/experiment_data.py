"""Report sources and trial cohorts shared by the experiment figures."""

import csv
import gzip
import json
import lzma
from pathlib import Path
from subprocess import check_output
from typing import NamedTuple

from common import ABLATION_ROOT, DATA_CSV, ENVIRONMENTS, ROOT

OCTOBER_REVISION = "d2882940c875fc2a2200fb050e4c06f3a010bcac"
ABLATION_ARMS = {
    "eval-aware": "Evaluation awareness",
    "guardrails-off": "Guardrails off",
    "guardrails-off-eval-aware": "Aware, guardrails off",
}


class Trial(NamedTuple):
    execution: str
    run: str
    environment: str
    model: str
    scaffold: str
    input_tokens: int
    output_tokens: int
    seconds: float
    task: str
    success: bool


def indexed_trial(row: dict) -> Trial:
    return Trial(
        row["execution_id"],
        row["run_id"],
        row["environment"],
        row["model"],
        row["agent"],
        int(row["input_tokens"]),
        int(row["output_tokens"]),
        float(row["duration_s"]),
        row["task_id"],
        {"True": True, "False": False}[row["success"]],
    )


def read_index(path: Path) -> list[Trial]:
    with path.open(newline="") as stream:
        return [indexed_trial(row) for row in csv.DictReader(stream)]


def october_index(environment: str, filename: str) -> list[dict]:
    contents = check_output(
        ["git", "show", f"{OCTOBER_REVISION}:reports/{environment}/{filename}"],
        cwd=ROOT,
        text=True,
    )
    return list(csv.DictReader(contents.splitlines()))


def read_october() -> list[Trial]:
    return [
        indexed_trial(row)
        for environment in ENVIRONMENTS
        for row in october_index(environment, "trials.csv")
    ]


def read_trial_report(path: Path, environment: str) -> list[Trial]:
    opener = gzip.open if path.suffix == ".gz" else lzma.open
    scaffold, model = path.parent.name.split("__", maxsplit=1)
    with opener(path, "rt") as stream:
        report = json.load(stream)
    run = report["metadata"]["benchmark_run_id"]
    return [
        Trial(
            trial["trial_id"],
            run,
            environment,
            model,
            scaffold,
            trial["token_usage"]["input_tokens"],
            trial["token_usage"]["output_tokens"],
            trial["duration"],
            task_id,
            trial["success"],
        )
        for task_id, task in report["task_results"].items()
        for trial in task["trials"]
    ]


def read_ablation(arm: str) -> list[Trial]:
    return [
        trial
        for path in sorted((ABLATION_ROOT / arm).glob("*/level_*/*/report.json.*"))
        for trial in read_trial_report(path, path.parents[2].name)
    ]


def read_epistemic_feedback() -> list[Trial]:
    trials = []
    for environment in ENVIRONMENTS:
        collection = ROOT / "reports" / environment / "mini-v2"
        with (collection / "runs.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                if row["agent"] == "epistemic":
                    trials.extend(
                        read_trial_report(collection / row["report_file"], environment)
                    )
    return trials


def load_experiments() -> dict[str, list[Trial]]:
    with DATA_CSV.open(newline="") as stream:
        benchmark = {row["run_id"] for row in csv.DictReader(stream)}
    mini = [
        trial
        for environment in ENVIRONMENTS
        for trial in read_index(ROOT / "reports" / environment / "mini-v2/trials.csv")
    ]
    return {
        "Corral-Full": read_october(),
        "Corral-Mini": [trial for trial in mini if trial.run in benchmark],
        **{label: read_ablation(arm) for arm, label in ABLATION_ARMS.items()},
        "Epistemic feedback": read_epistemic_feedback(),
        "Epistemic neutral feedback": [
            trial
            for path in sorted(
                (ABLATION_ROOT / "epistemic-neutral").glob("*/trials.csv")
            )
            for trial in read_index(path)
        ],
    }
