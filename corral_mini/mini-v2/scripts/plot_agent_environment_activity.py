"""Total recorded agent activity and trial hours by environment."""

import csv
import gzip
import json
import logging
import lzma
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from subprocess import check_output

import lama_aesthetics as lama
import matplotlib.pyplot as plt
import numpy as np
from common import ABLATION_ROOT, ENVIRONMENTS, ROOT, TAXONOMY, output_path, save
from experiment_data import (
    ABLATION_ARMS,
    OCTOBER_REVISION,
    load_experiments,
    october_index,
)
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from plot_activity_steps import AGENTS, recorded_steps

LOGGER = logging.getLogger(__name__)
ENV_ORDER = tuple(env for _, environments in TAXONOMY for env in environments)
ENV_LABELS = {
    "wetlab": "Wet lab",
    "spectra_elucidation": "Spectra",
    "resistor_network": "Circuits",
    "stargazer": "Stargazer",
    "psychometrics": "Psych.",
    "retrosynthesis": "Retrosyn.",
    "inference_opt": "Inference",
    "corral_md": "MD",
    "afm": "AFM",
}
AGENT_LABELS = {**AGENTS, "epistemic": "Epistemic Agent"}
METRICS = (
    ("tool_calls", "Recorded tool calls"),
    ("llm_calls", "Recorded LLM calls"),
    ("steps", "Recorded interaction steps"),
    ("trial_hours", "Summed trial time (hours)"),
)


@dataclass
class Activity:
    trials: int = 0
    tool_calls: int = 0
    llm_calls: int = 0
    steps: int = 0
    trial_hours: float = 0
    tool_usage_missing: int = 0
    llm_usage_missing: int = 0
    trials_without_steps: int = 0


def current_reports():
    arms = {**ABLATION_ARMS, "epistemic-neutral": "Epistemic neutral feedback"}
    for arm, cohort in arms.items():
        for path in sorted((ABLATION_ROOT / arm).glob("*/level_*/*/report.json.*")):
            yield cohort, path
    for environment in ENVIRONMENTS:
        collection = ROOT / "reports" / environment / "mini-v2"
        with (collection / "runs.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                cohort = (
                    "Epistemic feedback"
                    if row["agent"] == "epistemic"
                    else "Corral-Mini"
                )
                yield cohort, collection / row["report_file"]


def october_report(path: Path, lfs_objects: Path) -> dict:
    blob = check_output(
        ["git", "show", f"{OCTOBER_REVISION}:{path.as_posix()}"], cwd=ROOT
    )
    if blob.startswith(b"version https://git-lfs.github.com/spec/v1\n"):
        oid = next(
            line.rsplit(":", 1)[-1]
            for line in blob.decode().splitlines()
            if line.startswith("oid sha256:")
        )
        blob = (lfs_objects / oid[:2] / oid[2:4] / oid).read_bytes()
    decompress = gzip.decompress if path.suffix == ".gz" else lzma.decompress
    return json.loads(decompress(blob))


def add_report(
    report: dict, cohort: str, pending: dict, activity: dict, *, by_experiment: bool
) -> None:
    for task in report["task_results"].values():
        for trial in task["trials"]:
            indexed = pending.pop((cohort, trial["trial_id"]), None)
            if indexed is None:
                continue
            key = cohort if by_experiment else (indexed.scaffold, indexed.environment)
            counts = activity[key]
            usage = trial.get("token_usage") or {}
            steps = recorded_steps(trial, indexed.scaffold, ordered=False)
            counts.trials += 1
            counts.tool_calls += usage.get("tool_calls") or 0
            counts.llm_calls += usage.get("llm_calls") or 0
            counts.steps += len(steps)
            counts.trial_hours += indexed.seconds / 3600
            counts.tool_usage_missing += usage.get("tool_calls") is None
            counts.llm_usage_missing += usage.get("llm_calls") is None
            counts.trials_without_steps += not steps


def collect_activity(cohorts: dict, *, by_experiment: bool = False) -> dict:
    pending = {
        (cohort, t.execution): t for cohort, trials in cohorts.items() for t in trials
    }
    if not by_experiment:
        preferred = {execution: cohort for cohort, execution in pending}
        pending = {
            key: trial for key, trial in pending.items() if preferred[key[1]] == key[0]
        }
    activity = defaultdict(Activity)
    for cohort, path in current_reports():
        opener = gzip.open if path.suffix == ".gz" else lzma.open
        with opener(path, "rt") as stream:
            add_report(
                json.load(stream),
                cohort,
                pending,
                activity,
                by_experiment=by_experiment,
            )
    LOGGER.info("Read Mini v2 and ablation reports")
    lfs_env = check_output(["git", "lfs", "env"], cwd=ROOT, text=True)
    lfs_objects = Path(
        next(
            line.removeprefix("LocalMediaDir=")
            for line in lfs_env.splitlines()
            if line.startswith("LocalMediaDir=")
        )
    )
    for environment in ENVIRONMENTS:
        for row in october_index(environment, "runs.csv"):
            path = Path("reports") / environment / row["report_file"]
            add_report(
                october_report(path, lfs_objects),
                "Corral-Full",
                pending,
                activity,
                by_experiment=by_experiment,
            )
        LOGGER.info("Read October reports for %s", environment)
    if pending:
        raise ValueError(
            f"{len(pending):,} indexed executions were absent from the reports"
        )
    return activity


def write_table(activity: dict, agents: list[str], path: Path) -> None:
    fields = ["agent", "environment", *asdict(Activity())]
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for agent in agents:
            for environment in ENV_ORDER:
                values = asdict(activity.get((agent, environment), Activity()))
                values["trial_hours"] = round(values["trial_hours"], 4)
                writer.writerow({"agent": agent, "environment": environment, **values})


def draw(activity: dict, agents: list[str], output: Path) -> None:
    lama.get_style("main")
    fig, axes = plt.subplots(2, 2, figsize=(lama.TWO_COL_WIDTH, 4.65))
    fig.set_facecolor("white")
    fig.subplots_adjust(
        left=0.15, right=0.985, top=0.93, bottom=0.12, wspace=0.11, hspace=0.48
    )
    cmap = LinearSegmentedColormap.from_list(
        "activity", ["#ECECFB", "#AEADEA", "#6665DD", "#38329B"]
    )
    cmap.set_bad("#ECECF0")
    observed = np.array(
        [[(agent, env) in activity for env in ENV_ORDER] for agent in agents]
    )

    for i, (ax, (metric, label)) in enumerate(zip(axes.flat, METRICS, strict=True)):
        values = np.array(
            [
                [
                    getattr(activity.get((agent, env), Activity()), metric)
                    for env in ENV_ORDER
                ]
                for agent in agents
            ]
        )
        norm = LogNorm(vmin=values[values > 0].min(), vmax=values.max())
        ax.imshow(
            np.ma.masked_where(~observed, np.maximum(norm.vmin, values)),
            aspect="auto",
            interpolation="none",
            cmap=cmap,
            norm=norm,
        )
        for y, row in enumerate(values):
            for x, value in enumerate(row):
                if not observed[y, x]:
                    text = "\N{EN DASH}"
                elif metric == "trial_hours":
                    text = f"{value:,.1f}" if value < 10 else f"{value:,.0f}"
                else:
                    text = f"{value / 1000:.1f}k" if value >= 1000 else f"{value:,.0f}"
                color = "white" if value > 0 and norm(value) >= 0.66 else "#000500"
                ax.text(x, y, text, ha="center", va="center", fontsize=5.8, color=color)
        ax.set_title(label, loc="left", fontsize=8.5, color="#000500", pad=5)
        ax.set_xticks(
            range(len(ENV_ORDER)),
            [ENV_LABELS[e] for e in ENV_ORDER],
            rotation=38,
            ha="right",
            rotation_mode="anchor",
        )
        ax.set_yticks(range(len(agents)), [AGENT_LABELS[agent] for agent in agents])
        ax.tick_params(axis="both", length=0, labelsize=6, pad=3, labelleft=i % 2 == 0)
        ax.set_xticks(np.arange(len(ENV_ORDER) - 1) + 0.5, minor=True)
        ax.set_yticks(np.arange(len(agents) - 1) + 0.5, minor=True)
        ax.grid(which="major", visible=False)
        ax.grid(which="minor", color="white", lw=0.6)
        ax.tick_params(which="minor", length=0)
        ax.spines[:].set_visible(False)
    save(fig, output)


def main() -> None:
    activity = collect_activity(load_experiments())
    agents = sorted({agent for agent, _ in activity}, key=lambda a: AGENT_LABELS[a])
    output = output_path("agent_environment_activity")
    write_table(activity, agents, output.with_suffix(".csv"))
    draw(activity, agents, output)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
