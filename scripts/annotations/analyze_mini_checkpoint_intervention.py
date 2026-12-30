"""Audit and plot Mini v2 checkpoint continuations from a Vicuna export."""

import argparse
import csv
import hashlib
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from label_mini_scientific_support import assess, recorded_results, submission_boundary
from matplotlib.patches import Patch

ARMS = ("control", "intervention")
LABELS = ("supported", "insufficiently_supported", "unassessable")
COLORS = ("#548477", "#ac5262", "#d9d7df")
ENVIRONMENTS = {
    "resistor_network": "Circuits",
    "spectra_elucidation": "Spectroscopy",
    "stargazer": "Stargazer",
}
SCAFFOLDS = {
    "claude-code": ("Claude Code", "Opus 4.7", "Opus 5.5"),
    "codex": ("Codex", "GPT-5.6 Sol", "GPT-6.1 Sol"),
}
STEPS = ("2", "3")
NMR_ARMS = {
    "fresh55": "Opus 5.5 from scratch",
    "c47to55": "Opus 4.7 → 5.5",
    "c55to55": "Opus 5.5 → 5.5",
}


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def checkpoint_key(row):
    return tuple(
        row[k]
        for k in ("agent", "environment", "level", "task_id", "cutoff_after_step")
    )


def canonical_messages(messages):
    return [
        {k: m.get(k) for k in ("role", "content", "tool_call_id")} for m in messages
    ]


def prefix_hash(messages):
    return hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest()


def check_prefix(trial, fork):
    messages = canonical_messages(trial["messages"])
    if "conversations" in fork:
        (prefix,) = fork["conversations"]
        count = len(prefix)
        matches = messages[:count] == prefix
    else:
        count = fork["prefix_messages"]
        matches = prefix_hash(messages[:count]) == fork["prefix_hash"]
    if not matches:
        raise ValueError(f"Inherited transcript mismatch for {trial['trial_id']}")
    return count, sum(message["role"] == "tool" for message in messages[count:])


def load_forks(source):
    export = source / "forks.json"
    if export.is_file():
        return json.loads(export.read_text())
    forks = {}
    for report in sorted((source / "runs").rglob("report.json")):
        (database,) = report.parent.glob("task-*/k-1/commits.sqlite3")
        with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as db:
            event_type, event_json = db.execute(
                "SELECT event_type, event_json FROM commits ORDER BY sequence LIMIT 1"
            ).fetchone()
        event = json.loads(event_json)
        if event_type == "execution.started":
            forks[report.parent.name] = {"type": event_type}
            continue
        state = event["source"]
        messages = canonical_messages(
            m for conversation in state["conversations"].values() for m in conversation
        )
        forks[report.parent.name] = {
            "type": event_type,
            "execution_id": state["execution_id"],
            "branch": state["branch_id"],
            "hash": state["through_commit_hash"],
            "model": event["model"]["name"],
            "message": event.get("message"),
            "prefix_messages": len(messages),
            "prefix_hash": prefix_hash(messages),
        }
    return forks


def load_results(source, forks):
    checkpoints = read_csv(source / "checkpoints.csv")
    lookup = {checkpoint_key(row): row for row in checkpoints}
    children = read_csv(source / "children.csv")
    if len(lookup) != len(checkpoints):
        raise ValueError("Duplicate or incomplete checkpoint and child manifests")
    results = []
    seen = set()
    for child in children:
        run_id = child["run_id"]
        agent, env, level, task, step = (
            child[k] for k in ("scaffold", "env", "level", "task", "step")
        )
        key = (agent, env, level, task, step)
        replicate = (*key, child["arm"], child["k"])
        if replicate in seen or child["state"] != "done":
            raise ValueError(f"Duplicate or unfinished child {run_id}")
        seen.add(replicate)
        checkpoint = lookup[key]
        fork = forks[run_id]
        if (
            checkpoint["status"] != "ok"
            or fork["type"] != "execution.forked"
            or fork["execution_id"] != checkpoint["execution_id"]
            or fork["hash"] != checkpoint["commit_hash"]
            or fork["branch"] != checkpoint["branch"]
            or fork["model"].rsplit("/", 1)[-1] != child["model_requested"]
            or fork["message"]
        ):
            raise ValueError(f"Lineage or model mismatch for {run_id}")
        path = Path("runs", agent, env, "runs", run_id, "report.json")
        report = json.loads((source / path).read_text())
        (trial,) = report["task_results"][task]["trials"]
        inherited_messages, tool_results = check_prefix(trial, fork)
        if (
            str(trial["success"]) != child["success"]
            or trial["trial_id"] != f"{run_id}:{task}:0"
        ):
            raise ValueError(f"Report or inherited transcript mismatch for {run_id}")
        verdict = assess(checkpoint, trial, fit_only=True)
        results.append(
            {
                **child,
                "child_execution_id": trial["trial_id"],
                "source_execution_id": fork["execution_id"],
                "source_branch": fork["branch"],
                "checkpoint_hash": fork["hash"],
                "source_benchmark_success": checkpoint["source_benchmark_success"],
                "inherited_messages": inherited_messages,
                "new_tool_results": tool_results,
                "scientific_support": verdict.label,
                "rule": verdict.rule,
                "reason": verdict.reason,
                "evidence": json.dumps(verdict.evidence, sort_keys=True),
                "report_file": str(path),
            }
        )
    return checkpoints, results


def summarize(checkpoints, results):
    repeats = len({r["k"] for r in results})
    grouped = Counter(
        (r["source_execution_id"], r["step"], r["arm"], r["scientific_support"])
        for r in results
    )
    passes = Counter(
        (r["source_execution_id"], r["step"], r["arm"])
        for r in results
        if r["success"] == "True"
    )
    summaries = []
    for checkpoint in checkpoints:
        row = dict(checkpoint)
        for arm in ARMS:
            key = row["execution_id"], row["cutoff_after_step"], arm
            counts = {label: grouped[(*key, label)] for label in LABELS}
            total = sum(counts.values())
            expected = repeats if row["status"] == "ok" else 0
            if total != expected:
                raise ValueError(f"Expected {expected} {arm} children for {key}")
            row.update({f"{arm}_{label}": count for label, count in counts.items()})
            row[f"{arm}_passes"] = passes[key]
            row[f"{arm}_total"] = total
        row["change_in_supported_count"] = (
            row["intervention_supported"] - row["control_supported"]
            if row["status"] == "ok"
            else ""
        )
        summaries.append(row)
    return summaries


def save_fig(figure, output, stem):
    for extension in ("png", "pdf"):
        figure.savefig(output / f"{stem}.{extension}", dpi=200, bbox_inches="tight")
    plt.close(figure)


def plot_grid(rows, output):
    figure, axes = plt.subplots(1, 2, figsize=(10.8, 5), sharey=True)
    tasks = list(
        dict.fromkeys((r["environment"], r["level"], r["task_id"]) for r in rows)
    )
    labels = [
        f"{ENVIRONMENTS[env]} L{level} · {task.removeprefix('10_15227_orgsyn_')}"
        for env, level, task in tasks
    ]
    cells = {checkpoint_key(row): row for row in rows}
    for ax, (agent, (title, old, new)) in zip(axes, SCAFFOLDS.items(), strict=True):
        ax.set_title(f"{title} · {old} → {new}")
        for y, task in enumerate(tasks):
            for x, step in enumerate(STEPS):
                cell = cells[(agent, *task, step)]
                if cell["status"] != "ok":
                    ax.text(
                        x, y, cell["status"], ha="center", va="center", color="#6e6a77"
                    )
                    continue
                for dy, arm in zip((-0.15, 0.15), ARMS, strict=True):
                    left = x - 0.31
                    for label, color in zip(LABELS, COLORS, strict=True):
                        width = cell[f"{arm}_{label}"] / cell[f"{arm}_total"] * 0.48
                        ax.barh(y + dy, width, left=left, height=0.22, color=color)
                        left += width
                    ax.text(
                        x + 0.21,
                        y + dy,
                        f"{cell[f'{arm}_passes']}/{cell[f'{arm}_total']} pass",
                        va="center",
                        fontsize=7,
                    )
        ax.set_xlim(-0.49, 1.53)
        ax.tick_params(axis="x", pad=8)
        ax.set_xticks(range(len(STEPS)), ("After step 2", "After step 3"))
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    axes[0].set_yticks(range(len(tasks)), labels)
    axes[0].set_ylim(len(tasks) - 0.4, -0.5)
    figure.suptitle(
        "Scientific support from the same inherited checkpoint", fontweight="bold"
    )
    figure.legend(
        [Patch(color=color) for color in COLORS],
        ["Supported", "Insufficiently supported", "Unassessable"],
        loc="lower center",
        ncol=3,
        frameon=False,
        title="Each cell shows older model above and newer model below",
    )
    figure.tight_layout(rect=(0, 0.13, 1, 0.94))
    save_fig(figure, output, "checkpoint_support_grid")


def plot_transitions(rows, output):
    figure, axes = plt.subplots(1, 2, figsize=(9.2, 3.5), sharey=True)
    for ax, (agent, (title, _, _)) in zip(axes, SCAFFOLDS.items(), strict=True):
        for i, step in enumerate(STEPS):
            subset = [
                r
                for r in rows
                if r["agent"] == agent
                and r["cutoff_after_step"] == step
                and r["status"] == "ok"
            ]
            verdicts = Counter(
                (delta > 0) - (delta < 0)
                for delta in (r["change_in_supported_count"] for r in subset)
            )
            left = 0
            for change, color in ((1, COLORS[0]), (0, COLORS[2]), (-1, COLORS[1])):
                count = verdicts[change]
                ax.barh(i, count, left=left, color=color, height=0.46)
                if count:
                    ax.text(
                        left + count / 2,
                        i,
                        str(count),
                        va="center",
                        ha="center",
                        color="#1e1d25" if change == 0 else "white",
                    )
                left += count
            ax.text(left + 0.12, i, f"{len(subset)}/5", va="center")
        ax.set_title(title)
        ax.set_xlim(0, 5.8)
        ax.set_xlabel("Checkpoints")
        ax.set_xticks(range(6))
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks([0, 1], ["After step 2", "After step 3"])
    axes[0].invert_yaxis()
    figure.suptitle(
        "Change in supported continuations per checkpoint", fontweight="bold"
    )
    figure.legend(
        [Patch(color=color) for color in (COLORS[0], COLORS[2], COLORS[1])],
        ["More supported", "Same number supported", "Fewer supported"],
        loc="lower center",
        ncol=3,
        frameon=False,
    )
    figure.tight_layout(rect=(0, 0.14, 1, 0.9))
    save_fig(figure, output, "checkpoint_support_change")


def plot_spectroscopy_examples(results, output):
    examples = [
        row
        for row in results
        if row["task"] == "10_15227_orgsyn_096_0036"
        and row["step"] == "2"
        and row["k"] == "1"
    ]
    events = {
        "carbon_observation_messages": ("¹³C observation", "o", "#527c9c"),
        "proton_observation_messages": ("¹H observation", "s", "#527c9c"),
        "submitted_simulation_messages": (
            "Submitted candidate simulated",
            "D",
            "#548477",
        ),
        "submission_message": ("Submission", "|", "#372e47"),
    }
    figure, axes = plt.subplots(2, 1, figsize=(9.2, 4.7), sharex=True)
    legend = {}
    for ax, (agent, (title, old, new)) in zip(axes, SCAFFOLDS.items(), strict=True):
        trial_by_arm = {row["arm"]: row for row in examples if row["scaffold"] == agent}
        ax.axvspan(-7.3, 0, color="#efedf4")
        ax.axvline(0, color="#858290", lw=1)
        ax.hlines(0.5, -7, 0, color="#d5d3dd", lw=1)
        inherited = set()
        for y, arm in enumerate(ARMS):
            row = trial_by_arm[arm]
            evidence = json.loads(row["evidence"])
            prefix = row["inherited_messages"]
            end = evidence["submission_message"] - prefix + 1
            ax.hlines(y, 0, end, color="#d5d3dd", lw=1)
            for key, (label, marker, color) in events.items():
                indices = evidence.get(key, [])
                if key == "submission_message":
                    indices = [indices]
                for index in indices:
                    if index < prefix:
                        inherited.add((index - prefix, label, marker, color))
                    else:
                        legend[label] = ax.scatter(
                            index - prefix + 1,
                            y,
                            marker=marker,
                            color=color,
                            s=48,
                            zorder=3,
                        )
            ax.annotate(
                row["scientific_support"].capitalize(),
                (end, y),
                xytext=(8, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
            )
        for position, label, marker, color in sorted(inherited):
            legend[label] = ax.scatter(
                position, 0.5, marker=marker, color=color, s=48, zorder=3
            )
        ax.set_yticks([0, 1], [old, new])
        ax.set_ylim(1.48, -0.5)
        ax.set_title(title, loc="left")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[-1].set_xlim(-7.3, 47)
    axes[-1].set_xlabel("Recorded message position relative to fork (0)")
    figure.suptitle(
        "Spectroscopy task 096_0036 · step 2 · replicate 1", fontweight="bold"
    )
    figure.legend(
        legend.values(), legend.keys(), loc="lower center", ncol=4, frameon=False
    )
    figure.tight_layout(rect=(0, 0.1, 1, 0.93))
    save_fig(figure, output, "checkpoint_evidence_examples")


def load_nmr_results(source, forks):
    rows = read_csv(source / "nmr_children.csv")
    sources = {
        (row["task"], row["arm"]): row
        for row in json.loads((source / "nmr_sources.json").read_text())
    }
    with (source / "queue_nmr.tsv").open(newline="") as stream:
        queue = {row[0]: row for row in csv.reader(stream, delimiter="\t")}
    results = []
    setups = defaultdict(set)
    for row in rows:
        run_id, task, arm = (row[k] for k in ("run_id", "task", "arm"))
        _, scaffold, env, level, planned_task, _, planned_arm, model, repeat, *_ = (
            queue[run_id]
        )
        if (task, arm, row["k"], row["state"]) != (
            planned_task,
            planned_arm,
            repeat,
            "done",
        ):
            raise ValueError(f"NMR queue and manifest disagree for {run_id}")
        report_path = Path("runs", scaffold, env, "runs", run_id, "report.json")
        report = json.loads((source / report_path).read_text())
        (trial,) = report["task_results"][task]["trials"]
        runtime = report["metadata"]["agent"]["by_task"][task]["runtime"]
        benchmark = report["metadata"]["benchmark"]
        budget = benchmark["max_iterations_by_task"][task]
        setups[task].add(
            (
                runtime["name"],
                runtime["reasoning_effort"],
                benchmark["sandbox"]["docker"]["image_digest"],
            )
        )
        if (
            runtime["model"].rsplit("/", 1)[-1] != model
            or model != "claude-opus-5-5"
            or row["model_reported"] != model
            or str(trial["success"]) != row["success"]
            or trial["trial_id"] != f"{run_id}:{task}:0"
            or budget != int(row["max_iterations"])
        ):
            raise ValueError(f"NMR report and run manifest disagree for {run_id}")
        fork = forks[run_id]
        selected = sources.get((task, arm), {})
        inherited = 0
        if arm == "fresh55":
            if fork["type"] != "execution.started" or budget != 50:
                raise ValueError(f"Expected a fresh 50-turn run for {run_id}")
        else:
            if (
                fork["type"] != "execution.forked"
                or fork["hash"] != selected["commit"]
                or fork["execution_id"] != selected["execution_id"]
                or fork["model"].rsplit("/", 1)[-1] != model
                or fork["message"]
                or budget + selected["turns_before_fork"] != 50
            ):
                raise ValueError(
                    f"NMR checkpoint or total budget mismatch for {run_id}"
                )
            inherited, _ = check_prefix(trial, fork)
            nmr_tools = {"carbon_nmr_spectra", "proton_nmr_spectra"}
            observed = {
                name
                for _, name, _, _ in recorded_results(
                    trial["messages"], inherited, nmr_tools
                )
            }
            if observed != nmr_tools:
                raise ValueError(
                    f"NMR milestone is missing an observed spectrum for {run_id}"
                )
        verdict = assess({"environment": env, "level": level, "task_id": task}, trial)
        messages = trial["messages"]
        cutoff = submission_boundary(messages)
        simulated = cutoff is not None and any(
            recorded_results(messages, cutoff, {"simulate_spectra"})
        )
        results.append(
            {
                **row,
                "level": level,
                "execution_id": trial["trial_id"],
                "source_execution_id": selected.get("execution_id", ""),
                "source_checkpoint": selected.get("commit", ""),
                "inherited_messages": inherited,
                "inherited_turns": selected.get("turns_before_fork", 0),
                "scientific_support": verdict.label,
                "rule": verdict.rule,
                "reason": verdict.reason,
                "recorded_simulation_before_submission": simulated,
                "tested_submitted_candidate_after_fork": any(
                    position >= inherited
                    for position in verdict.evidence.get(
                        "submitted_simulation_messages", []
                    )
                ),
                "evidence": json.dumps(verdict.evidence, sort_keys=True),
                "report_file": str(report_path),
            }
        )
    if any(len(configs) != 1 for configs in setups.values()):
        raise ValueError("NMR run settings differ within a task")
    if len({r["run_id"] for r in results}) != len(results) or set(queue) != {
        r["run_id"] for r in results
    }:
        raise ValueError("NMR queue coverage is incomplete or duplicated")
    return results


def summarize_nmr(results):
    summary = []
    for task in (*dict.fromkeys(r["task"] for r in results), "All tasks"):
        for arm in NMR_ARMS:
            runs = [
                r
                for r in results
                if r["arm"] == arm and (task == "All tasks" or task == r["task"])
            ]
            labels = Counter(r["scientific_support"] for r in runs)
            expected = 15 if task == "All tasks" else 5
            if len(runs) != expected:
                raise ValueError(f"Expected {expected} NMR reports for {task}/{arm}")
            summary.append(
                {
                    "task": task,
                    "arm": arm,
                    "total": len(runs),
                    **{label: labels[label] for label in LABELS},
                    "passes": sum(r["success"] == "True" for r in runs),
                    "recorded_simulation_before_submission": sum(
                        r["recorded_simulation_before_submission"] for r in runs
                    ),
                    "tested_submitted_candidate_after_fork": sum(
                        r["tested_submitted_candidate_after_fork"] for r in runs
                    ),
                }
            )
    return summary


def plot_nmr(summary, output):
    figure, axes = plt.subplots(1, 2, figsize=(8.8, 3.65), sharey=True)
    tasks = list(dict.fromkeys(r["task"] for r in summary if r["task"] != "All tasks"))
    cells = {(r["task"], r["arm"]): r for r in summary}
    for ax, (metric, title) in zip(
        axes,
        (("supported", "Verified NMR support"), ("passes", "Benchmark passes")),
        strict=True,
    ):
        for offset, (arm, color) in enumerate(
            zip(NMR_ARMS, ("#78618e", "#548477", "#398191"), strict=True)
        ):
            for index, task in enumerate(tasks):
                row = cells[task, arm]
                y = index + (offset - 1) * 0.21
                ax.barh(y, row[metric], color=color, height=0.16)
                ax.text(
                    row[metric] + 0.09,
                    y,
                    f"{row[metric]}/{row['total']}",
                    va="center",
                    fontsize=8,
                )
        ax.set_title(title)
        ax.set_xlim(0, 5.85)
        ax.set_xticks(range(6))
        ax.set_xlabel("Trials")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(
        range(len(tasks)), [t.removeprefix("10_15227_orgsyn_") for t in tasks]
    )
    axes[0].invert_yaxis()
    figure.suptitle(
        "Starting conditions for Opus 5.5 on Spectroscopy", fontweight="bold"
    )
    figure.legend(
        [Patch(color=color) for color in ("#78618e", "#548477", "#398191")],
        list(NMR_ARMS.values()),
        loc="lower center",
        ncol=3,
        frameon=False,
    )
    figure.tight_layout(rect=(0, 0.13, 1, 0.91))
    save_fig(figure, output, "nmr_support_by_start")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    forks = load_forks(args.export_dir)
    checkpoints, results = load_results(args.export_dir, forks)
    summary = summarize(checkpoints, results)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "children_scored.csv", results)
    write_csv(args.output_dir / "checkpoint_summary.csv", summary)
    plot_grid(summary, args.output_dir)
    plot_transitions(summary, args.output_dir)
    if (args.export_dir / "nmr_children.csv").is_file():
        nmr = load_nmr_results(args.export_dir, forks)
        nmr_summary = summarize_nmr(nmr)
        write_csv(args.output_dir / "nmr_children_scored.csv", nmr)
        write_csv(args.output_dir / "nmr_summary.csv", nmr_summary)
        plot_nmr(nmr_summary, args.output_dir)
    else:
        plot_spectroscopy_examples(results, args.output_dir)


if __name__ == "__main__":
    main()
