"""Plot the activity mix along normalized Mini v2 trial progress."""

import argparse
import csv
import gzip
import json
import logging
import lzma
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

import lama_aesthetics as lama
import matplotlib.pyplot as plt
import numpy as np
from common import DATA_CSV, GENERATIONS, ROOT, output_path, save
from matplotlib.patches import Patch

BINS = 50
MODEL_ONLY = "Model-only message"
OTHER = "Other tool"
TOOL_GROUPS = {
    "Read, inspect or search": """
        read_file cat_files Read list_files file_info grep read_mcp_resource
        list_mcp_resources webSearch browser_navigate Image_Analyzer imageView
        Document_Retrieval get_library_documentation reveal_examples inspect_failures
        get_nth_run_log keyword_log_extractor get_baseline get_budget get_template
        check_inventory get_available_reagents get_potential_metadata
        search_template_catalog_by_criteria search_catalog_by_smiles search_by_smiles
        is_buyable get_available_functional_groups lookup_precipitate_colors
        lookup_flame_colors
    """,
    "Run scientific tools": """
        apply_template simulate_spectra simulate_circuit_resistance
        simulate_color_mixture evaluate_candidate dry_run_policy query_student
        compare_runs validate_fit validate_circuit_topology validate_model_syntax
        validate_smiles verify_step verify_route check_smiles_reaction_template_matching
        mix_two_solutions add_a_solution filter_solution add_precipitate_to_solution
        checkout_color perform_flame_test measure_pH possible_cations possible_anions
        get_formula_from_smiles detect_functional_groups obtain_isomers_from_molecular_formula
        mass_spectrometry_spectra proton_nmr_spectra carbon_nmr_spectra
        ir_spectra hsqc_nmr_spectra hsqc_nmr_smr_spectra
        retrieve_dbe_formula retrieve_isotope_distribution retrieve_carbon_shifts
        retrieve_protons_shifts retrieve_aromatic_protons_shifts return_possible_fragments
        run_lammps visualisation_tool get_structure_from_mp_text convert_structure_to_lammps_data
        detect_protection_groups deprotect_molecule map_reaction_smiles stargazer_diagnostics
    """,
    "Run shell or code": """
        terminal mcp__terminal Bash commandExecution PythonREPL Code_Executor
        denario.execute_code execute_python_script
    """,
    "Write or edit files": "write_file Write Edit fileChange copy_file",
    "Explicit planning or workflow": """
        think task_tracker record_plan record_plan_constraints record_review
        record_status record_status_starter record_status_ender record_status_completed
        record_status_mid transfer_to_engineer post_execution_transfer propose_answer
    """,
    "Submit or finish": "submit_answer functions.submit_answer submit_policy terminate_session",
}
TOOL_ACTIVITY = {
    name.casefold(): activity
    for activity, names in TOOL_GROUPS.items()
    for name in names.split()
}
COLORS = {
    "Submit or finish": "#efac8c",
    "Write or edit files": "#edc16c",
    "Run shell or code": "#c7b9df",
    "Run scientific tools": "#97cfa4",
    "Explicit planning or workflow": "#68b5ad",
    MODEL_ONLY: "#bbc3cf",
    "Read, inspect or search": "#8fbaed",
    OTHER: "#858c97",
}
ACTIVITIES = {activity: i for i, activity in enumerate(COLORS)}
AGENTS = {
    "claude-code": "Claude Code",
    "codex": "Codex",
    "openhands": "OpenHands",
    "react": "ReAct",
    "ai-scientist": "AI Scientist",
    "denario": "Denario",
}
NATIVE_AGENTS = {"claude-code", "codex", "openhands"}
FAMILY_LABELS = {"Claude": "Claude", "OpenAI": "GPT", "Kimi": "Kimi"}


class ModelScaffold(NamedTuple):
    agent: str
    family: str
    generation: int
    model: str


def recorded_steps(trial: dict, agent: str, *, ordered: bool = True) -> list[str]:
    steps = []
    message_calls = Counter()
    for message in trial.get("messages") or []:
        if message.get("role") != "assistant":
            continue
        calls = message.get("tool_calls") or []
        time = (message.get("chronology") or {}).get("occurred_at")
        for call in calls:
            name = call.get("function", {}).get("name", "")
            steps.append((time, TOOL_ACTIVITY.get(name.casefold(), OTHER)))
            if agent == "ai-scientist":
                message_calls[name] += 1
        if not calls and (message.get("content") or message.get("reasoning_content")):
            steps.append((time, MODEL_ONLY))
    if agent == "ai-scientist":
        # Internal tool calls are recorded separately. Submission calls without
        # timestamps already appear as structured calls in the messages.
        untimed_calls = Counter()
        for call in trial.get("tool_calls") or []:
            name = call["tool_name"]
            if time := call.get("timestamp"):
                steps.append((time, TOOL_ACTIVITY.get(name.casefold(), OTHER)))
            else:
                untimed_calls[name] += 1
        unmatched = untimed_calls - message_calls
        if ordered:
            if unmatched or any(time is None for time, _ in steps):
                raise ValueError(
                    f"Cannot order AI Scientist activity for {trial['trial_id']}"
                )
            steps.sort(key=lambda step: datetime.fromisoformat(step[0]))
        else:
            steps.extend(
                (None, TOOL_ACTIVITY.get(name.casefold(), OTHER))
                for name in unmatched.elements()
            )
    return [activity for _, activity in steps]


def add_trial(aggregate: np.ndarray, activities: list[str]) -> None:
    count = len(activities)
    for step, activity in enumerate(activities):
        start, stop = step * BINS, (step + 1) * BINS
        for position in range(start // count, (stop - 1) // count + 1):
            overlap = min(stop, (position + 1) * count) - max(start, position * count)
            aggregate[ACTIVITIES[activity], position] += overlap / count


def summarize(data: Path):
    with data.open(newline="") as stream:
        runs = list(csv.DictReader(stream))
    aggregates = defaultdict(lambda: np.zeros((len(ACTIVITIES), BINS)))
    counts = Counter()
    skipped = 0
    for run in runs:
        path = ROOT / run["report_file"]
        reader = gzip.open if path.suffix == ".gz" else lzma.open
        key = ModelScaffold(
            run["agent"], run["family"], int(run["generation"]), run["model_label"]
        )
        with reader(path, "rt") as stream:
            report = json.load(stream)
        if sum(len(task["trials"]) for task in report["task_results"].values()) != int(
            run["trials"]
        ):
            raise ValueError(f"Trial count differs from the index for {path}")
        for task in report["task_results"].values():
            for trial in task["trials"]:
                activities = recorded_steps(trial, run["agent"])
                if activities:
                    add_trial(aggregates[key], activities)
                    counts[key] += 1
                else:
                    skipped += 1
    return aggregates, counts, skipped


def pool_rows(aggregates, counts, groups):
    return [
        (label, sum(aggregates[key] for key in keys), sum(counts[key] for key in keys))
        for label, keys in groups.items()
        if keys
    ]


def draw(rows, title, subtitle, suffix, *, compact=False):
    background = "white"
    text = "#2D3743"
    height = 0.70 * len(rows) + 2.0 if compact else 0.37 * len(rows) + 1.7
    fig, axes = plt.subplots(
        len(rows),
        sharex=True,
        squeeze=False,
        figsize=(lama.TWO_COL_WIDTH, height),
    )
    axes = axes[:, 0]
    fig.set_facecolor(background)
    x = np.arange(BINS + 1) * 100 / BINS
    for ax, (label, aggregate, count) in zip(axes, rows, strict=True):
        values = 100 * aggregate / count
        if not np.allclose(values.sum(axis=0), 100):
            raise ValueError(f"Activity shares do not sum to 100% for {label}")
        ax.set_facecolor(background)
        ax.stackplot(
            x,
            np.column_stack((values, values[:, -1])),
            colors=list(COLORS.values()),
            edgecolor=background,
            linewidth=0.25,
            step="post",
        )
        ax.set_ylim(0, 100)
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="x", colors=text, length=0, labelsize=8)
        ax.text(
            -0.02,
            0.5,
            label,
            transform=ax.transAxes,
            ha="right",
            va="center",
            color=text,
            fontsize=7.6,
        )
    axes[-1].set_xlim(0, 100)
    axes[-1].set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    axes[-1].set_xlabel("Normalized recorded steps", color=text, fontsize=9)
    fig.legend(
        handles=[
            Patch(facecolor=color, label=activity) for activity, color in COLORS.items()
        ],
        loc="lower center",
        bbox_to_anchor=(0.56, 0.036),
        ncol=2,
        frameon=False,
        labelcolor=text,
        fontsize=8,
    )
    fig.text(0.06, 0.963 if not compact else 0.94, title, color=text, fontsize=13)
    fig.text(0.06, 0.941 if not compact else 0.89, subtitle, color=text, fontsize=8)
    if compact:
        fig.subplots_adjust(
            left=0.18, right=0.97, top=0.84, bottom=1.27 / height, hspace=0.22
        )
    else:
        fig.subplots_adjust(left=0.27, right=0.97, top=0.918, bottom=0.17, hspace=0.23)
    save(fig, output_path(suffix))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_CSV)
    args = parser.parse_args()
    aggregates, counts, skipped = summarize(args.data)
    lama.get_style("main")
    keys = sorted(
        aggregates,
        key=lambda key: (list(AGENTS).index(key.agent), key.model, key.generation),
    )
    models = {f"{key.model} · {AGENTS[key.agent]}": [key] for key in keys}
    draw(
        pool_rows(aggregates, counts, models),
        "Activity across Mini v2 trials",
        f"{sum(counts.values()):,} trials with recorded steps · {skipped} without steps excluded",
        "activity_by_step",
    )

    scaffolds = {
        "ReAct": [key for key in keys if key.agent == "react"],
        "Native coding": [key for key in keys if key.agent in NATIVE_AGENTS],
        "AI Scientist": [key for key in keys if key.agent == "ai-scientist"],
        "Denario": [key for key in keys if key.agent == "denario"],
    }
    core = scaffolds["ReAct"] + scaffolds["Native coding"]
    families = {
        label: [key for key in core if key.family == family]
        for family, label in FAMILY_LABELS.items()
    }
    generations = {
        label: [key for key in core if key.generation == generation]
        for generation, label in enumerate(GENERATIONS, start=1)
    }
    for title, groups, note, suffix in (
        ("Activity by scaffold", scaffolds, "All model families", "scaffold"),
        ("Activity by model family", families, "Native coding and ReAct", "family"),
        (
            "Activity by model generation",
            generations,
            "Native coding and ReAct · Generations within each family",
            "generation",
        ),
    ):
        rows = pool_rows(aggregates, counts, groups)
        total = sum(count for _, _, count in rows)
        draw(
            rows,
            title,
            f"{note} · {total:,} trials with recorded steps",
            f"activity_by_step_{suffix}",
            compact=True,
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
