"""Export the level-level source CSV used by every mini-v2 report plot."""

from __future__ import annotations

import csv
import json
import logging
from datetime import date

from common import (
    COLORS,
    DATA_CSV,
    ENVIRONMENTS,
    FAMILIES,
    GENERATIONS,
    PANELS,
    RELEASE_DATES_CSV,
    RESEARCH_AGENTS,
    ROOT,
)

LOGGER = logging.getLogger(__name__)


def main() -> None:
    manifest = json.loads((ROOT / "src/corral/subsets/corral_mini_v2.json").read_text())
    models = {
        model: (family, generation, settings["native"])
        for family, settings in FAMILIES.items()
        for generation, model in enumerate(settings["models"], start=1)
    }
    with RELEASE_DATES_CSV.open(newline="") as handle:
        releases = {r["model"]: r for r in csv.DictReader(handle)}
    if set(releases) != set(models):
        raise ValueError("Release metadata does not match the nine benchmark models")
    for release in releases.values():
        date.fromisoformat(release["release_date"])
    rows = []
    for environment, label in ENVIRONMENTS.items():
        source = ROOT / "reports" / environment / "mini-v2/runs.csv"
        levels = {
            int(level.removeprefix("level_"))
            for level in manifest["tasks_by_environment"][environment]
        }
        with source.open(newline="") as handle:
            runs = list(csv.DictReader(handle))
        for run in runs:
            agent = run["agent"]
            if agent == "epistemic":
                # Supplemental epistemic variants are indexed alongside benchmark runs.
                continue
            family, generation, native = models[run["model"]]
            if agent in RESEARCH_AGENTS and family == "Claude":
                panel = "Research agents"
                panel_label = RESEARCH_AGENTS[agent]
            elif agent in (native, "react"):
                panel = "ReAct" if agent == "react" else "Native agents"
                panel_label = PANELS[panel]
            else:
                raise ValueError(f"Unexpected agent/model pairing: {run['run_id']}")
            # AFM reuses eight task-matched runs with their original run IDs.
            if int(run["level"]) not in levels:
                raise ValueError(f"Unexpected level: {run['run_id']}")
            if tuple(
                int(run[key]) for key in ("tasks", "trials_per_task", "trials")
            ) != (3, 5, 15):
                raise ValueError(f"Unexpected task/trial counts: {run['run_id']}")
            rows.append(
                {
                    "environment": environment,
                    "environment_label": label,
                    "level": int(run["level"]),
                    "family": family,
                    "agent": agent,
                    "panel": panel,
                    "panel_label": panel_label,
                    "model": run["model"],
                    "model_id": run["model_id"],
                    **{
                        key: value
                        for key, value in releases[run["model"]].items()
                        if key != "model"
                    },
                    "generation": generation,
                    "generation_label": GENERATIONS[generation - 1],
                    **{
                        key: int(run[key])
                        for key in (
                            "tasks",
                            "trials_per_task",
                            "trials",
                            "passes",
                            "error_trials",
                        )
                    },
                    "pass_at_1": float(run["pass_at_1"]),
                    "pass_at_5": float(run["pass_at_k"]),
                    "pass_pow_5": float(run["pass_hat_k"]),
                    "family_color": COLORS[family],
                    "run_id": run["run_id"],
                    "report_file": str(
                        source.parent.relative_to(ROOT) / run["report_file"]
                    ),
                    "report_sha256": run["report_sha256"],
                }
            )
    expected = {
        (family, generation, panel)
        for family in FAMILIES
        for generation in (1, 2, 3)
        for panel in PANELS
    }
    common = {
        environment
        for environment in ENVIRONMENTS
        if {
            (r["family"], r["generation"], r["panel"])
            for r in rows
            if r["environment"] == environment and r["panel"] in PANELS
        }
        == expected
    }
    for row in rows:
        row["include_in_environment_average"] = (
            row["environment"] in common and row["panel"] in PANELS
        )
    if not rows:
        raise ValueError("No mini-v2 report rows found")
    DATA_CSV.parent.mkdir(parents=True, exist_ok=True)
    with DATA_CSV.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    LOGGER.info("Saved %s rows to %s", len(rows), DATA_CSV)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
