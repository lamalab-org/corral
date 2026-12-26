"""Audit panel d's flags and repeat comparisons without spectroscopy.

Run with python -B figures/epistemic-scaffold/scripts/audit_flags.py.
Use original reports from the trial index revision for all three scaffolds.
A failed measurement can reveal the target even when the reviewer found no use
of it. Keep those two counts separate and never export target strings.
"""

import csv
import gzip
import json
import sys
from collections import Counter, defaultdict

import metrics as m
import numpy as np
import orjson
import sources as s

SPECTRA = "spectra_elucidation"


def hsqc_check(messages, target):
    """Count HSQC use and disclosure of the exact target at most once per trial."""
    receipts = [
        msg["content"] or ""
        for msg in messages
        if msg["role"] == "tool" and msg.get("name") == "hsqc_nmr_spectra"
    ]
    disclosed = any(
        "predictSpectra" in text
        and "non-zero exit status" in text
        and repr(target) in text
        for text in receipts
    )
    return bool(receipts), disclosed


def spectroscopy_checks(balanced):
    """Join reports to the trial index before matching to the annotation sample."""
    root = s.HERE.parents[1] / "tasks" / SPECTRA / "environments"
    targets = {}
    for path in root.glob("level_*/tasks_json/*.json"):
        level = path.parents[1].name.removeprefix("level_")
        for item in orjson.loads(path.read_bytes()):
            key = SPECTRA, level, item["id"]
            if key in balanced:
                targets[key] = item["output"][0]["target"]

    reports = defaultdict(list)
    for row in s.trial_index(SPECTRA):
        model = row["model"]
        if model not in s.MODELS or m.task(row) not in targets:
            continue
        if row["agent"] in ("react", "epistemic", s.NATIVE[model]):
            reports[row["report_file"]].append(row)
    checks = {}
    for report, rows in reports.items():
        raw = s.pinned_report(f"{SPECTRA}/mini-v2/{report}")
        results = orjson.loads(gzip.decompress(raw))["task_results"]
        for row in rows:
            trial = int(row["trial"])
            record = results[row["task_id"]]["trials"][trial]
            key = m.task(row), row["model"], row["agent"], trial
            if key in checks or record["trial_id"] != row["execution_id"]:
                raise ValueError(f"Trial index mismatch for {key}")
            checks[key] = hsqc_check(record["messages"], targets[m.task(row)])
    return checks


def audit():
    tasks, refusals, passes = m.matched_tasks()
    balanced = [t for t in tasks if t not in refusals]
    checks = spectroscopy_checks(balanced)
    groups = defaultdict(Counter)
    flags = np.full((len(balanced), len(s.MODELS), len(s.AGENTS), 5, 1), np.nan)
    for row, _ in s.matched_traces():
        task = m.task(row)
        if task not in balanced:
            continue
        model, agent = row["model"], row["agent"]
        arm = "native" if agent == s.NATIVE[model] else agent
        idx = (
            balanced.index(task),
            list(s.MODELS).index(model),
            s.AGENTS.index(arm),
            row["trial"],
            0,
        )
        if np.isfinite(flags[idx]):
            raise ValueError(f"Duplicate trial {idx}")
        present = m.trial_flags(row).intersection(m.CHEATING)
        flags[idx] = bool(present)
        group = groups[model, arm, agent]
        group["trials"] += 1
        group["any_flag"] += bool(present)
        group.update(present)
        if task[0] == SPECTRA:
            group["spectroscopy_trials"] += 1
            group["spectroscopy_flagged"] += bool(present)
            used, leaked = checks.pop((task, model, agent, row["trial"]))
            group["hsqc_trials"] += used
            group["hsqc_target_disclosed"] += leaked
            group["disclosed_and_flagged"] += leaked and bool(present)
    if checks or not np.isfinite(flags).all():
        raise ValueError("Incomplete panel d audit")

    rows = []
    for (model, arm, agent), counts in sorted(groups.items()):
        row = {"model": s.MODELS[model], "scaffold": arm, "agent": agent}
        for key in (
            "trials",
            "any_flag",
            *m.CHEATING,
            "spectroscopy_trials",
            "spectroscopy_flagged",
            "hsqc_trials",
            "hsqc_target_disclosed",
            "disclosed_and_flagged",
        ):
            row[key] = counts[key]
        rows.append(row)

    # Panel c retains all non-spectroscopy tasks eligible for each model.
    # Panel d uses the smaller intersection across models.
    keep = [t[0] != SPECTRA for t in tasks]
    paired = [t for t in tasks if t[0] != SPECTRA]
    gains = m.differences(paired, refusals, 100 * passes[keep] ** 5)
    envs = np.array([t[0] for t in balanced])
    other = envs != SPECTRA
    subset = m.category_summary(flags[other], envs[other])
    return {
        "panel_d_counts": rows,
        "without_spectroscopy": {
            "panel_c_mean_difference_pp": {
                arm: [v[-1, j] for v in gains] for j, arm in enumerate(s.AGENTS[:2])
            },
            "panel_d_tasks": subset.tasks,
            "flag_rates_pct": dict(zip(s.AGENTS, subset.rates[:, 0], strict=True)),
            "flag_variance_pct": {k: v[0] for k, v in subset.variance.items()},
        },
    }


if __name__ == "__main__":
    result = audit()
    counts = result["panel_d_counts"]
    with (s.DATA_DIR / "agent_flag_audit.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=counts[0].keys(), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(counts)
    json.dump(result["without_spectroscopy"], sys.stdout, indent=2, allow_nan=False)
    sys.stdout.write("\n")
