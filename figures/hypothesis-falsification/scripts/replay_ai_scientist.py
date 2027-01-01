"""Reproduce the AI Scientist trial table from the published simulator comparisons.

The Figure 4 refresh also verifies the candidate comparisons for all other agents.
Run this entry point to regenerate only data/ai_scientist_trials.csv.
"""

import ast
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

from figure4 import DATA
from pyarrow import parquet

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from figures.scripts import figure_data as release

ENVIRONMENTS = {"wetlab": "WetLab", "spectra_elucidation": "Spectra"}


def rows(config):
    path = release.shard(release.SIMULATIONS, "data/" + config)
    for batch in parquet.ParquetFile(path).iter_batches(batch_size=8192):
        yield from batch.to_pylist()


def replay():
    """Recover identification and challenge times from per-candidate mismatches."""
    trials = {r["execution_id"]: r for r in release.evidence()}
    assignments = defaultdict(list)
    for row in rows("wetlab_assignments"):
        eid = row["execution_id"]
        if row["task_id"] != trials[eid]["task_id"]:
            raise ValueError(f"Incorrect submitted mixture for {eid}")
        assignments[eid].append(row)

    for env, prefix, field, expected in (
        ("wetlab", "wetlab", "substitution", 152159),
        ("spectra_elucidation", "spectra", "candidate", 529620),
    ):
        panel = defaultdict(set)
        for row in rows(prefix + "_candidates"):
            if not row["is_target"] and row.get("status", "clear") == "clear":
                panel[row["task_id"]].add(row[field])
        steps = defaultdict(dict)
        for row in rows(prefix + "_replay"):
            eid = row["execution_id"]
            trial = trials[eid]
            candidate, step = row[field], row["first_difference"]
            if (
                trial["environment"] != env
                or trial["task_id"] != row["task_id"]
                or candidate in steps[eid]
                or not -1 <= step <= trial["calls"]
            ):
                raise ValueError(f"Invalid candidate comparison for {eid}")
            steps[eid][candidate] = step
        if sum(map(len, steps.values())) != expected:
            raise ValueError(f"Incomplete {prefix} replay")
        for eid, trial in trials.items():
            if trial["environment"] != env:
                continue
            differences = steps.get(eid, {})
            if trial["evidence"] in {"unpaired", "target_mismatch"}:
                if differences:
                    raise ValueError(f"Unexpected comparisons for {eid}")
                continue
            if differences.keys() != panel[trial["task_id"]]:
                raise ValueError(f"Candidate coverage mismatch for {eid}")
            values = set(differences.values())
            # Zero denotes a compatible alternative. -1 denotes an unresolved one.
            state = (
                "ambiguous"
                if 0 in values
                else "unresolved"
                if -1 in values
                else "unique"
            )
            first = max(values) if state == "unique" else None
            if (state, first) != (trial["evidence"], trial["first_unique"]):
                raise ValueError(f"Identification mismatch for {eid}")
            if trial["comparison"] == "conflict":
                if env == "wetlab":
                    # Only clear starting mixtures enter the simulator replay.
                    matches = [
                        r
                        for r in assignments[eid]
                        if r["status"] != "initial_precipitate"
                    ]
                    if not matches or any(r["status"] != "different" for r in matches):
                        raise ValueError(f"Inconsistent submitted mixture for {eid}")
                    first = max(r["first_difference"] for r in matches)
                else:
                    first = differences[trial["submitted_candidate"]]
                if first != trial["first_challenge"]:
                    raise ValueError(f"Challenge time mismatch for {eid}")
    return list(trials.values())


def simulation_checks(calls, submitted, alternatives, measured):
    """Compare same-trial NMR returns, keeping failed requests distinct from evidence."""
    from rdkit import Chem

    requested = set()
    matches, conflicts = defaultdict(set), defaultdict(set)
    for call in calls:
        if call["tool_name"] != "simulate_spectra":
            continue
        mol = Chem.MolFromSmiles(call["arguments"]["smiles"])
        if mol is None:
            continue
        structure = Chem.MolToSmiles(mol, isomericSmiles=False)
        requested.add(structure)
        if call["status"] != "completed":
            continue
        # The reports store Python dictionary literals, including per-mode failures.
        try:
            result = ast.literal_eval(call["result"])
        except (ValueError, SyntaxError):
            continue
        if not isinstance(result, dict):
            continue
        for mode, value in measured.items():
            prediction = result.get(mode)
            if isinstance(prediction, str) and prediction.startswith("Deltas"):
                (matches if prediction == value else conflicts)[structure].add(mode)

    matched = matches.get(submitted, set()) if submitted not in conflicts else set()
    excluded = {
        s for s, modes in conflicts.items() if s != submitted and modes & matched
    }
    return {
        "unresolved": len(alternatives),
        "submitted_match": bool(matched),
        "paired": bool(excluded),
        "requested": len(alternatives & requested),
        "no_prediction": len(
            (alternatives & requested) - matches.keys() - conflicts.keys()
        ),
        "excluded": len(alternatives & excluded),
    }


def unresolved_spectra_checks():
    """Link the fixed replay panel to actual requests, including all scaffolds."""
    trials = {
        t["execution_id"]: t
        for t in release.evidence()
        if t["environment"] == "spectra_elucidation"
        and t["eligible"]
        and t["success"]
        and t["evidence"] == "unresolved"
    }
    structures = {
        (r["task_id"], r["candidate"]): r["smiles"] for r in rows("spectra_candidates")
    }
    alternatives = defaultdict(set)
    for r in rows("spectra_replay"):
        eid = r["execution_id"]
        if eid in trials and r["first_difference"] == -1:
            alternatives[eid].add(structures[r["task_id"], r["candidate"]])
    measured = defaultdict(dict)
    keys = {"h": "h_nmr", "c": "c13_nmr"}
    for r in rows("observations"):
        eid = r["execution_id"]
        if eid in trials and r["mode"] in keys:
            key = keys[r["mode"]]
            if measured[eid].setdefault(key, r["observed"]) != r["observed"]:
                raise ValueError(f"Inconsistent sample NMR measurements for {eid}")

    checks = {}
    for study in ("mini", "epistemic"):
        for row in release.report_rows(
            "traces",
            "execution_id",
            "tool_calls_json",
            part=study + "-spectra_elucidation",
        ):
            eid = row["execution_id"]
            if eid not in trials:
                continue
            trial = trials[eid]
            if eid in checks or not alternatives[eid] or not measured[eid]:
                raise ValueError(f"Invalid unresolved spectroscopy trial {eid}")
            checks[eid] = simulation_checks(
                json.loads(row["tool_calls_json"]),
                structures[trial["task_id"], trial["submitted_candidate"]],
                alternatives[eid],
                measured[eid],
            )
    if checks.keys() != trials.keys():
        raise ValueError("Missing spectroscopy traces")
    return checks


def write_scientists(trials):
    fields = [
        "environment",
        "model",
        "agent",
        "execution_id",
        "passed",
        "evidence",
        "comparison",
    ]
    DATA.mkdir(parents=True, exist_ok=True)
    with (DATA / "ai_scientist_trials.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=fields, lineterminator="\n", extrasaction="ignore"
        )
        writer.writeheader()
        for row in trials:
            if row["agent"] == "ai-scientist" and row["eligible"]:
                writer.writerow(
                    dict(
                        row,
                        environment=ENVIRONMENTS[row["environment"]],
                        passed=int(row["success"]),
                    )
                )


if __name__ == "__main__":
    write_scientists(replay())
