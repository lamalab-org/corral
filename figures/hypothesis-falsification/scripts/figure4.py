"""Reproduce all five panels of Figure 4 from the trial tables shipped with Corral."""

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from itertools import accumulate
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from figures.scripts.pass_metrics import pass_at_k

HERE = Path(__file__).resolve().parents[1]
DATA = HERE / "data"
STAGES = ("noticed", "suspected", "verified", "verified_any", "success")
MODELS = {
    "claude-opus-4-5-20251101": ("Claude Opus", "4.5"),
    "claude-opus-4-7": ("Claude Opus", "4.7"),
    "claude-opus-5-5": ("Claude Opus", "5.5"),
    "gpt-5-2025-08-07": ("GPT", "5"),
    "gpt-5.6-sol": ("GPT", "5.6 Sol"),
    "gpt-6.1-sol": ("GPT", "6.1 Sol"),
    "kimi-k2-0905": ("Kimi", "K2"),
    "kimi-k2.5": ("Kimi", "K2.5"),
    "kimi-k3.1-pro": ("Kimi", "K3.1 Pro"),
}


def read(name):
    with (DATA / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def audit_counts(rows):
    resolved = [r for r in rows if r["evidence"] == "unique"]
    errors = [r for r in rows if r["passed"] == "0"]
    checked = [r for r in errors if r["comparison"] in {"conflict", "compatible"}]
    return {
        "eligible": len(rows),
        "resolved": len(resolved),
        "failed_resolved": sum(r["passed"] == "0" for r in resolved),
        "failed_total": len(errors),
        "checked_failures": len(checked),
        "conflict": sum(r["comparison"] == "conflict" for r in checked),
    }


def mixture_replay(challenges):
    """Track both events on all contradicted submissions from panel c."""
    runs = challenges
    lengths = [int(r["calls"]) for r in runs]
    ruled_out, identified = Counter(), Counter()
    for r, length in zip(runs, lengths, strict=True):
        first = int(r["first_challenge"])
        if r["source"] != "mixture_replay" or not 1 <= first <= length:
            raise ValueError(f"Invalid mixture exclusion in {r['execution_id']}")
        ruled_out[first] += 1
        if bool(r["first_unique"]) != (r["evidence"] == "unique"):
            raise ValueError(f"Inconsistent identification in {r['execution_id']}")
        if r["first_unique"]:
            # The pinned CSV stores this nullable step number as a float.
            step = float(r["first_unique"])
            if not step.is_integer() or not first <= step <= length:
                raise ValueError(f"Invalid identification step in {r['execution_id']}")
            identified[int(step)] += 1

    # Index zero is the state before any operation. Once a run ends, its
    # events still count, even if it ended without a unique identification.
    steps = range(max(lengths) + 1)
    return {
        "agents": sorted({r["agent"] for r in runs}),
        "runs": len(runs),
        "last_common_step": min(lengths),
        "ruled_out": list(accumulate(ruled_out[i] for i in steps)),
        "identified": list(accumulate(identified[i] for i in steps)),
    }


def task_pass_at_five(rows):
    """Keep distinct levels and model/scaffold pairs separate until averaging."""
    cells = defaultdict(dict)
    for row in rows:
        key = tuple(
            row[k] for k in ("environment", "level", "task_id", "model", "agent")
        )
        trials = cells[key]
        repeat = int(row["trial"])
        if repeat in trials or float(row["success"]) not in (0, 1):
            raise ValueError(f"Duplicate or invalid trial for {key}")
        trials[repeat] = float(row["success"])
    if not cells or any(set(trials) != set(range(5)) for trials in cells.values()):
        raise ValueError("Pass@5 requires five distinct trials per task and arm")
    return mean(pass_at_k(mean(trials.values())) for trials in cells.values())


def stages(rows):
    counts = {"judged": len(rows)}
    for stage in STAGES:
        values = [float(r[stage]) for r in rows]
        if not set(values) <= {0, 1}:
            raise ValueError(f"Non-binary {stage}")
        counts[stage] = int(sum(values))
    counts["pass_at_5"] = task_pass_at_five(rows)
    return counts


def intervention_counts(rows, environment):
    """Estimate behavior on judged trials and compare outcomes on matched tasks."""
    groups = {}
    for r in rows:
        if r["environment"] != environment:
            continue
        key = (r["agent"], r["model"], r["level"], r["task_id"], r["trial"])
        group = groups.setdefault(r["condition"], {})
        if key in group:
            raise ValueError(f"Duplicate {environment} trial {key}")
        group[key] = r
    corrupted = groups["corrupted"]
    if corrupted.keys() != groups["baseline"].keys():
        raise ValueError(f"Unmatched {environment} intervention trials")
    judged = []
    for r in corrupted.values():
        if r["judged"] == "0":
            continue
        if r["judged"] != "1":
            raise ValueError(f"Invalid judgment status in {environment}")
        if not float(r["verified"]) <= float(r["suspected"]) <= float(r["noticed"]):
            raise ValueError("Invalid nested intervention flags")
        judged.append(r)
    # A wet-lab attribution names a cause. A spectroscopy resolution only
    # records what the agent did with the spectrum, not what it blamed.
    response = "attribution" if environment == "wet_lab" else "resolution"
    noticed = [r for r in judged if float(r["noticed"])]
    return {
        "unjudged": len(corrupted) - len(judged),
        "intervention": {
            f"{agent}/{model}": stages(
                [r for r in judged if (r["agent"], r["model"]) == (agent, model)]
            )
            for agent, model in sorted({(r["agent"], r["model"]) for r in judged})
        },
        "all_judged": stages(judged),
        "baseline_pass_at_5": task_pass_at_five(
            [
                groups["baseline"][key]
                for key, row in corrupted.items()
                if row["judged"] == "1"
            ]
        ),
        "after_noticing": {
            response: Counter(r[response] for r in noticed),
            "relied_on_input": sum(int(float(r["relied"])) for r in noticed),
        },
    }


def build_data():
    """Aggregate the interventions (a,b), submission audit (c,d) and replay (e)."""
    trials = read("trials.csv")
    challenges = read("first_challenge.csv")
    published = read("challenge_summary.csv")
    intervention = read("tool_corruption_trials.csv")
    models = {
        model: {"family": family, "version": version}
        for model, (family, version) in MODELS.items()
    }
    result = {
        "source": json.loads((DATA / "sources.json").read_text()),
        "models": models,
    }
    for env, name in (("WetLab", "wet_lab"), ("Spectra", "spectroscopy")):
        rows = [r for r in trials if r["environment"] == env]
        if {r["model"] for r in rows} != set(models):
            raise ValueError(f"{env} audit and figure model labels disagree")
        summary = audit_counts(rows)
        expected = next(r for r in published if r["environment"] == env)
        if any(n != int(expected[k]) for k, n in summary.items()):
            raise ValueError(f"{env} counts disagree with the published audit")
        conflicts = {r["execution_id"] for r in rows if r["comparison"] == "conflict"}
        followup = [r for r in challenges if r["environment"] == env]
        if len(followup) != summary["conflict"] or conflicts != {
            r["execution_id"] for r in followup
        }:
            raise ValueError(f"Unmatched challenges in {env}")
        summary["later_call"] = sum(int(r["subsequent_calls"]) > 0 for r in followup)
        if summary["later_call"] != int(expected["after_one"]):
            raise ValueError(f"{env} follow-up count disagrees with the audit")

        result[env] = {
            "audit": {
                model: audit_counts([r for r in rows if r["model"] == model])
                for model in models
            },
            "pooled": summary,
            **intervention_counts(intervention, name),
        }
        if env == "WetLab":
            result[env]["replay"] = mixture_replay(followup)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    destination = parser.add_mutually_exclusive_group()
    destination.add_argument(
        "--output-dir",
        type=Path,
        default=HERE,
        help="Directory for evidence.json and fig4-evidence.{pdf,svg} (default: figure directory)",
    )
    destination.add_argument(
        "--paper-dir",
        type=Path,
        help="Write directly to the manuscript layout, retaining its fig5-evidence filenames",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--json-only", action="store_true", help="Refresh only evidence.json"
    )
    mode.add_argument(
        "--from-json",
        action="store_true",
        help="Redraw from the destination's saved evidence.json without reading trial tables",
    )
    args = parser.parse_args()
    if args.paper_dir:
        data = args.paper_dir / "data/figures/evidence.json"
        stem = args.paper_dir / "figures/fig5-evidence"
    else:
        data = args.output_dir / "evidence.json"
        stem = args.output_dir / "fig4-evidence"
    if args.from_json:
        if not data.is_file():
            parser.error(f"Missing {data}. Run without --from-json to rebuild it.")
        snapshot = json.loads(data.read_text(encoding="utf-8"))
    else:
        snapshot = build_data()
        data.parent.mkdir(parents=True, exist_ok=True)
        data.write_text(
            json.dumps(snapshot, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    if not args.json_only:
        from draw_evidence import render

        stem.parent.mkdir(parents=True, exist_ok=True)
        render(snapshot, stem)


if __name__ == "__main__":
    main()
