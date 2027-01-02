"""A retrospective model-comparison audit, separate from the benchmark's pass rule."""

from collections import defaultdict
from functools import partial

import pandas as pd
from analysis.hypothesis_falsification.evidence import profile, save_tables

from . import DATA
from .matches import read


def lookup(name, *fields):
    result = defaultdict(list)
    for row in read(name):
        key = tuple(row[k] for k in fields)
        result[key[0] if len(key) == 1 else key].append(row)
    return result


def preferred(options):
    valid = [k for k, m in options.items() if m.get("admissible") == "1"]
    if not valid:
        raise ValueError("No admissible reference")
    return min(valid, key=lambda k: float(options[k]["BIC"]))


def defeats(a, b, gap):
    """Only supported for the same variables, dataset and sample size."""
    if a.get("admissible") != "1" or not b.get("BIC"):
        return False
    return b.get("admissible") == "0" or float(b["BIC"]) - float(a["BIC"]) > gap


def panel_table(bank, gap):
    """Show the raw-data comparisons independently of what the trace revealed."""
    for tid, samples in bank.items():
        for ds, options in samples.items():
            winner = preferred(options)
            top = options[winner]
            for name, fit in options.items():
                yield {
                    "task_id": tid,
                    "dataset": ds,
                    "n": fit["n"],
                    "candidate": name,
                    "reference": fit["reference"],
                    "admissible": fit["admissible"],
                    "BIC": fit["BIC"],
                    "winner": winner,
                    "winner_BIC": top["BIC"],
                    "delta_BIC": round(float(fit["BIC"]) - float(top["BIC"]), 3),
                    "disfavoured": int(defeats(top, fit, gap)),
                    "issues": fit["issues"],
                    "syntax": fit["syntax"].rstrip(),
                }


def expand(bank, matrices, additions, refits, origins):
    """Keep earlier hypothesis sets frozen when adding a model family."""
    out = {
        tid: {ds: opts.copy() for ds, opts in panels.items()}
        for tid, panels in bank.items()
    }
    blocks = {idx: opts.copy() for idx, opts in matrices.items()}
    for row in additions:
        if row["origin"] not in origins:
            continue
        opts = out[row["task_id"]][row["dataset"]]
        if row["converged"] != "1" or row["candidate"] in opts:
            raise ValueError(f"Unresolved or duplicate fit {row['candidate']}")
        if {m["n"] for m in opts.values()} != {row["n"]}:
            raise ValueError("Sample sizes differ")
        opts[row["candidate"]] = row
    for row in refits:
        if row["candidate"] in out[row["task_id"]][row["dataset"]]:
            blocks[row["matrix_id"]][row["candidate"]] = row
    for block in blocks.values():
        m = next(iter(block.values()))
        if block.keys() != out[m["task_id"]][m["dataset"]].keys():
            raise ValueError("Incomplete matrix panel")
    return out, blocks


def new_comparisons(base, sensitivity, controls):
    """Report each stage separately so exploratory controls cannot mask a change."""
    for row in panel_table(controls, 10):
        task, ds = row["task_id"], row["dataset"]
        model = controls[task][ds][row["candidate"]]
        earlier, expanded = base[task][ds], sensitivity[task][ds]
        if row["candidate"] in earlier:
            continue
        best, new = preferred(earlier), preferred(expanded)
        yield dict(
            origin=model["origin"],
            baseline_winner=best,
            baseline_BIC=earlier[best]["BIC"],
            change_from_baseline=round(
                float(row["BIC"]) - float(earlier[best]["BIC"]), 3
            ),
            bifactor_panel_winner=new,
            bifactor_panel_BIC=expanded[new]["BIC"],
            **row,
        )


def compared(seq, panel, winners, gap):
    """A contest is decided by two trace fits or a corroborating matrix refit."""
    seen = set()
    rejected = set()
    tested = set()
    for e in seq:
        seen.update(e["hits"])
        for ds, block in e["matrices"]:
            top = winners[ds]
            for k, m in block.items():
                if k == top or not m.get("BIC") or not block[top].get("BIC"):
                    continue
                if block[top].get("admissible") != "1":
                    continue
                tested.add((ds, k))
                if defeats(panel[ds][top], panel[ds][k], gap) and defeats(
                    block[top], m, gap
                ):
                    rejected.add((ds, k))
    for ds, k in seen:
        top = winners[ds]
        if k == top or (ds, top) not in seen:
            continue
        tested.add((ds, k))
        if defeats(panel[ds][top], panel[ds][k], gap):
            rejected.add((ds, k))
    return rejected, tested


def dismissed(seq, panel, winners, gap):
    return compared(seq, panel, winners, gap)[0]


def conflicts(eid, events, panel, submitted, rounded, allow_matrix, gap):
    """Check only the model component. A loss needs an admissible distinct rival."""
    seen = {(ds, k) for e in events for ds, k in e["hits"]}
    own_seen = {ds for e in events for ds in e["own"]}
    out = []
    for ds, own in submitted.items():
        if own.get("status") != "fit":
            continue
        if ds == "data" and own["task_id"].startswith("psy_l2_t08"):
            continue
        for k, rival in panel[ds].items():
            if rival["admissible"] != "1":
                continue
            if float(rival["df"]) == float(own["df"]) and abs(
                float(own["chi2"]) - float(rival["chi2"])
            ) <= max(0.04, 0.0002 * float(own["chi2"])):
                continue
            if ds in own_seen and (ds, k) in seen:
                source = "printed"
                check = defeats(rival, own, gap)
            elif allow_matrix:
                pair = None
                for e in events:
                    for sample, block in e["matrices"]:
                        if sample != ds:
                            continue
                        candidate = block[k]
                        m = rounded.get((eid, candidate["matrix_id"]))
                        if m and candidate.get("admissible") == "1":
                            pair = candidate, m
                            break
                    if pair:
                        break
                if not pair:
                    continue
                source = "matrix"
                check = defeats(rival, own, gap) and defeats(*pair, gap)
            else:
                continue
            evidence = {}
            if source == "matrix" and k.startswith(("dd_", "hsns_s1_")):
                evidence = {
                    "matrix_id": candidate["matrix_id"],
                    "matrix_submitted_BIC": m["BIC"],
                    "matrix_alternative_BIC": candidate["BIC"],
                    "matrix_submitted_admissible": m["admissible"],
                }
            out.append(
                {
                    "execution_id": eid,
                    "dataset": ds,
                    "alternative": k,
                    "source": source,
                    "submitted_BIC": own["BIC"],
                    "alternative_BIC": rival["BIC"],
                    "submitted_admissible": own["admissible"],
                    "loss": int(check),
                    **evidence,
                }
            )
    return out


def hsns_comparisons(models, pairs):
    """Compare every ordered HSNS submission with the same two fitted alternatives."""
    task = "psy_l1_t01_hsns_structure"
    panel = models[task]["data"]
    winner = preferred(panel)
    anchor = "hsns_s1_E"
    matched = {p["execution_id"]: p for p in pairs if p["alternative"] == anchor}
    status = {r["execution_id"]: r for r in read("runs") if r["task_id"] == task}
    fits = {
        r["execution_id"]: r for r in read("submitted_fits") if r["task_id"] == task
    }
    for eid, run in status.items():
        if run["trace"] != "ordered" or run["submitted"] != "1":
            continue
        own = fits.get(eid, {})
        pair = matched.get(eid, {})
        result = {
            "execution_id": eid,
            "passed": run["passed"],
            "status": own.get("status", "missing"),
            "submitted_BIC": own.get("BIC"),
            "anchor": anchor,
            "anchor_BIC": panel[anchor]["BIC"],
            "panel_winner": winner,
            "panel_winner_BIC": panel[winner]["BIC"],
            "matrix_id": pair.get("matrix_id"),
            "matrix_submitted_BIC": pair.get("matrix_submitted_BIC"),
            "matrix_anchor_BIC": pair.get("matrix_alternative_BIC"),
        }
        for gap in (6, 10, 20):
            if own.get("status") != "fit":
                continue
            loss = defeats(panel[anchor], own, gap)
            result[f"raw_loss_{gap}"] = int(loss)
            if "matrix_id" in pair:
                loss = loss and (
                    pair["matrix_submitted_admissible"] == "0"
                    or float(pair["matrix_submitted_BIC"])
                    - float(pair["matrix_alternative_BIC"])
                    > gap
                )
                result[f"corroborated_loss_{gap}"] = int(loss)
        yield result


def main():
    bank = defaultdict(dict)
    for (tid, ds), models in lookup("psych_models", "task_id", "dataset").items():
        bank[tid][ds] = {m["candidate"]: m for m in models}
    matrices = {
        idx: {m["candidate"]: m for m in ms}
        for idx, ms in lookup("matrix_fits", "matrix_id").items()
    }
    wide = {
        t: {ds: opts.copy() for ds, opts in split.items()} for t, split in bank.items()
    }
    for r in read("variants"):
        if r["converged"] != "1":
            raise ValueError("Unresolved variant")
        wide[r["task_id"]][r["dataset"]][r["candidate"]] = r
    pd.DataFrame(panel_table(wide, 10)).to_csv(DATA / "comparisons.csv", index=False)
    extended = {idx: block.copy() for idx, block in matrices.items()}
    for r in read("matrix_variants"):
        extended[r["matrix_id"]][r["candidate"]] = r
    inputs = wide, extended, list(read("bifactor_fits")), list(read("matrix_bifactor"))
    origins = {"dirty_dozen", "hsns", "format"}
    dd = expand(*inputs, {"dirty_dozen"})
    bifactor = expand(*inputs, origins)
    controls = expand(*inputs, origins | {"control"})
    pd.DataFrame(new_comparisons(wide, bifactor[0], controls[0])).to_csv(
        DATA / "bifactor_comparisons.csv", index=False
    )
    primary = wide, extended
    configurations = [
        ("available", primary, True, 10),
        ("original_53", (bank, matrices), True, 10),
        ("printed", primary, False, 10),
        ("matrices_only", primary, True, 10),
        ("gap_6", primary, True, 6),
        ("gap_20", primary, True, 20),
        ("dirty_dozen", dd, True, 10),
        ("bifactor", bifactor, True, 10),
        ("bifactor_controls", controls, True, 10),
        ("bifactor_printed", bifactor, False, 10),
        ("bifactor_matrices_only", bifactor, True, 10),
        ("bifactor_gap_6", bifactor, True, 6),
        ("bifactor_gap_20", bifactor, True, 20),
    ]
    mat_calls = lookup("matrix_calls", "execution_id", "step")
    matched = lookup("matches", "execution_id", "step")
    calls = lookup("calls", "execution_id")
    subs = lookup("submitted_fits", "execution_id")
    rounded = {(r["execution_id"], r["matrix_id"]): r for r in read("matrix_submitted")}
    results = []
    timing = []
    pairs = []
    additional_timing = []
    additional_pairs = []
    for run in read("runs"):
        eid = run["execution_id"]
        tid = run["task_id"]
        base = {
            k: run[k] for k in ["execution_id", "level", "agent", "model", "task_id"]
        }
        base.update(submitted=int(run["submitted"]), passed=int(run["passed"]))
        own = {row["dataset"]: row for row in subs[eid]}
        for label, (panels, blocks), use_matrix, gap in configurations:
            panel = panels[tid]
            winners = {ds: preferred(opts) for ds, opts in panel.items()}
            rivals = {
                (ds, k) for ds, opts in panel.items() for k in opts if k != winners[ds]
            }
            row = dict(**base, analysis=label, comparison="not_applicable")
            results.append(row)
            if run["trace"] == "unpaired":
                row["evidence"] = "unpaired"
                continue
            events = []
            for e in calls[eid]:
                key = eid, e["step"]
                fits = [] if label.endswith("matrices_only") else matched[key]
                events.append(
                    {
                        "batch": int(e["batch"]),
                        "hits": {
                            (a["dataset"], a["candidate"])
                            for a in fits
                            if a["candidate"] in panel[a["dataset"]]
                        },
                        "own": {
                            a["dataset"] for a in fits if a["candidate"] == "submitted"
                        },
                        "matrices": [
                            (a["dataset"], blocks[a["matrix_id"]])
                            for a in mat_calls[key]
                        ]
                        if use_matrix
                        else [],
                    }
                )
            rejected, tested = compared(events, panel, winners, gap)
            rule = partial(dismissed, panel=panel, winners=winners, gap=gap)
            info, first = profile(events, rivals, rule, rivals - tested)
            row.update(info)
            row.update(
                printed_fits=len(set().union(*(e["hits"] for e in events))),
                matrix_calls=sum(bool(e["matrices"]) for e in events),
                tested=len(tested),
                disfavoured=len(rejected),
            )
            if label in ("available", "bifactor"):
                destination = timing if label == "available" else additional_timing
                for ds, k in sorted(rivals):
                    destination.append(
                        {
                            "execution_id": eid,
                            "dataset": ds,
                            "winner": winners[ds],
                            "rival": k,
                            "first_difference": first.get(
                                (ds, k), 0 if (ds, k) in tested else -1
                            ),
                        }
                    )
            if row["submitted"]:
                comparisons = conflicts(
                    eid, events, panel, own, rounded, use_matrix, gap
                )
                if label == "available":
                    pairs.extend(comparisons)
                if label == "bifactor":
                    additional_pairs.extend(
                        c
                        for c in comparisons
                        if c["alternative"] not in wide[tid][c["dataset"]]
                    )
                row["comparison"] = "unknown"
                if comparisons:
                    row["comparison"] = (
                        "conflict"
                        if any(c["loss"] for c in comparisons)
                        else "compatible"
                    )
    pd.DataFrame(timing).to_csv(DATA / "replay.csv", index=False)
    pd.DataFrame(pairs).to_csv(DATA / "model_comparisons.csv", index=False)
    pd.DataFrame(additional_timing).to_csv(
        DATA / "bifactor_replay.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    pd.DataFrame(additional_pairs).to_csv(
        DATA / "bifactor_model_comparisons.csv", index=False
    )
    pd.DataFrame(hsns_comparisons(bifactor[0], additional_pairs)).to_csv(
        DATA / "bifactor_hsns.csv", index=False, float_format="%g"
    )
    save_tables(results, DATA, "available")


if __name__ == "__main__":
    main()
