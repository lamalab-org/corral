"""Fit a bounded panel of competing models on the scorer's complete-case samples."""

import json

import pandas as pd
import semopy
from analysis.hypothesis_falsification.trajectory import ROOT, tasks, write_csv
from corral_psychometrics.score import check_constraints, evaluate_model

from . import DATA

BASE = ROOT / "tasks/psychometrics"


def panels(task, params, ref):
    """Yield dataset, dataframe, variables, candidate name -> syntax, reference name."""
    folder = BASE / params["data_dir"]
    items = params["items"]

    def load(file):
        frame = pd.read_csv(folder / file, sep="\t")
        for col, val in params.get("subset", {}).items():
            frame = frame[frame[col].isin(val if isinstance(val, list) else [val])]
        return frame

    if task == "psy_l2_t03":
        names = {
            "population_a": "three_traits",
            "population_b": "merged_traits",
            "population_c": "three_plus_format",
            "population_d": "three_traits",
        }
        specs = {
            names[k]: v["reference_model_syntax"]
            for k, v in ref["population_models"].items()
        }
        for pop, file in params["reference_datasets"].items():
            yield pop, load(file), items, specs, names[pop]
        for case, frame in load("cases.csv").groupby("case_id"):
            yield case, frame, items, specs, None
        return

    syntax = ref["reference_model_syntax"]
    specs = {"reference": syntax}
    if task == "psy_l2_t08":
        # Keep all ten items, including the weak item, for every comparison.
        items = [*items, params["covariate"]]
        specs["no_format"] = "\n".join(
            line for line in syntax.splitlines() if not line.startswith("Format")
        )
        specs["no_cross_loading"] = syntax.replace("HSNS10+HSNS9", "HSNS10")
        specs["no_item_bias"] = syntax.replace("HSNS3 ~ gender", "")
        specs["extra_residual"] = syntax + "\nHSNS1 ~~ HSNS2"
        yield (
            "replication",
            load(params["replication_dataset"]),
            items,
            specs,
            "reference",
        )
    elif task == "psy_l2_t01":
        specs["no_item_bias"] = "\n".join(
            line for line in syntax.splitlines() if not line.startswith("HSNS")
        )
        for item in ("HSNS1", "HSNS3", "HSNS7", "HSNS8"):
            specs["omit_bias_" + item] = syntax.replace(f"{item} ~ gender", "")
    elif task == "psy_l1_t01":
        specs["one_factor"] = "F =~ " + "+".join(items)
        specs["orthogonal"] = syntax + "\nF1 ~~ 0*F2"
        specs["cross_loading_9"] = syntax.replace("HSNS10", "HSNS10+HSNS9")
    elif task == "psy_l1_t05":
        specs["one_factor"] = "F =~ " + "+".join(items)
        specs["orthogonal"] = syntax + "\nF1 ~~ 0*F2"
    elif task == "psy_l1_t09":
        specs["one_hsns"] = (
            "H =~ " + "+".join(items[:10]) + "\n" + "\n".join(syntax.splitlines()[2:])
        )
        specs["one_dirty_dozen"] = (
            "\n".join(syntax.splitlines()[:2]) + "\nD =~ " + "+".join(items[10:])
        )
    else:
        raise ValueError(task)
    frame = load(params["dataset"])
    if task == "psy_l1_t05":
        for gender, group in frame.groupby("gender"):
            yield f"gender_{int(gender)}", group, items, specs, "reference"
    yield "data", frame, items, specs, "reference"


def fit_panel(tid, dataset, data, items, specs, primary, stored):
    x = data[items].dropna().astype(float)
    for name, spec in specs.items():
        row = {
            "task_id": tid,
            "dataset": dataset,
            "candidate": name,
            "reference": int(name == primary),
            "n": len(x),
            "syntax": spec.replace("\n", " | "),
        }
        try:
            criteria, model = evaluate_model(spec, x, items)
        except ValueError as exc:
            yield dict(row, converged=0, admissible=0, issues=str(exc))
            continue
        checks, _ = check_constraints(model, criteria, {})
        table = model.inspect(std_est=True)
        loadings = table[(table.op == "~") & table.rval.isin(model.vars["latent"])]
        coefs = {
            f"{r.lval}~{r.rval}": round(float(r["Est. Std"]), 6)
            for _, r in loadings.iterrows()
        }
        correlations = table[
            (table.op == "~~")
            & (table.lval != table.rval)
            & table.rval.isin(model.vars["latent"])
            & table.lval.isin(model.vars["latent"])
        ]
        for _, r in correlations.iterrows():
            # semopy may report the same covariance in either orientation.
            coefs["~~".join(sorted((r.lval, r.rval)))] = round(float(r["Est. Std"]), 6)
        row.update(
            criteria,
            TLI=round(float(semopy.calc_stats(model)["TLI"].iloc[0]), 3),
            AIC_relative=round(criteria["chi2"] + 2 * criteria["n_free_parameters"], 3),
            converged=1,
            admissible=int(all(checks.values())),
            issues=" ".join(k for k, v in checks.items() if not v),
            # A collapsed latent variance makes standardized estimates undefined.
            standardized=json.dumps(coefs, sort_keys=True, allow_nan=False)
            if all(checks.values())
            else None,
        )
        if stored and name == primary:
            row["stored_BIC"] = stored["BIC"]
            row["BIC_drift"] = round(row["BIC"] - stored["BIC"], 3)
        yield row


def main():
    rows = []
    for level, ids in tasks("psychometrics").items():
        for tid in ids:
            short = tid[:10]
            path = BASE / f"environments/{level}/tasks_json/task_{short[-2:]}.json"
            (task,) = json.loads(path.read_text())
            if task["id"] != tid:
                raise ValueError(tid)
            params = task["scoring_params"]
            ref = json.loads((BASE / params["truth_path"]).read_text())[
                "scoring_reference"
            ]
            for dataset, frame, items, specs, primary in panels(short, params, ref):
                source = (
                    ref
                    if dataset == "data"
                    else ref.get("population_models", {}).get(dataset, {})
                )
                rows.extend(
                    fit_panel(
                        tid,
                        dataset,
                        frame,
                        items,
                        specs,
                        primary,
                        source.get("reference_criteria"),
                    )
                )
    write_csv(DATA / "psych_models.csv", rows)
    print(  # noqa: T201 - command-line progress
        pd.DataFrame(rows)[
            ["task_id", "dataset", "candidate", "n", "BIC", "BIC_drift", "admissible"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
