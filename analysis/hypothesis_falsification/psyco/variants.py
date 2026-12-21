"""Generate a wider set of structural rivals without changing the existing 53 fits."""

import json
from itertools import combinations, product

from analysis.hypothesis_falsification.trajectory import write_csv
from corral_psychometrics.score import score_population_classification

from . import DATA
from .matches import read
from .matrices import matrix_results
from .reference import BASE, fit_panel, panels


def alternatives(task, specs):
    base = specs.get("reference", specs.get("three_traits"))
    lines = base.splitlines()
    result = {}
    if task in ("psy_l1_t01", "psy_l1_t05"):
        groups = [line.split("=~")[1].strip().split("+") for line in lines]
        for j in [0, 1]:
            for item in groups[j]:
                if task == "psy_l1_t01" and item == "HSNS9":
                    continue
                spec = lines.copy()
                spec[1 - j] += "+" + item
                result[f"cross_{item}"] = "\n".join(spec)
        if task == "psy_l1_t01":
            # Split either factor in two, with at least two items per factor.
            for j, group in enumerate(groups):
                for size in range(2, len(group) - 1):
                    for left in combinations(group, size):
                        if group[0] not in left:
                            continue
                        right = [k for k in group if k not in left]
                        result["split_" + "_".join(left)] = (
                            lines[1 - j]
                            + "\nA =~ "
                            + "+".join(left)
                            + "\nB =~ "
                            + "+".join(right)
                        )
    elif task in ("psy_l1_t09", "psy_l2_t03"):
        for i, j in combinations(range(len(lines)), 2):
            if task == "psy_l1_t09" and (i, j) == (0, 1):
                continue
            if task == "psy_l2_t03" and (i, j) == (0, 1):
                continue
            out = lines.copy()
            out[i] += "+" + out.pop(j).split("=~")[1].strip()
            result[f"merge_{i}_{j}"] = "\n".join(out)
        if task == "psy_l2_t03":
            result["one_factor"] = "All =~ " + "+".join(
                line.split("=~")[1].strip() for line in lines
            )
    elif task == "psy_l2_t01":
        bias = [x for x in lines if x.startswith("HSNS")]
        for n in (1, 2):
            for selected in combinations(bias, n):
                result["direct_" + "_".join(x.split()[0] for x in selected)] = (
                    "\n".join(x for x in lines if x not in bias or x in selected)
                )
    elif task == "psy_l2_t08":
        for fmt, cross, bias, resid in product([0, 1], repeat=4):
            if 3 - fmt - cross - bias + resid <= 1:
                continue
            spec = base if fmt else specs["no_format"]
            if not cross:
                spec = spec.replace("HSNS10+HSNS9", "HSNS10")
            if not bias:
                spec = spec.replace("HSNS3 ~ gender", "")
            if resid:
                spec += "\nHSNS1 ~~ HSNS2"
            result[f"format{fmt}_cross{cross}_bias{bias}_residual{resid}"] = spec
    assert len(set(result.values()) | set(specs.values())) == len(result) + len(specs)
    return result


def main():
    matrices = {x["matrix_id"]: x for x in read("matrix_fits")}
    models = []
    rounded = []
    classifications = []
    for task in sorted({r["task_id"] for r in read("psych_models")}):
        p = BASE / f"environments/level_{task[5]}/tasks_json/task_{task[8:10]}.json"
        params = json.loads(p.read_text())[0]["scoring_params"]
        ref = json.loads((BASE / params["truth_path"]).read_text())["scoring_reference"]
        for (
            ds,
            frame,
            items,
            specs,
            _,
        ) in panels(task[:10], params, ref):
            extra = alternatives(task[:10], specs)
            models.extend(fit_panel(task, ds, frame, items, extra, None, None))
            for idx, m in matrices.items():
                if m["task_id"] != task or m["dataset"] != ds:
                    continue
                assert items == m["items"].split()
                for k, spec in extra.items():
                    fit = matrix_results(
                        spec, items, json.loads(m["correlations"]), int(m["n"])
                    )
                    rounded.append(
                        dict(
                            matrix_id=idx,
                            task_id=task,
                            dataset=ds,
                            candidate=k,
                            **(fit or {}),
                        )
                    )
        if task.startswith("psy_l2_t03"):
            for r in read("runs"):
                if r["task_id"] != task or r["submitted"] != "1":
                    continue
                answer = {
                    "models": json.loads(r["specs"]),
                    "classifications": json.loads(r["classifications"]),
                }
                result = score_population_classification(answer, params, BASE)
                classifications.append(
                    dict(
                        execution_id=r["execution_id"],
                        passed=r["passed"],
                        refit_pass=int(result["score_binary"]),
                        **result["checks_vector"],
                    )
                )
    write_csv(DATA / "variants.csv", models)
    write_csv(DATA / "matrix_variants.csv", rounded)
    write_csv(DATA / "population_checks.csv", classifications)


if __name__ == "__main__":
    main()
