"""Fit reference-facet and reference-item bifactor models for a Psyco sensitivity analysis."""

import json
from itertools import chain, combinations

from analysis.hypothesis_falsification.trajectory import write_csv
from corral_psychometrics.score import observed_in_spec, validate_syntax

from . import DATA
from .matches import read
from .matrices import matrix_results
from .reference import BASE, fit_panel, panels

DD = {k: [f"DD{k}{i}" for i in range(1, 5)] for k in "MPN"}
HSNS = {
    "E": ["HSNS1", "HSNS4", "HSNS5", "HSNS6", "HSNS8", "HSNS10"],
    "V": ["HSNS2", "HSNS3", "HSNS7", "HSNS9"],
}


def block(groups, anchor):
    """The reference has no specific loading. The general marker is a reference item."""
    items = [item for group in groups.values() for item in group]
    if anchor == "orthogonal":
        reference = []
    elif anchor in groups:
        reference = groups[anchor]
    elif anchor in items:
        reference = [anchor]
    else:
        raise ValueError(anchor)
    order = reference + [item for item in items if item not in reference]
    lines = ["G =~ " + "+".join(order)]
    factors = ["G"]
    for k, members in groups.items():
        others = [x for x in members if x not in reference]
        if others:
            factors.append("S" + k)
            lines.append(f"S{k} =~ " + "+".join(others))
            lines.append(f"G ~~ 0*S{k}")
    for left, right in combinations(factors[1:], 2):
        fixing = "0*" if anchor == "orthogonal" else ""
        lines.append(f"{left} ~~ {fixing}{right}")
    return lines, factors


def candidates(short, specs):
    """Change one instrument at a time and preserve the other instrument's factors."""
    if short in ("psy_l1_t09", "psy_l2_t03"):
        other = specs["reference"].splitlines()[:2] if short == "psy_l1_t09" else []
        for anchor in [*DD, *chain.from_iterable(DD.values()), "orthogonal"]:
            lines, factors = block(DD, anchor)
            family = (
                ("s1" if anchor in DD else "si1")
                if anchor != "orthogonal"
                else "classic"
            )
            name = f"dd_{family}_{anchor}"
            yield name, "dirty_dozen", "\n".join(other + lines)
            if short == "psy_l2_t03" and anchor in DD:
                fmt = next(
                    x
                    for x in specs["three_plus_format"].splitlines()
                    if x.startswith("Format =~")
                )
                yield (
                    name + "_format",
                    "format",
                    "\n".join(lines + [fmt] + [f"Format ~~ 0*{k}" for k in factors]),
                )
    if short == "psy_l2_t03":
        return
    base = specs["reference"].splitlines()
    if short == "psy_l2_t01":
        # Post-hoc controls: separate the effect of freeing the factor residual
        # covariance from the item 9 cross-loading in the data generator.
        for cov, cross in [(True, False), (False, True), (True, True)]:
            lines = base.copy()
            if cov:
                lines.append("F1 ~~ F2")
            if cross:
                lines[0] += "+HSNS9"
            yield (
                f"control_cov{int(cov)}_cross{int(cross)}",
                "control",
                "\n".join(lines),
            )
    for anchor in HSNS:
        lines, factors = block(HSNS, anchor)
        if short == "psy_l1_t05":
            lines.append(base[1])  # Separate Dirty Dozen narcissism factor.
        elif short == "psy_l1_t09":
            lines.extend(base[2:])
        elif short in ("psy_l2_t01", "psy_l2_t08"):
            # Conditional orthogonality of the general and specific residuals.
            lines.extend(f"{k} ~ gender" for k in factors)
            lines.extend(x for x in base if x.startswith("HSNS") and "~ gender" in x)
            if short == "psy_l2_t08":
                lines.append(next(x for x in base if x.startswith("Format =~")))
                lines.extend(f"Format ~~ 0*{k}" for k in factors)
                yield (
                    "hsns_s1_" + anchor + "_residual",
                    "hsns",
                    "\n".join([*lines, "HSNS1 ~~ HSNS2"]),
                )
        elif short != "psy_l1_t01":
            raise ValueError(short)
        yield "hsns_s1_" + anchor, "hsns", "\n".join(lines)


def main():
    matrices = {x["matrix_id"]: x for x in read("matrix_fits")}
    models, rounded = [], []
    for task in sorted({r["task_id"] for r in read("psych_models")}):
        path = BASE / f"environments/level_{task[5]}/tasks_json/task_{task[8:10]}.json"
        params = json.loads(path.read_text())[0]["scoring_params"]
        limit = params.get("syntax_whitelist", params)["max_factors"]
        truth = json.loads((BASE / params["truth_path"]).read_text())[
            "scoring_reference"
        ]
        for ds, frame, items, specs, _ in panels(task[:10], params, truth):
            extra, origins = {}, {}
            for name, origin, syntax in candidates(task[:10], specs):
                cleaned = validate_syntax(syntax, items, limit)
                assert set(observed_in_spec(cleaned, items)) == set(items)
                assert name not in extra
                assert cleaned not in extra.values()
                extra[name], origins[name] = cleaned, origin
            models.extend(
                dict(origin=origins[row["candidate"]], **row)
                for row in fit_panel(task, ds, frame, items, extra, None, None)
            )
            for idx, m in matrices.items():
                if m["task_id"] != task or m["dataset"] != ds:
                    continue
                assert items == m["items"].split()
                assert int(m["n"]) == len(frame[items].dropna())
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
    write_csv(DATA / "bifactor_fits.csv", models)
    write_csv(DATA / "matrix_bifactor.csv", rounded)


if __name__ == "__main__":
    main()
