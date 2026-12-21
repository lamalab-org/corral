"""Finite model families with identical observed variables within each task."""

import re
from itertools import chain, combinations

from analysis.hypothesis_falsification.psyco.bifactor import DD, HSNS
from analysis.hypothesis_falsification.psyco.matches import read

from .originals import params

HS = "psy_l1_t01"
GROUP = "psy_l1_t05"
COR = "psy_l1_t09"
BIAS = "psy_l2_t01"
POP = "psy_l2_t03"
REP = "psy_l2_t08"


def family(short, name, spec):
    if name.startswith(("hsns_s1_", "dd_s1_")):
        return "S-1"
    if name.startswith("dd_si1_"):
        return "SI-1"
    if name.startswith("dd_classic"):
        return "orthogonal_bifactor"
    if name.startswith("split_"):
        return "factor_split"
    if short == REP:
        if "Format =~" in spec:
            return "format_factor"
        if "HSNS1 ~~ HSNS2" in spec:
            return "correlated_uniqueness"
        if spec.count("HSNS9") > 1:
            return "cross_loading"
        if "HSNS3 ~ gender" in spec:
            return "item_bias"
        return "basic"
    if short == BIAS:
        if name.startswith("control"):
            return "group_controls"
        return "item_bias" if re.search(r"HSNS\d+ ~ gender", spec) else "basic"
    if name.startswith("cross_"):
        return "cross_loading"
    if name == "three_plus_format":
        return "format_factor"
    return "basic"


def groups(spec):
    return [s.partition("=~")[0].strip() for s in spec.splitlines() if "=~" in s]


def nuisance(spec, items, name, free=False):
    """Indicator membership from the codebook. Keep the extra factor orthogonal."""
    marker = "" if free else "1*"
    return "\n".join(
        [
            spec,
            name + " =~ " + "+".join(marker + i for i in items),
            *[f"{name} ~~ 0*{x}" for x in groups(spec)],
        ]
    )


def extras(short, specs, items):
    base = specs.get("reference", specs.get("three_traits"))
    if short == REP:
        base = specs["no_format"]
    features = [i for i in items if i != "gender"]
    yield "random_intercept", "RIIFA", nuisance(base, features, "RI")
    if short in (HS, BIAS, GROUP, REP):
        # The classic bifactor has a specific factor even for the reference facet.
        lines = ["G =~ " + "+".join(chain.from_iterable(HSNS.values()))]
        lines.extend(f"S{k} =~ " + "+".join(g) for k, g in HSNS.items())
        lines.extend(
            f"{left} ~~ 0*{right}" for left, right in combinations(["G", "SE", "SV"], 2)
        )
        if short == GROUP:
            lines.append(base.splitlines()[1])
        if short in (BIAS, REP):
            lines.extend(f"{f} ~ gender" for f in ("G", "SE", "SV"))
            lines.extend(x for x in base.splitlines() if re.match("HSNS.* ~ gender", x))
        yield "hsns_orthogonal", "orthogonal_bifactor", "\n".join(lines)
    if short in (COR, POP):
        for f in DD:
            template = specs["dd_s1_" + f]
            a, b = ["S" + k for k in DD if k != f]
            new = template.replace(f"{a} ~~ {b}", f"{a} ~~ 0*{b}")
            assert new != template
            yield "restricted_s1_" + f, "restricted_S-1", new
            if short == POP:
                yield (
                    "restricted_s1_" + f + "_format",
                    "restricted_S-1",
                    specs["dd_s1_" + f + "_format"].replace(
                        f"{a} ~~ {b}", f"{a} ~~ 0*{b}"
                    ),
                )
        yield "higher_order", "higher_order", base + "\nDark =~ M+P+N"
        if short == COR:
            for name, members in [("hsns", features[:10]), ("dd", features[10:])]:
                yield "ri_" + name, "RIIFA", nuisance(base, members, "RI")
    if short in (POP, REP):
        pages = (
            [["DDP1", "DDP2", "DDN1", "DDN2"], ["DDM1", "DDM2", "DDP3", "DDN3"]]
            if short == POP
            else [
                ["HSNS4", "HSNS5", "HSNS7", "HSNS10"],
                ["HSNS1", "HSNS2"],
                ["HSNS8", "HSNS9"],
            ]
        )
        for j, page in enumerate(pages, 1):
            # Two correlated primary factors or more, and orthogonal page-specific variance.
            if len(page) >= 3:
                yield f"two_tier_{j}", "two_tier", nuisance(base, page, "Page", True)
            pairs = [f"{left} ~~ {right}" for left, right in combinations(page, 2)]
            if short != REP or j != 2:
                yield (
                    f"residual_page_{j}",
                    "correlated_uniqueness",
                    "\n".join([base, *pairs]),
                )
            if j > 1:
                yield f"fixed_page_{j}", "format_factor", nuisance(base, page, "Page")
        if short == REP:
            yield (
                "two_tier_all",
                "two_tier",
                nuisance(
                    nuisance(nuisance(base, pages[0], "Page", True), pages[1], "PairA"),
                    pages[2],
                    "PairB",
                ),
            )
        else:
            # Two substantive traits and two orthogonal page factors, within the four-factor limit.
            yield (
                "two_tier_all",
                "two_tier",
                nuisance(
                    nuisance(specs["merged_traits"], pages[0], "PageA"),
                    pages[1],
                    "PageB",
                ),
            )


def bank():
    out = {}
    for file in ("psych_models", "variants", "bifactor_fits"):
        for r in read(file):
            tid, name = r["task_id"], r["candidate"]
            spec = r["syntax"].replace(" | ", "\n")
            fam = family(tid[:10], name, spec)
            v = (fam, spec, file)
            assert out.setdefault(tid, {}).setdefault(name, v) == v
    for tid, choices in out.items():
        specs = {n: s for n, (_, s, _) in choices.items()}
        for name, fam, spec in extras(tid[:10], specs, params(tid)["items"]):
            assert name not in choices
            choices[name] = (fam, spec, "extension")
    return out
