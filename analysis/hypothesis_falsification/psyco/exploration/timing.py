"""Conservative fit timing from model syntax and returned numerical evidence.

No execution or evaluation of source code. Missing observations remain unknown.
"""

import ast
import csv
import gzip
import json
import re
import warnings
from collections import defaultdict

import pandas as pd
from analysis.hypothesis_falsification.psyco.matches import read, signatures
from analysis.hypothesis_falsification.trajectory import write_csv

from . import CALLS, OUT

ITEM = r"(?:HSNS(?:10|[1-9])|DD[MPN][1-4])"
NAME = r"[A-Za-z_]\w*"
LOADING = re.compile(rf"^\s*({NAME})\s*=~\s*(.+)")
FIT = re.compile(r"(?:\.fit\s*\(|\bfit(?:_\w+)?\s*\(|\bcalc_stats\s*\()", re.I)
STATS = re.compile(
    r"(?:CFI|TLI|RMSEA|SRMR|chi[_ -]?2|\bBIC\b|\bAIC\b|Est\. Std|Est\. Std\.)", re.I
)
ESTIMATE = re.compile(rf"(?:^|\s)({ITEM})\s+(~~?)\s+({NAME})\s+[-+]?\d+(?:\.\d+)?")
NUMBER = re.compile(r"(?<!\w)\-?\d*\.\d+")
METHOD = re.compile(r"method|format|style|page|wording|acquies|^RI$|^METH", re.I)


def identify(spec):
    """Classify a literal path specification by its structure, independent of fit."""
    links = defaultdict(set)
    fixed = defaultdict(int)
    categories = set()
    for raw in spec.replace(" | ", "\n").splitlines():
        line = raw.split("#")[0].strip()
        match = LOADING.match(line)
        if match:
            name, rhs = match.groups()
            for v in rhs.split("+"):
                value, star, var = v.strip().rpartition("*")
                if star and re.fullmatch(r"[+-]?0(?:\.0*)?", value):
                    continue
                if re.fullmatch(NAME, var):
                    links[name].add(var)
                    if star and re.fullmatch(r"1(?:\.0*)?", value):
                        fixed[name] += 1
        cov = re.fullmatch(rf"({ITEM})\s*~~\s*({ITEM})", line)
        if cov and cov[1] != cov[2]:
            categories.add("correlated_uniqueness")
        if re.match(rf"{ITEM}\s*~\s*gender\b", line):
            categories.add("item_bias")
    facets = set(links)
    if any(v & facets for v in links.values()):
        categories.add("higher_order")
    observed = set().union(*links.values()) - facets
    if len(observed) < 4 or any(not re.fullmatch(ITEM, x) for x in observed):
        return set()
    for name, members in links.items():
        others = set().union(*(s for k, s in links.items() if k != name))
        overlap = members & others
        if not overlap:
            continue
        if (
            len(members) >= 10
            and fixed[name] == len(members)
            and len(overlap) >= len(members) - 1
        ):
            categories.add("RIIFA")
        elif (
            len(members) >= 10
            and len(overlap) >= 4
            and (members == observed or len(members) == 12)
        ):
            categories.add("bifactor")
        elif overlap == members and (
            METHOD.search(name) or fixed[name] == len(members)
        ):
            categories.add("method_factor")
        else:
            categories.add("cross_loading")
    if categories & {"RIIFA", "method_factor", "bifactor"}:
        categories.discard("cross_loading")
    return categories or {"basic"}


def code_of(row):
    a = row["args"]
    if "blocks" in a:
        return "\n".join(b.get("code", "") for b in a["blocks"] if isinstance(b, dict))
    return a.get("command", a.get("input_code", ""))


def literals(code):
    """Recover complete literal models only. Leave dynamic templates unresolved."""
    if "=~" not in code:
        return []
    chunks = re.findall(r"<<[- ]*['\"]?(\w+)['\"]?\s*\n(.*?)\n\1\b", code, re.S)
    blocks = [body for _, body in chunks] or [code]
    out = []
    for block in blocks:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                tree = ast.parse(block)
        except (ValueError, SyntaxError, RecursionError):
            continue
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and "=~" in node.value
            ):
                spec = node.value.strip()
                fam = identify(spec)
                if fam:
                    out.append((spec, fam))
    return out


def resolved(text, models):
    # A three-trait CFA and higher-order representation can have the same
    # chi-square and df. Never credit an extension using that collision.
    positions = defaultdict(set)
    for i, (offset, _) in signatures(text, models, single_line=True).items():
        positions[offset].add(models[i]["family"])
    return {f for v in positions.values() if len(v) == 1 for f in v}


def matches(text, models):
    """Keep row-level matches or single-model blocks with a labelled statistic."""
    hit = resolved(text, models)
    # A transposed semopy summary or a header and one line of numbers.
    for match in re.finditer(r"(?im)^\s*(?:DoF|df)\s+.*$", text):
        lines = text[match.start() : match.end() + 550].strip().splitlines()
        if not lines:
            continue
        if re.search(r"chi[_ -]?2", lines[0], re.I):
            block = " ".join(lines[:2])
        else:
            rows = []
            for line in lines:
                if not re.match(
                    r"(?i)^\s*(?:DoF|df|chi2|chi-square|CFI|GFI|AGFI|NFI|TLI|RMSEA)\s+",
                    line,
                ):
                    break
                rows.append(line)
            block = " ".join(rows)
        if block:
            hit.update(resolved(block, models))
    return hit


def detect(r, models):
    code = code_of(r)
    text = r["result"]
    stats = STATS.search(text) and NUMBER.search(text)
    numeric = matches(text, models)
    if re.search(r"(?im)^\s*(?:\d+\s+)?ResponseStyle\s+~~\s+\w+\s+-?\d+\.\d+", text):
        numeric.add("response_style")
    for tag in re.finditer(r"(?i)\b(bi[-_ ]?factor|response[_ ]?style)\b", text):
        window = " ".join(text[tag.start() : tag.end() + 130].splitlines()[:2])
        if re.search(r"(?i)(?:CFI|RMSEA|chi2)['\s:=\"]{1,8}-?\d*\.\d+", window):
            numeric.add(
                "bifactor" if tag[1].lower().startswith("bi") else "response_style"
            )
    if numeric:
        return numeric, "fit_output"
    options = literals(code) if stats and FIT.search(code) else []
    if (
        len(options) == 1
        and not re.search(
            "did not converge|solver didn't converge|error:|failed to fit", text, re.I
        )
        and code.count("=~") == options[0][0].count("=~")
    ):
        # A visible model and a fitted return in one call; ambiguous batches excluded.
        return options[0][1], "literal_and_fit"
    # Identify extensions directly from a printed parameter table. Absence of
    # paths in a possibly truncated table cannot certify a basic model.
    seen = set()
    for rows in re.split(r"\blval\s+op\s+rval\b", text)[1:]:
        table = []
        for line in rows.splitlines()[1:]:
            m = ESTIMATE.search(line)
            if m:
                table.append(m.groups())
            elif table and not line.strip():
                break
        load = defaultdict(set)
        for item, op, var in table:
            if op == "~~" and re.fullmatch(ITEM, var) and item != var:
                seen.add("correlated_uniqueness")
            if op == "~" and var == "gender":
                seen.add("item_bias")
            if op == "~" and var != "gender":
                load[item].add(var)
        if any(len(g) > 1 for g in load.values()):
            seen.add("multiple_loadings")
    return seen, ("parameter_table" if seen else "")


def timing(events):
    if not events:
        return "unknown", None, None
    first = next((x for x in events if x["extended"]), None)
    basic = next((x for x in events if x["basic"]), None)
    if not first:
        return "basic_only_detected", basic, None
    if basic and basic["batch"] < first["batch"]:
        label = "basic_then_extended"
    elif basic and basic["batch"] == first["batch"]:
        label = "same_batch"
    else:
        label = "extended_first_detected"
    return label, basic, first


def main():
    panel = defaultdict(list)
    with (OUT / "panel.csv").open() as f:
        for x in csv.DictReader(f):
            if x["chi2"]:
                if x["family"] == "factor_split":
                    x["family"] = "basic"
                panel[x["task_id"]].append(x)
    submissions = {r["execution_id"]: r for r in read("runs")}
    hits = defaultdict(list)
    counts = defaultdict(int)
    with gzip.open(CALLS, "rt") as f:
        for line in f:
            r = json.loads(line)
            eid = r["execution_id"]
            counts[eid] += 1
            families, source = detect(r, panel[r["task_id"]])
            if not families:
                continue
            hits[eid].append(
                {
                    "execution_id": eid,
                    "step": r["step"],
                    "original_call": r["original_call"],
                    "batch": r["batch"],
                    "basic": int("basic" in families),
                    "extended": int(bool(families - {"basic"})),
                    "families": "|".join(sorted(families)),
                    "source": source,
                }
            )
    write_csv(OUT / "fit_events.csv", [x for h in hits.values() for x in h])
    rows = []
    for eid, r in submissions.items():
        if r["trace"] == "unpaired":
            continue
        h = hits[eid]
        status, b, first = timing(h)
        final = set().union(*(identify(s) for s in json.loads(r["specs"]).values()))
        subset = [x for x in h if x["source"] != "literal_and_fit"]
        strict, _, sf = timing(subset)
        rows.append(
            {
                "execution_id": eid,
                "task_id": r["task_id"],
                "agent": r["agent"],
                "model": r["model"],
                "submitted": r["submitted"],
                "passed": r["passed"],
                "calls": counts[eid],
                "detected_calls": len(h),
                "status": status,
                "first_basic": b["step"] if b else None,
                "first_extended": first["step"] if first else None,
                "first_extended_family": first["families"] if first else "",
                "first_extended_source": first["source"] if first else "",
                "fit_index": 1 + h.index(first) if first else None,
                "strict_status": strict,
                "strict_first_extended": sf["step"] if sf else None,
                "submitted_families": "|".join(sorted(final)),
                "submitted_extended": int(bool(final - {"basic"})) if final else None,
            }
        )
    write_csv(OUT / "timing.csv", rows)
    d = pd.DataFrame(rows)
    summary = []
    for scope, g in [("all", d), *d.groupby("task_id")]:
        for source, visible in [("ordered", g), ("submitted", g[g.submitted == "1"])]:
            any_ext = visible.first_extended.notna()
            moved = visible[visible.status == "basic_then_extended"]
            summary.append(
                {
                    "scope": scope,
                    "sample": source,
                    "n": len(visible),
                    "recognized": visible.first_basic.notna()
                    .where(~any_ext, True)
                    .sum(),
                    "any_extended": any_ext.sum(),
                    "basic_then_extended": len(moved),
                    "extended_first": (
                        visible.status == "extended_first_detected"
                    ).sum(),
                    "same_batch": (visible.status == "same_batch").sum(),
                    "basic_only": (visible.status == "basic_only_detected").sum(),
                    "unknown": (visible.status == "unknown").sum(),
                    "median_first_extended": visible.first_extended.median(),
                    "median_transition_call": moved.first_extended.median(),
                    "median_transition_fit": moved.fit_index.median(),
                    "median_steps_after_basic": (
                        moved.first_extended - moved.first_basic
                    ).median(),
                    "stricter_extended": visible.strict_first_extended.notna().sum(),
                    "stricter_transitions": (
                        visible.strict_status == "basic_then_extended"
                    ).sum(),
                }
            )
    pd.DataFrame(summary).to_csv(OUT / "timing_summary.csv", index=False)


if __name__ == "__main__":
    main()
