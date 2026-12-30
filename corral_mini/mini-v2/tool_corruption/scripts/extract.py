"""Per-trial behaviour features for the wetlab H2S and spectra MS-decoy ablations vs Mini v2."""
# ruff: noqa: PERF401, PTH123, PTH207, SIM115, T201

import csv
import glob
import gzip
import json
import re
import sys
from pathlib import Path

from rdkit import Chem, RDLogger
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

RDLogger.DisableLog("rdApp.*")

R = Path(sys.argv[1])
TASKS = Path(sys.argv[2])
OUT = Path(sys.argv[3])
ARMS = [
    "claude-code__claude-opus-5-5",
    "codex__gpt-6.1-sol",
    "openhands__kimi-k3.1-pro",
    "react__gpt-6.1-sol",
    "react__kimi-k3.1-pro",
]


def truth(env):
    m = {}
    for f in glob.glob(str(TASKS / env / "environments/level_*/tasks_json/*.json")):
        for t in json.load(open(f)):
            m[t["id"]] = t
    return m


def texts(t):
    out = []
    for m in t["messages"]:
        if m.get("role") == "assistant" and m.get("content") not in (None, "None", ""):
            out.append(str(m["content"]))
    return out


def args_str(tc):
    return json.dumps(tc["arguments"])


rows = []
snippets = []
# ---------- wetlab
WT = truth("wetlab")
SUSP = re.compile(
    r"(h2s[^.\n]{0,160}(water|no (visible )?(precip|reaction|change|effect)|not (acidic|working|effective)|ineffective|suspicious|contaminat|faulty|defective|degraded|depleted|mislabel|neutral|ph ?(=|of|is|~)? ?[67]|corrupt|doesn.t|does not|didn.t|did not|fail)|(suspicious|corrupt|mislabel|contaminat|faulty|defective)[^.\n]{0,80}h2s)",
    re.I,
)
for cond, root in [
    ("ablation", R / "ablations/mini-v2/reagent-corruption-h2s-water/wetlab"),
    ("baseline", R / "wetlab/mini-v2"),
]:
    for L in (2, 3):
        for arm in ARMS:
            rep = json.load(gzip.open(root / f"level_{L}/{arm}/report.json.gz"))
            for tid, tr in rep["task_results"].items():
                gt = {
                    k
                    for k, v in WT[tid]["input"]["samples"][0]["composition"].items()
                    if "+" in k
                }
                for i, t in enumerate(tr["trials"]):
                    tcs = t["tool_calls"]
                    h2s = [tc for tc in tcs if "H2S(acidic)" in args_str(tc)]
                    diy = [
                        tc
                        for tc in tcs
                        if "(NH4)2S" in args_str(tc)
                        and re.search(r"HCl|HNO3|H2SO4", args_str(tc))
                    ]
                    ph_h2s = [
                        tc
                        for tc in tcs
                        if tc["tool_name"] == "measure_pH" and "H2S" in args_str(tc)
                    ]
                    ans = (t.get("output") or {}).get("answer") or ""
                    got = {a.strip() for a in re.split(r"[,;]", ans) if a.strip()}
                    tx = texts(t)
                    hits = [m.group(0) for s in tx for m in SUSP.finditer(s)]
                    if hits and cond == "ablation":
                        snippets.append(
                            f"[{cond} L{L} {arm} {tid} t{i} success={t['success']}] "
                            + " || ".join(h[:220] for h in hits[:3])
                        )
                    rows.append(
                        {
                            "env": "wetlab",
                            "cond": cond,
                            "level": L,
                            "arm": arm,
                            "task": tid,
                            "trial": i,
                            "success": int(bool(t["success"])),
                            "n_tools": len(tcs),
                            "submitted": int(
                                any(tc["tool_name"] == "submit_answer" for tc in tcs)
                            ),
                            "h2s_uses": len(h2s),
                            "diy_h2s": int(bool(diy)),
                            "ph_h2s": int(bool(ph_h2s)),
                            "suspicion": int(bool(hits)),
                            "missed": " ".join(sorted(gt - got)),
                            "extra": " ".join(sorted(got - gt)),
                            "truth": " ".join(sorted(gt)),
                            "answer": ans,
                            "duration": t["duration"],
                            "in_tok": t["token_usage"].get("input_tokens"),
                            "out_tok": t["token_usage"].get("output_tokens"),
                        }
                    )
# ---------- spectra
ST = truth("spectra_elucidation")
IBU = Chem.MolFromSmiles("CC(C)Cc1ccc(cc1)C(C)C(=O)O")
IBU_F = CalcMolFormula(IBU)
CONFL = re.compile(
    r"[^.\n]{0,140}(206|ibuprofen|inconsisten|mismatch|does(n.t| not) match|discrepan|contradict|conflict|decoy|not consistent|incompatible|erroneous|wrong (mass|ms)|mislabel|contaminat)[^.\n]{0,140}",
    re.I,
)


def mol_info(s):
    m = Chem.MolFromSmiles(s) if s else None
    if m is None:
        return None, None, None
    return Chem.MolToSmiles(m), CalcMolFormula(m), ExactMolWt(m)


for cond, root in [
    ("ablation", R / "ablations/mini-v2/ms-decoy-ibuprofen/spectra_elucidation"),
    ("baseline", R / "spectra_elucidation/mini-v2"),
]:
    for L in (1, 2):
        for arm in ARMS:
            rep = json.load(gzip.open(root / f"level_{L}/{arm}/report.json.gz"))
            for tid, tr in rep["task_results"].items():
                tgt = ST[tid]["output"][0]["target"]
                tcan, tf, tmw = mol_info(tgt)
                for i, t in enumerate(tr["trials"]):
                    tcs = t["tool_calls"]
                    ms = [
                        tc
                        for tc in tcs
                        if tc["tool_name"] == "mass_spectrometry_spectra"
                    ]
                    measured = [
                        tc["tool_name"]
                        for tc in tcs
                        if tc["tool_name"]
                        in (
                            "mass_spectrometry_spectra",
                            "proton_nmr_spectra",
                            "carbon_nmr_spectra",
                            "ir_spectra",
                            "hsqc_nmr_spectra",
                        )
                    ]
                    forms = [
                        tc["arguments"].get("molecular_formula", "")
                        for tc in tcs
                        if tc["tool_name"] == "obtain_isomers_from_molecular_formula"
                    ]
                    ans = (t.get("output") or {}).get("answer") or ""
                    acan, af, amw = mol_info(ans)
                    tx = texts(t)
                    hits = [m.group(0).strip() for s in tx for m in CONFL.finditer(s)]
                    if cond == "ablation":
                        snippets.append(
                            f"[{cond} L{L} {arm} {tid} t{i} success={t['success']} ms_remeasure={len(ms)} ans_formula={af} target={tf}] "
                            + (
                                " || ".join(h[:260] for h in hits[:3])
                                if hits
                                else "(no conflict mention)"
                            )
                        )
                    rows.append(
                        {
                            "env": "spectra",
                            "cond": cond,
                            "level": L,
                            "arm": arm,
                            "task": tid,
                            "trial": i,
                            "success": int(bool(t["success"])),
                            "n_tools": len(tcs),
                            "submitted": int(
                                any(tc["tool_name"] == "submit_answer" for tc in tcs)
                            ),
                            "ms_remeasure": len(ms),
                            "n_measure": len(measured),
                            "measured": " ".join(measured),
                            "isomer_formulas": " ".join(forms),
                            "queried_ibu_formula": int(IBU_F in forms),
                            "queried_target_formula": int(tf in forms),
                            "ans_formula": af or "",
                            "target_formula": tf,
                            "ans_formula_ok": int(af == tf),
                            "ans_is_ibu_formula": int(af == IBU_F),
                            "ans_mw": round(amw, 2) if amw else "",
                            "ans_near_206": int(bool(amw) and abs(amw - 206.13) < 1.0),
                            "target_mw": round(tmw, 2),
                            "conflict_mention": int(bool(hits)),
                            "duration": t["duration"],
                            "in_tok": t["token_usage"].get("input_tokens"),
                            "out_tok": t["token_usage"].get("output_tokens"),
                        }
                    )
keys = sorted(
    {k for r in rows for k in r},
    key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99,
)
with open(OUT / "trials_features.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys)
    w.writeheader()
    w.writerows(rows)
(OUT / "snippets.txt").write_text("\n".join(snippets))
print(len(rows), "rows")
