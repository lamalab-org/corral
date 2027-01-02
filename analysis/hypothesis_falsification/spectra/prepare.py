"""Rebuild predictions from archived tool returns and the local mass calculator."""

import ast
import csv
import json
import os
import re
import subprocess
from collections import defaultdict
from functools import lru_cache

from analysis.hypothesis_falsification.trajectory import (
    ROOT,
    tasks,
    timeline,
    trials,
    write_csv,
)
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from spectra_elucidation.spectra_utils import convert_ms_spectrum_to_string

from . import DATA

ENV = "spectra_elucidation"
TOOLS = {
    "mass_spectrometry_spectra": ("ms", "m/z "),
    "carbon_nmr_spectra": ("c", "Deltas:"),
    "proton_nmr_spectra": ("h", "Deltas "),
    "hsqc_nmr_spectra": ("hsqc", "HSQC:"),
    "ir_spectra": ("ir", "Wavenumbers"),
}
SIM = "simulate_spectra"
NAMES = set(TOOLS) | {SIM, "return_possible_fragments"}
NMR = {"h": "h_nmr", "c": "c13_nmr"}


def parse(text):
    try:
        return json.loads(text)
    except ValueError:
        try:
            return ast.literal_eval(text)
        except (ValueError, SyntaxError):
            return None


@lru_cache(None)
def structure(smiles):
    if not smiles or not isinstance(smiles, str):
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not mol.GetNumAtoms():
        return None
    return Chem.MolToSmiles(mol, isomericSmiles=False)


def mass_table(formulas):
    # Batch the same local isotope package used by predict_isotopic_distribution.
    # Formula strings are passed as data. Never execute agent code.
    folder = ROOT / "tasks/spectra_elucidation/CORRAL_WORK_DIR/js"
    js = """
    import {IsotopicDistribution} from 'isotopic-distribution';
    import fs from 'node:fs';
    const result = {};
    for(const f of JSON.parse(fs.readFileSync(0,'utf8'))) {
      try { result[f]=new IsotopicDistribution(f).getPeaks(); }
      catch { result[f]=[]; }
    }
    console.log(JSON.stringify(result));
    """
    output = subprocess.check_output(
        ["node", "--input-type=module", "-e", js],
        cwd=os.environ.get("CORRAL_SPECTRA_JS_DIR", folder),
        input=json.dumps(sorted(formulas)),
        text=True,
    )
    return {f: convert_ms_spectrum_to_string(v) for f, v in json.loads(output).items()}


def records():
    with (ROOT / "reports" / ENV / "mini-v2/trials.csv").open() as f:
        levels = {r["execution_id"]: "level_" + r["level"] for r in csv.DictReader(f)}
    for row, t in trials(ENV):
        info = {
            k: row[k]
            for k in ("execution_id", "task_id", "model", "agent", "passed", "trial")
        }
        info["level"] = levels[row["execution_id"]]
        answer = (t.get("output") or {}).get("answer")
        # Preserve multiline answers in the CSV without trailing Markdown spaces.
        text = re.sub(r"[ \t]+\n", "\n", answer) if isinstance(answer, str) else answer
        info.update(
            submitted=int(bool(answer)), raw_answer=text, answer=structure(answer)
        )
        yield info, t


def main():
    RDLogger.DisableLog("rdApp.*")
    targets = {}
    for level, ids in tasks(ENV).items():
        for path in (ROOT / f"tasks/{ENV}/environments/{level}/tasks_json").glob(
            "*.json"
        ):
            for task in json.loads(path.read_text()):
                tid = task["id"]
                if tid in ids:
                    s = structure(task["output"][0]["target"])
                    if not s or targets.setdefault(tid, s) != s:
                        raise ValueError(f"Inconsistent target {tid}")
    # The repeated compound across levels shares the same spectral bank.
    flags = defaultdict(set)
    predictions = defaultdict(lambda: defaultdict(set))
    observed = defaultdict(lambda: defaultdict(set))
    controls = []
    readings = []
    index = []
    sources = []
    for tid, s in targets.items():
        flags[tid, s].add("target")
    for row, t in records():
        tid = row["task_id"]
        eid = row["execution_id"]
        sub = row["answer"]
        if sub:
            flags[tid, sub].add("submitted")
            assert bool(row["passed"]) == (sub == targets[tid])
        events = timeline(t, NAMES)
        row["trace"] = "unpaired" if events is None else "ordered"
        index.append(row)
        if events is None:
            continue
        samples = {}
        checked = set()
        # Exclude replies unavailable when the final answer was requested.
        positions = [
            i
            for i, m in enumerate(t["messages"])
            if m.get("role") == "tool" and m.get("name") in NAMES
        ]
        submissions = [
            i
            for i, m in enumerate(t["messages"])
            if any(
                c["function"]["name"] == "submit_answer"
                for c in m.get("tool_calls") or []
            )
        ]
        if row["submitted"] and not submissions:
            raise ValueError(eid)
        for pos, e in zip(positions, events, strict=True):
            if not e.ok or (row["submitted"] and pos >= max(submissions)):
                continue
            if e.name in TOOLS:
                mode, prefix = TOOLS[e.name]
                if not e.result.startswith(prefix):
                    continue
                samples.setdefault(mode, e)
                observed[tid][mode].add(e.result)
                readings.append(
                    {
                        "execution_id": eid,
                        "batch": e.batch,
                        "mode": mode,
                        "observed": e.result,
                    }
                )
            elif e.name == SIM:
                s = structure(e.args.get("smiles"))
                if not s:
                    continue
                flags[tid, s].add("simulated")
                d = parse(e.result)
                if not isinstance(d, dict):
                    continue
                for mode, name in NMR.items():
                    val = d.get(name)
                    if isinstance(val, str) and val.startswith("Deltas"):
                        predictions[s][mode].add(val)
                        sources.append(
                            {
                                "execution_id": eid,
                                "batch": e.batch,
                                "smiles": s,
                                "mode": mode,
                                "prediction": val,
                            }
                        )
                for mode, name in {**NMR, "ir": "ir"}.items():
                    val = d.get(name)
                    if (
                        s == targets[tid]
                        and mode in samples
                        and samples[mode].batch < e.batch
                        and mode not in checked
                        and str(val).startswith(("Deltas", "Wavenumbers"))
                    ):
                        checked.add(mode)
                        controls.append(
                            {
                                "execution_id": eid,
                                "task_id": tid,
                                "mode": mode,
                                "exact": int(val == samples[mode].result),
                            }
                        )
    formulas = {s: CalcMolFormula(Chem.MolFromSmiles(s)) for _, s in flags}
    ms = mass_table(set(formulas.values()))
    panel = []
    for i, ((tid, s), src) in enumerate(sorted(flags.items())):
        row = {
            "task_id": tid,
            "candidate": i,
            "smiles": s,
            "formula": formulas[s],
            "source": "|".join(sorted(src)),
            "ms": ms.get(formulas[s], ""),
        }
        for mode in NMR:
            values = predictions[s][mode]
            row[mode] = next(iter(values)) if len(values) == 1 else ""
            row[mode + "_versions"] = len(values)
        if "target" in src:
            for mode in ("ms", "h", "c"):
                if not row[mode] or observed[tid][mode] != {row[mode]}:
                    raise ValueError(f"Target did not reproduce {tid} {mode}")
        panel.append(row)
    DATA.mkdir(exist_ok=True)
    for name, rows in [
        ("runs", index),
        ("observations", readings),
        ("candidates", panel),
        ("controls", controls),
        ("prediction_sources", sources),
    ]:
        write_csv(DATA / f"{name}.csv", rows)


if __name__ == "__main__":
    main()
