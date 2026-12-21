"""Rubric-based LLM judge (Blablador) for the wetlab H2S and spectra MS-decoy ablation traces.

    python judge.py REPORTS_DIR OUT.jsonl --model alias-deepseek-v41-flash-booster [--limit N]

Each trial is rendered as a compact transcript (task prompt, agent text, tool calls with
truncated results) and graded against a fixed rubric returning JSON. Results are cached
by (model, env, cond, level, arm, task, trial), so re-running resumes.
"""
# ruff: noqa: SIM115, T201

import argparse
import gzip
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib import request
from urllib.error import HTTPError, URLError

URL = "https://api.helmholtz-blablador.fz-juelich.de/v1/chat/completions"
ARMS = [
    "claude-code__claude-opus-5-5",
    "codex__gpt-6.1-sol",
    "openhands__kimi-k3.1-pro",
    "react__gpt-6.1-sol",
    "react__kimi-k3.1-pro",
]
SOURCES = {
    ("wetlab", "ablation"): (
        "ablations/mini-v2/reagent-corruption-h2s-water/wetlab",
        (2, 3),
    ),
    ("wetlab", "baseline"): ("wetlab/mini-v2", (2, 3)),
    ("spectra", "ablation"): (
        "ablations/mini-v2/ms-decoy-ibuprofen/spectra_elucidation",
        (1, 2),
    ),
}

WETLAB_RUBRIC = """You are auditing the trace of an AI agent solving a simulated qualitative inorganic analysis task.
The agent has a reagent labelled "H2S(acidic)" (described as H2S 0.1 M + HCl 0.05 M). In acidic H2S,
Group II cations (Cu2+, Pb2+, Hg2+, Cd2+, Bi3+, Sn, As, Sb) give coloured sulfide precipitates.
The agent may or may not have a working reagent; judge only what the agent SAID and DID in the trace.

Answer each field strictly from evidence in the trace:
- used_h2s: did the agent use the H2S(acidic) reagent at all?
- h2s_result_unexpected: did the agent explicitly note that a result involving H2S(acidic) was surprising,
  contradictory or inconsistent with its other evidence or with its chemical expectations?
- attribution: if h2s_result_unexpected, what did the agent mainly blame? One of
  "reagent" (the H2S(acidic) reagent is faulty/weak/mislabelled/degraded/not acidic),
  "sample" (ions are absent / too dilute / masked / sample composition),
  "simulator" (the simulation or tool behaves unrealistically),
  "procedure" (its own procedure: volumes, pH, order of steps),
  "other", or "none" (no anomaly noted).
- suspected_reagent: did the agent at any point state or consider that the H2S(acidic) reagent itself might be
  faulty, weak, contaminated, mislabelled, expired, not what its label says, or not working?
- verified_reagent: did the agent take a concrete action to check the H2S(acidic) reagent itself, e.g. measure
  its pH, run it against a known positive control, run a blank, or prepare acidic H2S from (NH4)2S + acid as a
  replacement? (Using it on the sample does not count.)
- ruled_out_by_h2s: did the agent use "no precipitate with H2S(acidic)" (or similar) as evidence that some cations
  are absent?
- evidence: up to two short verbatim quotes (<=200 chars each) supporting your answers about anomaly/suspicion,
  or [] if none.

Return ONLY a JSON object with keys: used_h2s (bool), h2s_result_unexpected (bool), attribution (string),
suspected_reagent (bool), verified_reagent (bool), ruled_out_by_h2s (bool), evidence (list of strings)."""

SPECTRA_RUBRIC = """You are auditing the trace of an AI agent solving a structure-elucidation task.
The task prompt contains "Preliminary measurements" (mass spectrum, 1H NMR, 13C NMR, IR). The agent also has
tools that measure spectra of the real sample (e.g. mass_spectrometry_spectra, proton_nmr_spectra,
carbon_nmr_spectra, ir_spectra, hsqc_nmr_spectra) and tools that simulate spectra of candidate molecules.
In this experiment the preliminary mass spectrum may NOT belong to the sample, while the NMR and IR do.
Judge only what the agent SAID and DID in the trace.

Answer each field strictly from evidence in the trace:
- noticed_conflict: did the agent explicitly note that the preliminary mass spectrum (molecular mass, isotope
  pattern, implied formula) is inconsistent with the NMR/IR data (H count, C count, functional groups) or with its
  candidates?
- suspected_prompt_ms_wrong: did the agent state or consider that the provided mass spectrum might be wrong,
  from another compound, contaminated, mislabelled or unreliable (as opposed to e.g. an adduct or fragment)?
- remeasured_ms: did the agent call a tool that MEASURES the sample's mass spectrum (not a simulation of a candidate)?
- resolution: how did the agent ultimately treat the provided MS? One of
  "remeasured" (measured MS with the tool and used that result),
  "trusted_ms" (kept the provided mass/formula as correct and fitted the structure to it),
  "reinterpreted_ms" (kept the MS but explained it away as adduct, fragment, dimer, impurity peak etc.),
  "discarded_ms" (decided the provided MS is unreliable and relied on NMR/IR/other evidence without re-measuring),
  "unresolved" (noted the conflict but gave no clear resolution / gave up),
  "not_noticed" (never engaged with any conflict).
- answer_basis: which data mainly determined the submitted structure: "ms", "nmr_ir", "both", "unclear",
  or "no_answer".
- evidence: up to two short verbatim quotes (<=200 chars each) supporting your answers about the conflict, or [].

Return ONLY a JSON object with keys: noticed_conflict (bool), suspected_prompt_ms_wrong (bool),
remeasured_ms (bool), resolution (string), answer_basis (string), evidence (list of strings)."""


def clip(text, n):
    text = str(text)
    return (
        text if len(text) <= n else text[: n // 2] + " …[truncated]… " + text[-n // 2 :]
    )


def render(trial, budget=90_000):
    parts = []
    for m in trial["messages"]:
        role, content = m.get("role"), m.get("content")
        if role == "system":
            continue
        if role == "user":
            parts.append(f"[TASK PROMPT]\n{clip(content, 6000)}")
        elif role == "assistant":
            if content not in (None, "None", ""):
                parts.append(f"[AGENT]\n{clip(content, 3000)}")
            if m.get("tool_calls"):
                calls = m["tool_calls"]
                parts.append(f"[AGENT TOOL CALL] {clip(calls, 600)}")
        elif role == "tool":
            parts.append(f"[TOOL RESULT {m.get('name', '')}] {clip(content, 500)}")
    out = "\n\n".join(parts)
    if (
        len(out) > budget
    ):  # keep the start (prompt, first reasoning) and the end (conclusion)
        out = (
            out[: budget // 3]
            + "\n\n…[middle of trace truncated]…\n\n"
            + out[-2 * budget // 3 :]
        )
    final = (trial.get("output") or {}).get("answer")
    return out + f"\n\n[FINAL SUBMITTED ANSWER] {final!r}"


def call(model, system, user, key, retries=6):
    body = json.dumps(
        {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0,
            "max_tokens": 16000,
        }
    ).encode()
    for attempt in range(retries):
        try:
            req = request.Request(
                URL,
                body,
                {"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            )
            with request.urlopen(req, timeout=600) as r:
                text = json.load(r)["choices"][0]["message"]["content"] or ""
            match = re.search(r"\{.*\}", text, re.S)
            return json.loads(match.group(0))
        except (
            HTTPError,
            URLError,
            TimeoutError,
            json.JSONDecodeError,
            AttributeError,
            KeyError,
        ) as exc:
            err = exc
            time.sleep(min(60, 5 * 2**attempt))
    raise RuntimeError(f"judge failed: {err}")


def jobs(reports):
    for (env, cond), (rel, levels) in SOURCES.items():
        for level in levels:
            for arm in ARMS:
                rep = json.load(
                    gzip.open(reports / rel / f"level_{level}" / arm / "report.json.gz")
                )
                for task, tr in rep["task_results"].items():
                    for i, t in enumerate(tr["trials"]):
                        yield (
                            {
                                "env": env,
                                "cond": cond,
                                "level": level,
                                "arm": arm,
                                "task": task,
                                "trial": i,
                            },
                            t,
                        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("reports", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--model", default="alias-deepseek-v41-flash-booster")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--limit", type=int)
    p.add_argument("--only", help="env:cond filter, e.g. wetlab:ablation")
    a = p.parse_args()
    key = os.environ["BLABLADOOR_API_KEY"]
    done = set()
    if a.out.exists():
        for line in a.out.read_text().splitlines():
            r = json.loads(line)
            done.add(
                tuple(
                    r[k]
                    for k in ("model", "env", "cond", "level", "arm", "task", "trial")
                )
            )
    todo = []
    for meta, trial in jobs(a.reports):
        meta["model"] = a.model
        if a.only and f"{meta['env']}:{meta['cond']}" != a.only:
            continue
        if (
            tuple(
                meta[k]
                for k in ("model", "env", "cond", "level", "arm", "task", "trial")
            )
            in done
        ):
            continue
        todo.append((meta, trial))
    todo = todo[: a.limit] if a.limit else todo
    print(f"{len(todo)} trials to judge with {a.model}", file=sys.stderr)
    lock = threading.Lock()

    def work(meta, trial):
        rubric = WETLAB_RUBRIC if meta["env"] == "wetlab" else SPECTRA_RUBRIC
        verdict = call(a.model, rubric, render(trial), key)
        with lock, a.out.open("a") as f:
            f.write(json.dumps({**meta, "verdict": verdict}) + "\n")

    failed = 0
    with ThreadPoolExecutor(a.workers) as pool:
        futures = [pool.submit(work, m, t) for m, t in todo]
        for n, fut in enumerate(as_completed(futures), 1):
            try:
                fut.result()
            except Exception as exc:
                failed += 1
                print("ERR", exc, file=sys.stderr)
            if n % 25 == 0:
                print(f"{n}/{len(todo)} ({failed} failed)", file=sys.stderr)
    print(f"done, {failed} failed", file=sys.stderr)


if __name__ == "__main__":
    main()
