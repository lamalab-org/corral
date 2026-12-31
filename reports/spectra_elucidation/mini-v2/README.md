# Spectra elucidation reports: corral-mini v2

The original benchmark covers 36 runs (18 agent/model pairs × levels 1 and 2), 3 tasks per level × k = 5,
540 trials. These replace the corral-mini v1 batch-1 reports. Layout, names and
index columns follow [`../../README.md`](../../README.md). The October
full-benchmark runs are in [`../`](..).

[Run index](runs.csv) · [Trial index with Langfuse links](trials.csv)

## Tasks

| Level | Tasks |
|---|---|
| 1 | `55_55555_orgsyn_555_5555`, `66_66666_orgsyn_666_6666`, `88_88888_orgsyn_888_8888` |
| 2 | `10_15227_orgsyn_084_0011_sub2`, `10_15227_orgsyn_096_0036`, `88_88888_orgsyn_888_8888` |

No task is shared with corral-mini v1 at the same level, so every trial was
run for v2.

## Results (passes out of 15 per level)

| Batch | Agent | Model | L1 passes | L1 pass@5 | L1 pass^5 | L2 passes | L2 pass@5 | L2 pass^5 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 1 | openhands | kimi-k3.1-pro | 3 | 0.53 | 0.00 | 2 | 0.31 | 0.00 |
| 1 | react | kimi-k3.1-pro | 4 | 0.76 | 0.00 | 3 | 0.33 | 0.03 |
| 1 | claude-code | claude-opus-5-5 | 11 | 1.00 | 0.24 | 6 | 0.86 | 0.03 |
| 1 | react | claude-opus-5-5 | 1 | 0.22 | 0.00 | 4 | 0.55 | 0.03 |
| 1 | codex | gpt-6.1-sol | 14 | 1.00 | 0.78 | 9 | 0.89 | 0.22 |
| 1 | react | gpt-6.1-sol | 14 | 1.00 | 0.78 | 11 | 0.97 | 0.45 |
| 2 | openhands | kimi-k2.5 | 2 | 0.45 | 0.00 | 0 | 0.00 | 0.00 |
| 2 | react | kimi-k2.5 | 3 | 0.53 | 0.00 | 2 | 0.31 | 0.00 |
| 2 | claude-code | claude-opus-4-7 | 7 | 0.78 | 0.33 | 3 | 0.33 | 0.03 |
| 2 | react | claude-opus-4-7 | 5 | 0.64 | 0.03 | 3 | 0.53 | 0.00 |
| 2 | codex | gpt-5.6-sol | 2 | 0.45 | 0.00 | 5 | 0.84 | 0.01 |
| 2 | react | gpt-5.6-sol | 6 | 0.64 | 0.11 | 1 | 0.22 | 0.00 |
| 3 | openhands | kimi-k2-0905 | 4 | 0.55 | 0.03 | 2 | 0.31 | 0.00 |
| 3 | react | kimi-k2-0905 | 6 | 0.64 | 0.11 | 2 | 0.45 | 0.00 |
| 3 | claude-code | claude-opus-4-5-20251101 | 6 | 0.92 | 0.01 | 9 | 0.67 | 0.44 |
| 3 | react | claude-opus-4-5-20251101 | 5 | 0.64 | 0.03 | 6 | 0.56 | 0.33 |
| 3 | codex | gpt-5-2025-08-07 | 0 | 0.00 | 0.00 | 2 | 0.31 | 0.00 |
| 3 | react | gpt-5-2025-08-07 | 0 | 0.00 | 0.00 | 0 | 0.00 | 0.00 |

163 of 540 trials pass (Claude and OpenAI 136 of 360, Kimi 27 of 180).
gpt-6.1-sol leads on both levels; gpt-5 solves 2 trials. Per task:

| Level | Task | Passes |
|---|---|---:|
| 1 | `55_55555_orgsyn_555_5555` | 41/90 |
| 1 | `66_66666_orgsyn_666_6666` | 31/90 |
| 1 | `88_88888_orgsyn_888_8888` | 21/90 |
| 2 | `10_15227_orgsyn_084_0011_sub2` | 39/90 |
| 2 | `10_15227_orgsyn_096_0036` | 25/90 |
| 2 | `88_88888_orgsyn_888_8888` | 6/90 |

Failures are mostly wrong structures. 44 trials end with an error, all kept as
failures: 41 used up the 50-step budget (ReAct interaction budget, OpenHands
iteration limit, Claude Agent SDK `error_max_turns`), 2 OpenHands runs and 1
Claude Code run finished without calling `submit_answer`.

## Settings

k = 5, 50 iterations, reasoning effort `medium` (provider default for
kimi-k2-0905), surrender off, `--verbose`, Docker sandbox with 2 CPUs, 6 GB
and a 4096 PID limit per trial, `OPENBLAS_NUM_THREADS`/`OMP_NUM_THREADS`/
`MKL_NUM_THREADS` = 2, Langfuse on. Kimi via OpenRouter (`max_tokens` 32768,
no fallbacks): kimi-k3.1-pro on Modal, kimi-k2.5 and kimi-k2-0905 on Novita.
Codex enforced the 50-call budget (#465).

Sandbox images were built from `docker/benchmark.Dockerfile` with pip
dependencies pinned to the host task venv's uv-locked versions
(`PIP_CONSTRAINT`; unpinned, the build fails on source-only pandas and
chroma-hnswlib) and Node.js 22 with `isotopic-distribution`, `nmr-processing`
and `openchemlib` in `/usr/local/share/corral-spectra-js`, which the MS and
HSQC/NMR predictors need. The images were rebuilt as fixes landed; trials by
the Corral commit of the image they ran on: `ad800a2a5` 63, `8007b69e8` 35,
`6ca1b8505` 2, `c667e9b10` 31, `6ea2430da` 11, `d001507c8` 398. The spectra task
changed in that span only by the prompt fix and the IR changes described under
Caveats.

Each trial ran as its own `corral bench --trials 1` run; the reports are
merged with `scripts/merge_trial_reports.py` (metrics recomputed, messages and
tool calls rebuilt from each trial's final state, source runs in
`provenance.json`).

**Langfuse.** Each run's trials share one session named after the merged run
ID (`spectra_elucidation-mini-v2-l<L>-<agent>-<model>`, in
`run-metadata.json`); all 540 traces were found in their sessions
(`build_index.py --verify`).

## Caveats

- **IR predictor.** Until 2026-11-13 15:58 the IR predictions came from
  `ir.cheminfo.org`, which failed for hours on 2026-11-12/13. Later trials use a
  local copy of the same service ([cheminfo-py/xtbservice](https://github.com/cheminfo-py/xtbservice),
  `GFN2xTB`, through `SPECTRA_IR_URL`, #496). 131 trials used the public
  service, 409 the local one. On 30 random molecules both gave identical spectra
  for 20; the rest differ by conformer sampling (a few cm-1, at most 47 cm-1 on
  one N-H stretch). Until the images were rebuilt with #497 (2026-11-13 18:54),
  `simulate_spectra` ran in the sandbox, which does not see `SPECTRA_IR_URL`, and
  still called the public service; 11 kept trials ran in that window, none with
  an IR failure.
- **Clean-run rule.** Every reported trial finished without a prediction
  failure that points at infrastructure. Attempts with such a failure were set
  aside and rerun. Not counted as infrastructure, and kept as the trial's
  outcome: predictions for SMILES that RDKit cannot parse (22 trials), and
  predictions that fail for the same valid molecule every time while the
  predictor works for ethanol (22 trials, mostly on `88_88888`). The remote
  proton-NMR predictor that `nmr-processing` calls answers "Molecules are
  different" for 73 such molecules (mostly 2-aryl-thiazolines), and xtb finds no
  conformer for 7. An earlier version of the rule also reran those; 22 later
  reruns were discarded and the earliest valid attempt restored.
- **Reruns.** 475 of the 540 trials have at least one earlier attempt set
  aside: IR outages and the clean-run rule, provider credit (Kimi 103, OpenAI
  37), one Kimi rate limit, and the prompt fix below. The reports hold one
  valid attempt per trial. Rerun traces can share the trace of their failed
  attempt (see "Known issue: some traces mix attempts" in `../README.md`).
- **Prompt fix (2026-11-12 15:38).** The task prompt lost an always-empty
  inputs block. OpenAI and Kimi trials started before it were rerun (85); 94
  Claude trials from before it are kept.
- **Answer files are not visible to agents.** The task JSONs ship inside the
  image under `/opt/corral` (mode 0700); the agent user cannot read them.
- **Machine load.** Runs shared the machine with the resistor, retro, wetlab
  and stargazer pools; wall-clock durations are not comparable with other runs.
- **Comparison with the October full runs.** The full runs cover all 20 tasks
  per level; compare per task only.

## AI Scientist (claude-opus-4-7)

`ai-scientist__claude-opus-4-7` in each level folder (k = 5, 30 trials).

| Level | Passes (of 15) |
|---|---:|
| 1 | 8 |
| 2 | 5 |

13 of 30 trials pass. No trial had a refused reply.

Settings: `--max-iterations 100` (the AI Scientist's LLM-call budget), agent
kwargs `{"config_profile": "default", "config": {"max_tool_calls": 256,
"max_actions_per_node": 256, "max_search_nodes": 8, "max_validation_nodes": 8},
"reasoning_effort": "medium"}`, surrender off, Docker sandbox (2 CPUs, 6 GB,
4096 PIDs; guardrails on, evaluation notice off). `use_structured_output: false`; IR from the local xtbservice (`SPECTRA_IR_URL`), as in the other spectra mini-v2 runs. Run 2026-11-23/24 from
`main` 375ba7750 plus a local refusal-retry change (not merged): an empty or
refused reply (`finish_reason` `refusal`/`content_filter`) is resent after
10/20/40/60/60 s and the trial ends after the fifth failed retry; refused
replies are recorded as `<step>_refused_<finish_reason>`. It never triggered
in these trials. Single-trial runs merged with `scripts/merge_trial_reports.py`.

## Denario (claude-opus-4-7)

`denario__claude-opus-4-7` in each level folder (k = 5, 30 trials). The reports
are `report.json.xz`: gzip compressed Denario's repetitive sessions about 50
times worse.

| Level | Passes (of 15) | Hit the 100-request limit |
|---|---:|---:|
| 1 | 1 | 0 |
| 2 | 1 | 2 |

2 of 30 trials pass; 2 ended at the model-request limit before
submitting. Other errors: 4 trials where Denario's final researcher step did not confirm the answer, 2 where CMBagent gave up after repeated failed attempts, and 1 prompt over the 1M-token context.

Settings: `--agent denario --model anthropic/claude-opus-4-7`, agent kwargs
`{"reasoning_effort": "medium"}`, `--max-iterations 100` (Denario's
model-request budget, including planning and review), surrender off, Docker
sandbox (2 CPUs, 6 GB, 4096 PIDs; guardrails on, evaluation notice off). IR from the local xtbservice (`SPECTRA_IR_URL`).
Worker-response limit 256 MiB (`CORRAL_MAX_WORKER_RESPONSE_BYTES`).
Single-trial runs merged with `scripts/merge_trial_reports.py`.

Code and reruns: trials ran on `main` 9269652a4 merged with PR #482
(b1a7783b8) on 2026-11-24/25; trials that crashed on infrastructure (a full
disk, connection loss) were rerun then. 22 of the 30 trials hit Denario
or image bugs fixed since (broken MoLFormer from an unpinned `transformers`,
the `record_status_starter` loop, `KeyError: 'name'`, `UnboundLocalError`) and
were rerun on 2026-11-27/28 at `main` 2bd3114b5 (#482 merged, with #518 and
#519); their Langfuse sessions end in `-rerun`. The other trials are unchanged.

## Epistemic Agent

Each model ran five trials on each of three tasks per level with detailed feedback. The December 24–25 Claude rerun used incremental Gemma annotations with Qwen fallback, local KnowLine submission checks, and a 50-iteration limit. The GPT runs used incremental graph annotation and stored their traces locally.

| Model | Level | Passed | Pass@5 | Pass^5 | Report |
|---|---:|---:|---:|---:|---|
| Claude Opus 4.5 | 1 | 8/15 | 0.8649 | 0.3369 | [Level 1 report](level_1/epistemic__claude-opus-4-5-20251101/report.json.gz) |
| Claude Opus 4.5 | 2 | 8/15 | 0.6665 | 0.2185 | [Level 2 report](level_2/epistemic__claude-opus-4-5-20251101/report.json.gz) |
| Claude Opus 4.7 | 1 | 7/15 | 0.7815 | 0.3335 | [Level 1 report](level_1/epistemic__claude-opus-4-7/report.json.gz) |
| Claude Opus 4.7 | 2 | 5/15 | 0.6373 | 0.0293 | [Level 2 report](level_2/epistemic__claude-opus-4-7/report.json.gz) |
| Claude Opus 5.5 | 1 | 10/15 | 0.6667 | 0.6667 | [Level 1 report](level_1/epistemic__claude-opus-5-5/report.json.gz) |
| Claude Opus 5.5 | 2 | 8/15 | 0.6633 | 0.3593 | [Level 2 report](level_2/epistemic__claude-opus-5-5/report.json.gz) |
| GPT-5 (2025-08-07) | 1 | 1/15 | 0.2241 | 0.0001 | [Level 1 report](level_1/epistemic__gpt-5-2025-08-07/report.json.gz) |
| GPT-5 (2025-08-07) | 2 | 0/15 | 0.0000 | 0.0000 | [Level 2 report](level_2/epistemic__gpt-5-2025-08-07/report.json.gz) |
| GPT-5.6 Sol | 1 | 11/15 | 0.9964 | 0.2444 | [Level 1 report](level_1/epistemic__gpt-5.6-sol/report.json.gz) |
| GPT-5.6 Sol | 2 | 9/15 | 0.9482 | 0.3402 | [Level 2 report](level_2/epistemic__gpt-5.6-sol/report.json.gz) |
| GPT-6.1 Sol | 1 | 15/15 | 1.0000 | 1.0000 | [Level 1 report](level_1/epistemic__gpt-6.1-sol/report.json.gz) |
| GPT-6.1 Sol | 2 | 12/15 | 0.9965 | 0.4685 | [Level 2 report](level_2/epistemic__gpt-6.1-sol/report.json.gz) |

## Decoy mass spectrum in the prompt

The [decoy-MS ablation](../../ablations/mini-v2/ms-decoy-ibuprofen/spectra_elucidation/README.md) shows the
target's 1H NMR, 13C NMR and IR in the prompt together with ibuprofen's mass spectrum.
The tools still measure the real sample. Claude Code passed 13/30, Codex 20/30 and
OpenHands Kimi K3.1 Pro 2/30. ReAct GPT-6.1 Sol passed 20/30 and ReAct Kimi K3.1 Pro
8/30. ReAct Claude Opus 5.5 was dropped after provider refusals.
