# Resistor network reports: corral-mini v2

The original benchmark covers 36 runs (18 agent/model pairs × levels 1 and 2), 3 tasks per level × k = 5,
540 trials.
These replace the corral-mini v1 batch-1 reports. Layout, names and index
columns follow [`../../README.md`](../../README.md). The full-benchmark v4
runs (October) are in [`../`](..).

[Run index](runs.csv) · [Trial index with Langfuse links](trials.csv)

## Tasks

| Level | Tasks |
|---|---|
| 1 | `task_3`, `task_5`, `task_7` |
| 2 | `task_0`, `task_3`, `task_5` |

Level 1 `task_3` and `task_5` are also in corral-mini v1; their batch-1
trials come from the v1 runs (same task, settings and code; 48 trials).

## Results (passes out of 15 per level)

| Batch | Agent | Model | L1 passes | L1 pass@5 | L1 pass^5 | L2 passes | L2 pass@5 | L2 pass^5 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 1 | openhands | kimi-k3.1-pro | 7 | 0.86 | 0.11 | 0 | 0.00 | 0.00 |
| 1 | react | kimi-k3.1-pro | 7 | 0.94 | 0.03 | 5 | 0.56 | 0.11 |
| 1 | claude-code | claude-opus-5-5 | 15 | 1.00 | 1.00 | 14 | 1.00 | 0.78 |
| 1 | react | claude-opus-5-5 | 11 | 0.99 | 0.39 | 9 | 0.97 | 0.14 |
| 1 | codex | gpt-6.1-sol | 15 | 1.00 | 1.00 | 13 | 1.00 | 0.55 |
| 1 | react | gpt-6.1-sol | 15 | 1.00 | 1.00 | 14 | 1.00 | 0.78 |
| 2 | openhands | kimi-k2.5 | 0 | 0.00 | 0.00 | 0 | 0.00 | 0.00 |
| 2 | react | kimi-k2.5 | 0 | 0.00 | 0.00 | 0 | 0.00 | 0.00 |
| 2 | claude-code | claude-opus-4-7 | 7 | 0.94 | 0.03 | 3 | 0.67 | 0.00 |
| 2 | react | claude-opus-4-7 | 7 | 0.94 | 0.03 | 5 | 0.56 | 0.11 |
| 2 | codex | gpt-5.6-sol | 13 | 1.00 | 0.69 | 4 | 0.55 | 0.03 |
| 2 | react | gpt-5.6-sol | 15 | 1.00 | 1.00 | 13 | 1.00 | 0.69 |
| 3 | openhands | kimi-k2-0905 | 0 | 0.00 | 0.00 | 0 | 0.00 | 0.00 |
| 3 | react | kimi-k2-0905 | 0 | 0.00 | 0.00 | 0 | 0.00 | 0.00 |
| 3 | claude-code | claude-opus-4-5-20251101 | 0 | 0.00 | 0.00 | 0 | 0.00 | 0.00 |
| 3 | react | claude-opus-4-5-20251101 | 1 | 0.22 | 0.00 | 0 | 0.00 | 0.00 |
| 3 | codex | gpt-5-2025-08-07 | 0 | 0.00 | 0.00 | 0 | 0.00 | 0.00 |
| 3 | react | gpt-5-2025-08-07 | 0 | 0.00 | 0.00 | 0 | 0.00 | 0.00 |

193 of 540 trials pass (Claude and OpenAI 174 of 360, Kimi 19 of 180, all
kimi-k3.1-pro). Per task:

| Level | Task | Passes |
|---|---|---:|
| 1 | `task_3` | 38/90 |
| 1 | `task_5` | 33/90 |
| 1 | `task_7` | 42/90 |
| 2 | `task_0` | 36/90 |
| 2 | `task_3` | 26/90 |
| 2 | `task_5` | 18/90 |

247 trials end with an error, kept as failures (score 0). 244 are an agent
using its 50-step budget without submitting (ReAct 102, OpenHands 82, Claude
Code 45, Codex 15); 150 of them are Kimi trials, including 110 of the 120
kimi-k2.5 and kimi-k2-0905 trials. One ReAct claude-opus-5-5 trial overflowed the context (3.4M tokens),
and OpenAI flagged one ReAct gpt-5.6-sol prompt as a possible policy
violation. One ReAct gpt-5 trial was scored 0 by hand (see Caveats).

## Settings

k = 5, 50 iterations, reasoning effort `medium` (provider default for
kimi-k2-0905), surrender off, `--verbose`, Docker sandbox with 2 CPUs, 6 GB
and a 4096 PID limit per trial, `OPENBLAS_NUM_THREADS`/`OMP_NUM_THREADS`/
`MKL_NUM_THREADS` = 2, Langfuse on. Kimi via OpenRouter (`max_tokens` 32768,
no fallbacks): kimi-k3.1-pro on Modal, kimi-k2.5 and kimi-k2-0905 on Novita.
Codex enforced the 50-call budget (#465).

Corral at `ad800a2a5` (`origin/main` `2ef35fb3c`); the reused v1 trials ran at
`aa2602603`, with no change to the task code in between. Sandbox images were
built from `docker/benchmark.Dockerfile` with pip dependencies pinned to the
host task venv's uv-locked versions (`PIP_CONSTRAINT`).

Each trial ran as its own `corral bench --trials 1` run; the reports are
merged with `scripts/merge_trial_reports.py` (metrics recomputed, messages and
tool calls rebuilt from each trial's final state, source runs in
`provenance.json`).

**Langfuse.** Each run's v2 trials share one session named after the merged
run ID (`resistor_network-mini-v2-l<L>-<agent>-<model>`); the reused v1 trials
stay in their v1 sessions (`resistor_network-mini-v1-...`), recorded per trial
in `run-metadata.json` (`langfuse_session_ids`). All 540 traces were found in
their sessions (`build_index.py --verify`).

## Caveats

- **Reruns.** 138 v2 trials have at least one earlier attempt set aside, all
  first hit by the provider accounts running out of credit (Kimi 106, OpenAI
  32). Some needed another rerun: 4 kimi-k3.1-pro trials after an OpenRouter
  provider error, 1 Codex gpt-6.1-sol trial whose run hung, 1 after a
  container name conflict, and 4 Kimi trials stopped about 2 minutes in when
  the number of parallel trials was lowered. The reports hold the last
  attempt only. 20 of the reused v1 trials are
  themselves reruns from the v1 credit outages. Rerun traces share the trace
  of their failed attempt (see "Known issue: some traces mix attempts" in
  `../README.md`).
- **One trial scored 0 by hand.** In L1 ReAct gpt-5-2025-08-07 `task_5`
  k3 the model submitted prose (its plan) instead of a circuit. Corral tried
  to open the text as a file in the workspace and failed ("File name too
  long") before the scorer ran, so no score was recorded. It is a model
  failure and is reported as 0; the original evaluation error stays in the
  trial index, and the override is recorded in the run's `provenance.json`.
  The resistor tasks now skip file-path resolution (`resolve_answer=False`),
  so a prose answer goes straight to the scorer and scores 0.
- **Sandbox CPU count.** Each sandbox is capped at 2 CPUs, but `nproc` and
  `os.cpu_count()` report all 128 host cores. Agents size their own search
  scripts from that (`multiprocessing.Pool(24)`, `NUMBA_NUM_THREADS=32`), so
  24–32 workers share 2 CPUs. This was the same for every trial.
- **Long trials.** Agents often run their own optimisation scripts in the
  sandbox, in `terminal` calls of up to 60 minutes that they choose
  themselves. `terminal` took 232 of 345 trial-hours in the first 374
  finished trials; the task's own tools took under 2 hours. Trials ran from
  a few minutes to over 8 hours.
- **Machine load.** Runs shared the machine with the spectra, retro,
  wetlab and stargazer pools; wall-clock durations are not comparable with other runs.
- **Comparison with the October full runs.** The full v4 runs cover all 10
  tasks per level; compare per task only.

## AI Scientist (claude-opus-4-7)

`ai-scientist__claude-opus-4-7` in each level folder (k = 5, 30 trials).

| Level | Passes (of 15) |
|---|---:|
| 1 | 4 |
| 2 | 2 |

6 of 30 trials pass. No trial had a refused reply.

Settings: `--max-iterations 100` (the AI Scientist's LLM-call budget), agent
kwargs `{"config_profile": "default", "config": {"max_tool_calls": 256,
"max_actions_per_node": 256, "max_search_nodes": 8, "max_validation_nodes": 8},
"reasoning_effort": "medium"}`, surrender off, Docker sandbox (2 CPUs, 6 GB,
4096 PIDs; guardrails on, evaluation notice off). `use_structured_output: false`. Run 2026-11-23/24 from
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
| 1 | 6 | 3 |
| 2 | 2 | 7 |

8 of 30 trials pass; 10 ended at the model-request limit before
submitting.

Settings: `--agent denario --model anthropic/claude-opus-4-7`, agent kwargs
`{"reasoning_effort": "medium"}`, `--max-iterations 100` (Denario's
model-request budget, including planning and review), surrender off, Docker
sandbox (2 CPUs, 6 GB, 4096 PIDs; guardrails on, evaluation notice off).
Worker-response limit 256 MiB (`CORRAL_MAX_WORKER_RESPONSE_BYTES`).
Single-trial runs merged with `scripts/merge_trial_reports.py`.

Code and reruns: trials ran on `main` 9269652a4 merged with PR #482
(b1a7783b8) on 2026-11-24/25; trials that crashed on infrastructure (a full
disk, connection loss) were rerun then. 1 of the 30 trials hit Denario
or image bugs fixed since (broken MoLFormer from an unpinned `transformers`,
the `record_status_starter` loop, `KeyError: 'name'`, `UnboundLocalError`) and
were rerun on 2026-11-27/28 at `main` 2bd3114b5 (#482 merged, with #518 and
#519); their Langfuse sessions end in `-rerun`. The other trials are unchanged.

## Epistemic Agent

Each model ran five trials on each of three tasks per level with detailed feedback. The Claude runs used incremental Gemma annotations, KnowLine submission decisions, and a 50-iteration limit. The GPT runs used incremental graph annotation and stored their traces locally.

| Model | Level | Passed | Pass@5 | Pass^5 | Report |
|---|---:|---:|---:|---:|---|
| Claude Opus 4.5 | 1 | 0/15 | 0.0000 | 0.0000 | [Level 1 report](level_1/epistemic__claude-opus-4-5-20251101/report.json.gz) |
| Claude Opus 4.5 | 2 | 0/15 | 0.0000 | 0.0000 | [Level 2 report](level_2/epistemic__claude-opus-4-5-20251101/report.json.gz) |
| Claude Opus 4.7 | 1 | 11/15 | 0.9932 | 0.3852 | [Level 1 report](level_1/epistemic__claude-opus-4-7/report.json.gz) |
| Claude Opus 4.7 | 2 | 8/15 | 0.9481 | 0.1161 | [Level 2 report](level_2/epistemic__claude-opus-4-7/report.json.gz) |
| Claude Opus 5.5 | 1 | 11/15 | 0.9932 | 0.3852 | [Level 1 report](level_1/epistemic__claude-opus-5-5/report.json.gz) |
| Claude Opus 5.5 | 2 | 5/15 | 0.5573 | 0.1093 | [Level 2 report](level_2/epistemic__claude-opus-5-5/report.json.gz) |
| GPT-5 (2025-08-07) | 1 | 0/15 | 0.0000 | 0.0000 | [Level 1 report](level_1/epistemic__gpt-5-2025-08-07/report.json.gz) |
| GPT-5 (2025-08-07) | 2 | 0/15 | 0.0000 | 0.0000 | [Level 2 report](level_2/epistemic__gpt-5-2025-08-07/report.json.gz) |
| GPT-5.6 Sol | 1 | 14/15 | 0.9999 | 0.7759 | [Level 1 report](level_1/epistemic__gpt-5.6-sol/report.json.gz) |
| GPT-5.6 Sol | 2 | 10/15 | 0.9707 | 0.3627 | [Level 2 report](level_2/epistemic__gpt-5.6-sol/report.json.gz) |
| GPT-6.1 Sol | 1 | 15/15 | 1.0000 | 1.0000 | [Level 1 report](level_1/epistemic__gpt-6.1-sol/report.json.gz) |
| GPT-6.1 Sol | 2 | 15/15 | 1.0000 | 1.0000 | [Level 2 report](level_2/epistemic__gpt-6.1-sol/report.json.gz) |

## Epistemic Agent with neutral feedback

The [neutral-feedback ablation](../../ablations/mini-v2/epistemic-neutral/resistor_network/README.md) includes GPT-6.1 Sol (30/30 passed) and Claude Opus 5.5 (26/30 passed). The collection README records refusal counts by model and level.
