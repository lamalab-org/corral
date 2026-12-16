# Wetlab reports: corral-mini v2

The original benchmark covers 36 runs (18 agent/model pairs × levels 2 and 3), 3 tasks per level × k = 5,
540 trials. Layout, names and index columns follow
[`../../README.md`](../../README.md). The October full-benchmark runs are in
[`../`](..).

## Tasks

| Level | Tasks |
|---|---|
| 2 | `qualysis_lvl2_01`, `qualysis_lvl2_08`, `qualysis_lvl2_10` |
| 3 | `qualysis_lvl3_05`, `qualysis_lvl3_09`, `qualysis_lvl3_10` |

`qualysis_lvl2_10` and `qualysis_lvl3_10` are also in corral-mini v1; their
trials come from the v1 runs (same task, settings and code).

## Results (passes out of 15 per level)

| Batch | Agent | Model | L2 passes | L2 pass@5 | L2 pass^5 | L3 passes | L3 pass@5 | L3 pass^5 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 1 | openhands | kimi-k3.1-pro | 7 | 0.66 | 0.14 | 2 | 0.45 | 0.00 |
| 1 | react | kimi-k3.1-pro | 9 | 0.95 | 0.34 | 5 | 0.64 | 0.03 |
| 1 | claude-code | claude-opus-5-5 | 14 | 1.00 | 0.78 | 11 | 1.00 | 0.24 |
| 1 | react | claude-opus-5-5 | 15 | 1.00 | 1.00 | 13 | 1.00 | 0.55 |
| 1 | codex | gpt-6.1-sol | 15 | 1.00 | 1.00 | 15 | 1.00 | 1.00 |
| 1 | react | gpt-6.1-sol | 15 | 1.00 | 1.00 | 13 | 1.00 | 0.69 |
| 2 | openhands | kimi-k2.5 | 6 | 0.64 | 0.11 | 0 | 0.00 | 0.00 |
| 2 | react | kimi-k2.5 | 4 | 0.33 | 0.11 | 1 | 0.22 | 0.00 |
| 2 | claude-code | claude-opus-4-7 | 10 | 0.97 | 0.36 | 3 | 0.53 | 0.00 |
| 2 | react | claude-opus-4-7 | 2 | 0.31 | 0.00 | 1 | 0.22 | 0.00 |
| 2 | codex | gpt-5.6-sol | 15 | 1.00 | 1.00 | 9 | 0.97 | 0.14 |
| 2 | react | gpt-5.6-sol | 12 | 1.00 | 0.47 | 5 | 0.33 | 0.33 |
| 3 | openhands | kimi-k2-0905 | 1 | 0.22 | 0.00 | 0 | 0.00 | 0.00 |
| 3 | react | kimi-k2-0905 | 4 | 0.55 | 0.03 | 1 | 0.22 | 0.00 |
| 3 | claude-code | claude-opus-4-5-20251101 | 5 | 0.84 | 0.01 | 4 | 0.55 | 0.03 |
| 3 | react | claude-opus-4-5-20251101 | 7 | 0.86 | 0.11 | 1 | 0.22 | 0.00 |
| 3 | codex | gpt-5-2025-08-07 | 8 | 0.86 | 0.34 | 0 | 0.00 | 0.00 |
| 3 | react | gpt-5-2025-08-07 | 9 | 0.89 | 0.22 | 0 | 0.00 | 0.00 |

242 of 540 trials pass.

## Settings

k = 5, 50 iterations, reasoning effort `medium` (provider default for
kimi-k2-0905), surrender off, Docker sandbox with 2 CPUs, 6 GB and a 4096 PID
limit per trial, Langfuse on. Kimi via OpenRouter (`max_tokens` 32768, no
fallbacks): kimi-k3.1-pro on Modal, kimi-k2.5 and kimi-k2-0905 on Novita.

Each trial ran as its own `corral bench --trials 1` run; the reports are
merged with `scripts/merge_trial_reports.py` (metrics recomputed, messages and
tool calls rebuilt from each trial's final state, source runs in
`provenance.json`).

## AI Scientist (claude-opus-4-7)

`ai-scientist__claude-opus-4-7` in each level folder (k = 5, 30 trials).

| Level | Passes (of 15) |
|---|---:|
| 2 | 2 |
| 3 | 0 |

2 of 30 trials pass. No trial had a refused reply.

Settings: `--max-iterations 100` (the AI Scientist's LLM-call budget), agent
kwargs `{"config_profile": "default", "config": {"max_tool_calls": 256,
"max_actions_per_node": 256, "max_search_nodes": 8, "max_validation_nodes": 8},
"reasoning_effort": "medium"}`, surrender off, Docker sandbox (2 CPUs, 6 GB,
4096 PIDs; guardrails on, evaluation notice off). Structured output on (the profile default). Run 2026-11-23/24 from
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
| 2 | 3 | 5 |
| 3 | 0 | 6 |

3 of 30 trials pass; 11 ended at the model-request limit before
submitting.

Settings: `--agent denario --model anthropic/claude-opus-4-7`, agent kwargs
`{"reasoning_effort": "medium"}`, `--max-iterations 100` (Denario's
model-request budget, including planning and review), surrender off, Docker
sandbox (2 CPUs, 6 GB, 4096 PIDs; guardrails on, evaluation notice off). The original image adds a prebuilt fontconfig cache (`fc-cache -s`; on `main` since #519): without it, plotting code makes fontconfig write cache symlinks into the workspace, which Corral rejects.
Worker-response limit 256 MiB (`CORRAL_MAX_WORKER_RESPONSE_BYTES`).
Single-trial runs merged with `scripts/merge_trial_reports.py`.

Code and reruns: trials ran on `main` 9269652a4 merged with PR #482
(b1a7783b8) on 2026-11-24/25; trials that crashed on infrastructure (a full
disk, connection loss) were rerun then. 5 of the 30 trials hit Denario
or image bugs fixed since (broken MoLFormer from an unpinned `transformers`,
the `record_status_starter` loop, `KeyError: 'name'`, `UnboundLocalError`) and
were rerun on 2026-11-27/28 at `main` 2bd3114b5 (#482 merged, with #518 and
#519); their Langfuse sessions end in `-rerun`. The other trials are unchanged.

## Epistemic Agent

Each model ran five trials on each of three tasks per level with detailed feedback. The Claude runs used incremental Gemma annotations, KnowLine submission decisions, and a 50-iteration limit. The GPT runs used incremental graph annotation and stored their traces locally.

| Model | Level | Passed | Pass@5 | Pass^5 | Report |
|---|---:|---:|---:|---:|---|
| Claude Opus 4.5 | 2 | 3/15 | 0.5315 | 0.0035 | [Level 2 report](level_2/epistemic__claude-opus-4-5-20251101/report.json.gz) |
| Claude Opus 4.5 | 3 | 2/15 | 0.3074 | 0.0034 | [Level 3 report](level_3/epistemic__claude-opus-4-5-20251101/report.json.gz) |
| Claude Opus 4.7 | 2 | 7/15 | 0.7815 | 0.3335 | [Level 2 report](level_2/epistemic__claude-opus-4-7/report.json.gz) |
| Claude Opus 4.7 | 3 | 4/15 | 0.5540 | 0.0260 | [Level 3 report](level_3/epistemic__claude-opus-4-7/report.json.gz) |
| Claude Opus 5.5 | 2 | 6/15 | 0.9222 | 0.0102 | [Level 2 report](level_2/epistemic__claude-opus-5-5/report.json.gz) |
| Claude Opus 5.5 | 3 | 1/15 | 0.2241 | 0.0001 | [Level 3 report](level_3/epistemic__claude-opus-5-5/report.json.gz) |
| GPT-5 (2025-08-07) | 2 | 11/15 | 0.9964 | 0.2444 | [Level 2 report](level_2/epistemic__gpt-5-2025-08-07/report.json.gz) |
| GPT-5 (2025-08-07) | 3 | 2/15 | 0.3074 | 0.0034 | [Level 3 report](level_3/epistemic__gpt-5-2025-08-07/report.json.gz) |
| GPT-5.6 Sol | 2 | 13/15 | 0.9998 | 0.5518 | [Level 2 report](level_2/epistemic__gpt-5.6-sol/report.json.gz) |
| GPT-5.6 Sol | 3 | 9/15 | 0.9706 | 0.1386 | [Level 3 report](level_3/epistemic__gpt-5.6-sol/report.json.gz) |
| GPT-6.1 Sol | 2 | 15/15 | 1.0000 | 1.0000 | [Level 2 report](level_2/epistemic__gpt-6.1-sol/report.json.gz) |
| GPT-6.1 Sol | 3 | 15/15 | 1.0000 | 1.0000 | [Level 3 report](level_3/epistemic__gpt-6.1-sol/report.json.gz) |

## Epistemic Agent with neutral feedback

The [neutral-feedback ablation](../../ablations/mini-v2/epistemic-neutral/wetlab/README.md)
includes GPT-6.1 Sol and Claude Opus 5.5 with Gemma verification enabled. GPT-6.1 Sol passed
14/15 trials at Level 2 and 15/15 at Level 3 in the verified rerun. Claude
Opus 5.5 passed 13/15 at Level 2 and 12/15 at Level 3. Provider refusals
affected one Claude trial per level, including the default retry on each trial.

[Run index](runs.csv) · [Trial index](trials.csv)
