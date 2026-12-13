# Retrosynthesis reports: corral-mini v2

The main comparison covers 36 runs (18 agent/model pairs × levels 2 and 3),
with three tasks per level and five trials per task. The indexes include
those 540 trials plus 90 supplementary trials for AI Scientist, Denario and
the Epistemic Agent, for 42 runs and 630 trials in total. See the
[report conventions](../../README.md) and [October full benchmark](../full/).

[Run index](runs.csv) · [Trial index with Langfuse links](trials.csv)

## Tasks

| Level | Tasks |
|---|---|
| 2 | `make_6_lvl2`, `make_9_lvl2`, `make_10_lvl2` |
| 3 | `make_6_lvl3`, `make_7_lvl3`, `make_8_lvl3` |

These are the retrosynthesis picks of the corrected corral-mini v2 manifest
(#492). The first v2 picks (`make_1`, `make_5_lvl3`) were selected from October
scores taken before the reaction-database and buyables fixes; the tasks were
reselected from the corrected October reports with the same method.

## Results (passes out of 15 per level)

| Batch | Agent | Model | L2 passes | L2 pass@5 | L2 pass^5 | L3 passes | L3 pass@5 | L3 pass^5 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 1 | claude-code | claude-opus-5-5 | 1 | 0.22 | 0.00 | 5 | 0.56 | 0.11 |
| 1 | react | claude-opus-5-5 | 0 | 0.00 | 0.00 | 6 | 0.92 | 0.01 |
| 1 | codex | gpt-6.1-sol | 3 | 0.33 | 0.03 | 15 | 1.00 | 1.00 |
| 1 | react | gpt-6.1-sol | 0 | 0.00 | 0.00 | 15 | 1.00 | 1.00 |
| 2 | claude-code | claude-opus-4-7 | 0 | 0.00 | 0.00 | 5 | 0.33 | 0.33 |
| 2 | react | claude-opus-4-7 | 0 | 0.00 | 0.00 | 4 | 0.33 | 0.11 |
| 2 | codex | gpt-5.6-sol | 1 | 0.22 | 0.00 | 7 | 0.64 | 0.34 |
| 2 | react | gpt-5.6-sol | 4 | 0.33 | 0.11 | 7 | 0.64 | 0.34 |
| 3 | claude-code | claude-opus-4-5-20251101 | 0 | 0.00 | 0.00 | 5 | 0.64 | 0.03 |
| 3 | react | claude-opus-4-5-20251101 | 0 | 0.00 | 0.00 | 4 | 0.33 | 0.11 |
| 3 | codex | gpt-5-2025-08-07 | 0 | 0.00 | 0.00 | 0 | 0.00 | 0.00 |
| 3 | react | gpt-5-2025-08-07 | 0 | 0.00 | 0.00 | 0 | 0.00 | 0.00 |
| 1 | openhands | kimi-k3.1-pro | 3 | 0.33 | 0.03 | 5 | 0.56 | 0.11 |
| 1 | react | kimi-k3.1-pro | 0 | 0.00 | 0.00 | 5 | 0.56 | 0.11 |
| 2 | openhands | kimi-k2.5 | 0 | 0.00 | 0.00 | 2 | 0.45 | 0.00 |
| 2 | react | kimi-k2.5 | 0 | 0.00 | 0.00 | 1 | 0.22 | 0.00 |
| 3 | openhands | kimi-k2-0905 | 1 | 0.22 | 0.00 | 1 | 0.22 | 0.00 |
| 3 | react | kimi-k2-0905 | 0 | 0.00 | 0.00 | 2 | 0.31 | 0.00 |

102 of 540 trials pass (Claude and OpenAI 82 of 360, Kimi 20 of 180).
On Level 2, `make_9_lvl2` has no passes, `make_10_lvl2` has four (ReAct
with GPT-5.6 Sol) and `make_6_lvl2` has nine. On Level 3, GPT-6.1 Sol
passes all 30 trials across Codex and ReAct. The Claude models mostly
solve `make_7_lvl3`, and GPT-5 solves none.

195 trials end with an error and count as failures. Of these, 184 reached
the 50-step budget without a submission, five OpenHands runs finished
without calling `submit_answer`, five prompts exceeded the model's context
limit and the provider rejected one invalid Kimi K2 0905 request.

### Codex with GPT-6.1 Sol on Retro v3

The 2026-12-13 runs at `918bdf8386` replace both November Codex reports for
GPT-6.1 Sol. They use the read-only v3 reaction catalog on the `corral-retro`
Docker network, the bundled price snapshot, guardrails on and evaluation
awareness off. The task IDs and budgets stayed the same. The catalog,
prompts, tools and scoring code changed together, so comparisons with the
other rows span different environment versions.

| Level | Passed | Pass@5 | Pass^5 | Report | Provenance |
|---|---:|---:|---:|---|---|
| 2 | 3/15 | 0.3299 | 0.0259 | [Level 2 report](level_2/codex__gpt-6.1-sol/report.json.gz) | [Source runs](level_2/codex__gpt-6.1-sol/provenance.json) |
| 3 | 15/15 | 1.0000 | 1.0000 | [Level 3 report](level_3/codex__gpt-6.1-sol/report.json.gz) | [Source runs](level_3/codex__gpt-6.1-sol/provenance.json) |

All three Level 2 passes were on `make_6_lvl2`. Four `make_9_lvl2` trials
exhausted the 50-call budget. No scorer errors occurred. The reports redact
credentials from tool output and messages. All 30 traces were verified
against the Langfuse observations API.

## Reused trials

- **85 trials** of `make_10_lvl2` come from the first v2 run (2026-11-10).
- **80 trials** of claude-code/claude-opus-5-5, react/claude-opus-5-5,
  codex/gpt-5.6-sol and react/gpt-5.6-sol on `make_6_lvl2`, `make_6_lvl3`,
  `make_7_lvl3` and `make_8_lvl3` come from the 2026-11-12 rerun of the October
  full benchmark (same runner, images, database, settings and prompts; only the
  Langfuse session differs). They are part of the corrected October reports in
  [`../`](..).
- **345 trials** ran on 2026-11-13. The remaining **30 trials** are the
  Codex replacement runs on Retro v3 described above.

## Settings

k = 5, 50 iterations, reasoning effort `medium`, surrender off, Docker sandbox
with 2 CPUs, 6 GB and a 4096 PID limit per trial,
`OPENBLAS_NUM_THREADS`/`OMP_NUM_THREADS`/`MKL_NUM_THREADS` = 2, Langfuse on.
Codex enforced the 50-call budget (#465). Kimi via OpenRouter (`max_tokens`
32768, no fallbacks): kimi-k3.1-pro on Modal, kimi-k2.5 and kimi-k2-0905 on
Novita; kimi-k2-0905 runs with the provider's default reasoning setting.

The 510 November trials used reaction database v2 (`ghcr.io/lamalab-org/corral-retro-db:v2`,
port 5432) and the regenerated `buyables.sqlite` with the #485 prices and
budgets (#486). The trials of 2026-11-12/13 ran on Corral at `c667e9b10`
(images built 2026-11-12); the reused `make_10_lvl2` trials on `ad800a2a5`
(including #475, which runs `verify_route` in the controller). The tools query
the `corral-retro-db` Postgres container through the Docker gateway
(`RETRO_DB_HOST=172.17.0.1`). The reference routes of all six tasks pass the
scorer on this database and buyables set.

Each trial ran as its own `corral bench --trials 1` run; the reports are
merged with `scripts/merge_trial_reports.py` (metrics recomputed, messages and
tool calls rebuilt from each trial's final state, source runs in
`provenance.json`).

**Langfuse.** Each run's trials share one session named after the merged run
ID in `run-metadata.json`. The 80 reused full-rerun trials keep their
original sessions through `langfuse_session_ids`. The two Retro v3 runs
record their separate Langfuse project in `langfuse_project_id`.

## Caveats

- **Reruns after credit ran out:** 66 OpenAI trials and 1 kimi-k3.1-pro trial
  (OpenRouter HTTP 402); the reports hold the reruns only. Kimi ran with a
  credit guard (no new trial below $5), cheaper models first and kimi-k3.1-pro
  last.
- **Tools.** The v3 catalog rejected attempts to connect as `postgres`.
  The launcher provides the read-only `retro_reader` account for queries.
- **Machine load.** Runs shared the machine with the spectra pools; wall-clock
  durations are not comparable with other runs.
- **Comparison with the October full runs.** The full runs cover all 10
  tasks per level; compare per task only.

## AI Scientist (claude-opus-4-7)

`ai-scientist__claude-opus-4-7` in each level folder (k = 5, 30 trials).

| Level | Passes (of 15) |
|---|---:|
| 2 | 0 |
| 3 | 4 |

4 of 30 trials pass. No trial had a refused reply.

Settings: `--max-iterations 100` (the AI Scientist's LLM-call budget), agent
kwargs `{"config_profile": "default", "config": {"max_tool_calls": 256,
"max_actions_per_node": 256, "max_search_nodes": 8, "max_validation_nodes": 8},
"reasoning_effort": "medium"}`, surrender off, Docker sandbox (2 CPUs, 6 GB,
4096 PIDs; guardrails on, evaluation notice off). Structured output on; retro DB `corral-retro-db:v2` via `RETRO_DB_HOST`/`RETRO_DB_PORT`. Run 2026-11-23/24 from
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
| 2 | 0 | 11 |
| 3 | 5 | 7 |

5 of 30 trials pass; 18 ended at the model-request limit before
submitting. One L2 trial ended because Denario's final researcher step did not confirm the answer.

Settings: `--agent denario --model anthropic/claude-opus-4-7`, agent kwargs
`{"reasoning_effort": "medium"}`, `--max-iterations 100` (Denario's
model-request budget, including planning and review), surrender off, Docker
sandbox (2 CPUs, 6 GB, 4096 PIDs; guardrails on, evaluation notice off). Retro DB `corral-retro-db:v2` via `RETRO_DB_HOST`/`RETRO_DB_PORT`.
Worker-response limit 256 MiB (`CORRAL_MAX_WORKER_RESPONSE_BYTES`).
Single-trial runs merged with `scripts/merge_trial_reports.py`.

Code and reruns: trials ran on `main` 9269652a4 merged with PR #482
(b1a7783b8) on 2026-11-24/25; trials that crashed on infrastructure (a full
disk, connection loss) were rerun then. 8 of the 30 trials hit Denario
or image bugs fixed since (broken MoLFormer from an unpinned `transformers`,
the `record_status_starter` loop, `KeyError: 'name'`, `UnboundLocalError`) and
were rerun on 2026-11-27/28 at `main` 2bd3114b5 (#482 merged, with #518 and
#519); their Langfuse sessions end in `-rerun`. The other trials are unchanged.

## Epistemic Agent (GPT-6.1 Sol)

GPT-6.1 Sol passed 14 of 30 trials on the Mini v2 task selection from
`origin/main` at `bb109ae171`. The agent used the OpenAI Responses API with
the tool-calling backbone, medium reasoning, a 128,000-token output cap,
and a 50-iteration limit per trial. The original Docker schedule covered both
levels with up to ten active trials.

| Level | Passed | Pass@5 | Pass^5 | Report |
|---|---:|---:|---:|---|
| 2 | 0/15 | 0.0000 | 0.0000 | [Level 2 report](level_2/epistemic__gpt-6.1-sol/report.json.gz) |
| 3 | 14/15 | 0.9999 | 0.7759 | [Level 3 report](level_3/epistemic__gpt-6.1-sol/report.json.gz) |

Motif annotation used a 0.5 cutoff and trimmed tool outputs to 6,000
characters. KnowLine-31B-Gen1 made decisions on GPU 0, and Gemma-4-31B-it
supplied explanations on GPU 5. The watcher flagged zero refusals or unusual
stop reasons across 440 actor responses, including the continuation.

The Level 2 report includes a continuation for `make_10_lvl2` trial 1 after
the original annotation context error. The continuation used a 262,144-token
decision context on GPU 2, submitted an answer, and scored 0.0.

The per-level reports include execution IDs, conversations, motif reviews,
tool calls, and scores. The local trace browser can open both compressed reports.
[Level 2 provenance](level_2/epistemic__gpt-6.1-sol/provenance.json) · [Level 3 provenance](level_3/epistemic__gpt-6.1-sol/provenance.json)

## Epistemic Agent with neutral feedback

The [neutral-feedback ablation](../../ablations/mini-v2/epistemic-neutral/retrosynthesis/README.md) includes GPT-6.1 Sol (17/30 passed) and Claude Opus 5.5 (0/30 passed). The collection README records refusal counts by model and level.
