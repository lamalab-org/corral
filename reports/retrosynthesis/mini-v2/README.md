# Retrosynthesis reports: corral-mini v2

36 runs (18 agent/model pairs × levels 2 and 3), 3 tasks per level × k = 5,
540 trials. Layout, names and index columns follow
[`../../README.md`](../../README.md). The October full-benchmark runs are in
[`../`](..).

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
| 1 | codex | gpt-6.1-sol | 4 | 0.33 | 0.11 | 14 | 1.00 | 0.78 |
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

102 of 540 trials pass (Claude and OpenAI 82 of 360, Kimi 20 of 180). Level 2
is almost unsolved: `make_9_lvl2` (a 16-reaction route) has no pass,
`make_10_lvl2` 4 (react gpt-5.6-sol) and `make_6_lvl2` 10. On level 3, gpt-6.1-sol solves 29 of 30 trials; the Claude
models mostly solve `make_7_lvl3`; gpt-5 solves none. The October runs found
the same level-2 tasks hard (`make_9_lvl2` 1 and `make_10_lvl2` 4 passes in 35
trials each).

200 trials end with an error, all kept as failures: 189 used up the 50-step
budget without a submission (Codex call budget, ReAct interaction budget,
Claude Agent SDK `error_max_turns`, OpenHands iteration limit), 5 OpenHands
runs finished without calling `submit_answer`, 5 prompts exceeded the model's
context limit, and the provider rejected 1 kimi-k2-0905 request as invalid. The other failures submitted a route the scorer rejects.

## Reused trials

- **`make_10_lvl2`** (90 trials) comes from the first v2 run (2026-11-10). The
  task is not affected by the database or buyables fixes.
- **80 trials** of claude-code/claude-opus-5-5, react/claude-opus-5-5,
  codex/gpt-5.6-sol and react/gpt-5.6-sol on `make_6_lvl2`, `make_6_lvl3`,
  `make_7_lvl3` and `make_8_lvl3` come from the 2026-11-12 rerun of the October
  full benchmark (same runner, images, database, settings and prompts; only the
  Langfuse session differs). They are part of the corrected October reports in
  [`../`](..).
- All other trials (370) were run for these picks on 2026-11-13.

## Settings

k = 5, 50 iterations, reasoning effort `medium`, surrender off, Docker sandbox
with 2 CPUs, 6 GB and a 4096 PID limit per trial,
`OPENBLAS_NUM_THREADS`/`OMP_NUM_THREADS`/`MKL_NUM_THREADS` = 2, Langfuse on.
Codex enforced the 50-call budget (#465). Kimi via OpenRouter (`max_tokens`
32768, no fallbacks): kimi-k3.1-pro on Modal, kimi-k2.5 and kimi-k2-0905 on
Novita; kimi-k2-0905 runs with the provider's default reasoning setting.

All trials used reaction database v2 (`ghcr.io/lamalab-org/corral-retro-db:v2`,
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
ID (`retrosynthesis-mini-v2-l<L>-<agent>-<model>`, in `run-metadata.json`);
the 80 reused full-rerun trials keep their session
(`retrosynthesis-full-rerun-20261112-l<L>-<agent>-<model>`, listed under
`langfuse_session_ids`). All 540 traces were found (`build_index.py --verify`).

## Caveats

- **Reruns after credit ran out:** 66 OpenAI trials and 1 kimi-k3.1-pro trial
  (OpenRouter HTTP 402); the reports hold the reruns only. Kimi ran with a
  credit guard (no new trial below $5), cheaper models first and kimi-k3.1-pro
  last.
- **Tools.** No trial log shows a database connection error.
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
