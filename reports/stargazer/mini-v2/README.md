# Stargazer Mini v2 reports

[Run index](runs.csv) · [Trial index with Langfuse links](trials.csv) ·
[Selection protocol and audit](../../../corral_mini/README.md#stargazer-level-1-refresh-2026-11-28)

The collection contains 52 runs and 780 indexed trials. The Claude, OpenAI,
and Kimi campaign in #523 contributes 36 runs and 540 trials, with 320 reused
and 220 new trials. AI Scientist (#515) and Denario (#517) each contribute
two additional runs and 30 trials on the same tasks. The Epistemic Agent
adds 12 runs and 180 trials.

| Level | Tasks |
|---|---|
| 1 | `seed300025_diff1`, `seed611761_diff5`, `seed630238_diff4` |
| 2 | `seed122_diff10`, `seed176_diff9`, `seed1_diff8` |

The campaign uses five trials per task and the same 18 agent/model pairs as
the other Mini v2 environments. Claude runs use Claude Code and ReAct, OpenAI
runs use Codex and ReAct, and Kimi runs use OpenHands and ReAct.

Claude and OpenAI need new trials only on `seed300025_diff1`. Kimi needs new
trials on all six tasks. The October and v4-additions Kimi runs used Kimi K3,
and the Mini v2 matrix uses K3.1 Pro, K2.5 and K2 0905.

| Family | Reusable Level 1 trials | Reusable Level 2 trials | New trials |
|---|---:|---:|---:|
| Claude | 70 | 90 | 20 |
| OpenAI | 70 | 90 | 20 |
| Kimi | 0 | 0 | 180 |
| **Total** | **140** | **180** | **220** |

The Claude and OpenAI Level 2 reports come from the original Stargazer
Mini v2 campaign (commit `a293ca086`), which used the same three Level 2
tasks. The Level 1 replacement tasks come from the
[v4 additions](../l1-v4-additions/). The October
[full reports](../full/) supply `seed300025_diff1` for Claude Code and ReAct
with Opus 5.5 and for Codex and ReAct with GPT-5.6 Sol. Each assembled Level 1
report preserves the source execution and Langfuse IDs and records its
per-task provenance. The October and v4 reports used different sandbox
memory limits for some agent/model pairs. See the source reports for settings.

## New trials

The top-up uses Stargazer at `9269652a4`, with 50 iterations,
no surrender, and the pinned task Docker images. Each trial uses 2 CPUs,
6 GB of memory and a 4096 PID limit. The three numerical-library thread
limits are set to 2.

Kimi uses OpenRouter with provider fallback disabled and a 32,768-token
output limit. Kimi K3.1 Pro uses Modal with medium reasoning. Kimi K2 0905
uses Novita with provider-default reasoning. For Kimi K2.5, the original
Novita route returned HTTP 404 on both harnesses because the endpoint was
unavailable. The top-up pins the same model to Amazon Bedrock in
`us-east-2` with medium reasoning. [OpenRouter endpoint listing](https://openrouter.ai/api/v1/models/moonshotai/kimi-k2.5/endpoints)

## Results

| Family | Level 1 passes | Level 2 passes |
|---|---:|---:|
| Claude | 84/90 | 0/90 |
| OpenAI | 61/90 | 0/90 |
| Kimi | 33/90 | 0/90 |

## Kimi retries and worker interruptions

The benchmark excludes attempts that ended with provider or credit errors.
Five Kimi K2.5 trials in the first retry batch stalled and were replaced.
The superseded attempts and their checkpoints were retained separately.
Two of the five replacements also stalled in `PythonREPL`. The operator sent
SIGTERM to the two tool workers while keeping the trial controllers running.
Each agent resumed after the tool error and submitted a scored answer. Both
scored zero.

| Level | ReAct task | Scheduled trial | Model calls before interruption | Final model calls |
|---|---|---:|---:|---:|
| 1 | `seed630238_diff4` | 4 | 34 | 45 |
| 2 | `seed122_diff10` | 4 | 33 | 39 |

## AI Scientist (claude-opus-4-7)

`ai-scientist__claude-opus-4-7` in each level folder (k = 5, 30 trials).

| Level | Passes (of 15) | Per task |
|---|---:|---|
| 1 | 11 | `seed300025_diff1` 4 · `seed611761_diff5` 2 · `seed630238_diff4` 5 |
| 2 | 0 | 0 · 0 · 0 |

11 of 30 trials pass. 3 Level 1 trials ran out of the 100-call budget; the
others ended normally. No trial had a refused reply.

Settings as in the other corral-mini v2 AI Scientist runs: `--max-iterations 100`
(the AI Scientist's LLM-call budget), agent kwargs `{"config_profile": "default",
"config": {"max_tool_calls": 256, "max_actions_per_node": 256,
"max_search_nodes": 8, "max_validation_nodes": 8, "use_structured_output":
false}, "reasoning_effort": "medium"}`, surrender off, Docker sandbox (2 CPUs,
6 GB, 4096 PIDs; guardrails on, evaluation notice off). Code: the same local
refusal-retry branch (`main` 375ba7750 + refusal retry, 1a4e88792) with
`tasks/stargazer/` taken from `main` 9269652a4 (#513, the v4 bank; #513 changed
nothing else), local commit 3275867dd. Image
`corral-stargazer:ai-scientist-3275867dd` (pinned stargazer recipe, no extras).
Run 2026-11-28/29. Single-trial runs merged with `scripts/merge_trial_reports.py`.

## Denario (claude-opus-4-7)

`denario__claude-opus-4-7` in each level folder (k = 5, 30 trials). The reports
are `report.json.xz`, as for the other Denario reports.

| Level | Passes (of 15) | Per task | Hit the 100-request limit |
|---|---:|---|---:|
| 1 | 11 | `seed300025_diff1` 5 · `seed611761_diff5` 4 · `seed630238_diff4` 2 | 4 |
| 2 | 0 | 0 · 0 · 0 | 2 |

11 of 30 trials pass; 6 ended at the model-request limit. Two Level 2 trials
ended when CMBagent gave up after repeated failed attempts: one with the
"CMBagent ended without a 'researcher_response_formatter' message" error, and one
where CMBagent's own cleanup then failed (`FileNotFoundError` on
`experiment_generation_output/planning/data/`). The failed attempts in that trial
were the agent's own code (a wrong keyword argument to a Stargazer helper,
`import astropy`); both count as failures.

Settings as in the other corral-mini v2 Denario runs: `--agent denario --model
anthropic/claude-opus-4-7`, agent kwargs `{"reasoning_effort": "medium"}`,
`--max-iterations 100` (Denario's model-request budget, including planning and
review), surrender off, Docker sandbox (2 CPUs, 6 GB, 4096 PIDs; guardrails on,
evaluation notice off), worker-response limit 256 MiB. Code: `main` 2bd3114b5
(#482 merged, with #518 and #519), the code of the Denario reruns. Run
2026-11-28/29. Single-trial runs merged with `scripts/merge_trial_reports.py`.

**Image without astropy.** The image is the pinned stargazer recipe with
`CORRAL_EXTRAS=denario`, minus astropy (`corral-stargazer:denario-2bd3114b5-noastropy`).
The Denario extra pulls in astropy, which no other agent's stargazer image has.
REPL workers have no `HOME`, so `import astropy` failed with "Could not determine
home directory" and left the REPL unusable; the first smoke trial gave up on that
and was set aside. Removing astropy gives Denario the same Python packages as the
other agents (where `import astropy` fails with `ModuleNotFoundError`); Denario
and CMBagent do not need it. None of the 30 trials hit the `HOME` error.
Two trials (L1 `seed630238_diff4` k4, L2 `seed122_diff10` k4) tried `pip install astropy`,
which fails because the sandbox cannot reach PyPI; the infrastructure scan lists them as
`environment_crash` (review). Both continued and failed on their answers.

## Epistemic Agent

Each model ran five trials on each of three tasks per level with detailed feedback. The Claude runs used incremental Gemma annotations, KnowLine submission decisions, and a 50-iteration limit. The GPT runs used incremental graph annotation and stored their traces locally.

| Model | Level | Passed | Pass@5 | Pass^5 | Report |
|---|---:|---:|---:|---:|---|
| Claude Opus 4.5 | 1 | 13/15 | 0.9966 | 0.6926 | [Level 1 report](level_1/epistemic__claude-opus-4-5-20251101/report.json.gz) |
| Claude Opus 4.5 | 2 | 0/15 | 0.0000 | 0.0000 | [Level 2 report](level_2/epistemic__claude-opus-4-5-20251101/report.json.gz) |
| Claude Opus 4.7 | 1 | 13/15 | 0.9998 | 0.5518 | [Level 1 report](level_1/epistemic__claude-opus-4-7/report.json.gz) |
| Claude Opus 4.7 | 2 | 0/15 | 0.0000 | 0.0000 | [Level 2 report](level_2/epistemic__claude-opus-4-7/report.json.gz) |
| Claude Opus 5.5 | 1 | 14/15 | 0.9999 | 0.7759 | [Level 1 report](level_1/epistemic__claude-opus-5-5/report.json.gz) |
| Claude Opus 5.5 | 2 | 0/15 | 0.0000 | 0.0000 | [Level 2 report](level_2/epistemic__claude-opus-5-5/report.json.gz) |
| GPT-5 (2025-08-07) | 1 | 0/15 | 0.0000 | 0.0000 | [Level 1 report](level_1/epistemic__gpt-5-2025-08-07/report.json.gz) |
| GPT-5 (2025-08-07) | 2 | 0/15 | 0.0000 | 0.0000 | [Level 2 report](level_2/epistemic__gpt-5-2025-08-07/report.json.gz) |
| GPT-5.6 Sol | 1 | 13/15 | 0.9966 | 0.6926 | [Level 1 report](level_1/epistemic__gpt-5.6-sol/report.json.gz) |
| GPT-5.6 Sol | 2 | 0/15 | 0.0000 | 0.0000 | [Level 2 report](level_2/epistemic__gpt-5.6-sol/report.json.gz) |
| GPT-6.1 Sol | 1 | 15/15 | 1.0000 | 1.0000 | [Level 1 report](level_1/epistemic__gpt-6.1-sol/report.json.gz) |
| GPT-6.1 Sol | 2 | 0/15 | 0.0000 | 0.0000 | [Level 2 report](level_2/epistemic__gpt-6.1-sol/report.json.gz) |

## Epistemic Agent with neutral feedback

The [neutral-feedback ablation](../../ablations/mini-v2/epistemic-neutral/stargazer/README.md) includes GPT-6.1 Sol (15/30 passed) and Claude Opus 5.5 (14/30 passed). The collection README records refusal counts by model and level.
