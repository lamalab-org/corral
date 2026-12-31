# Retrosynthesis reports for Corral Mini v2

The collection covers **52 runs and 780 trials** on Retro v3. The 40 baseline
runs and 12 [Epistemic Agent](#epistemic-agent) runs cover 26 agent and
model combinations. Each combination ran five trials on each of six tasks.

[Results by model](../README.md) · [Run index](runs.csv) · [Trial index with Langfuse links](trials.csv)

## Database access

Every trial provided direct access to the read-only PostgreSQL service
`retro` through the terminal or Python. The service connects as
`retro_reader` on the `corral-retro` network or via localhost for the Kimi
K2-0905 reruns. The pinned catalog image was
`ghcr.io/lamalab-org/corral-retro-db:v3@sha256:41c53f20cb32d52941a38df4f192e9a2e8a431dea0799c2a9b3dbe65f462349f`.

The logs, receipts, final snapshots and reports showed no PostgreSQL
connection rejections or missing service profiles. Some trials ended before
the agent made a query. All 30 Codex GPT-6.1 Sol trials from December 14,
2026 returned database results.

## Level 2

| Agent | Model | Passed | Pass@5 | Pass^5 | Report | Provenance |
|---|---|---:|---:|---:|---|---|
| AI Scientist | claude-opus-4-7 | 0/15 | 0.0000 | 0.0000 | [Report](level_2/ai-scientist__claude-opus-4-7/report.json.gz) | [Source runs](level_2/ai-scientist__claude-opus-4-7/provenance.json) |
| Claude Code | claude-opus-4-5-20251101 | 0/15 | 0.0000 | 0.0000 | [Report](level_2/claude-code__claude-opus-4-5-20251101/report.json.gz) | [Source runs](level_2/claude-code__claude-opus-4-5-20251101/provenance.json) |
| Claude Code | claude-opus-4-7 | 1/15 | 0.2241 | 0.0001 | [Report](level_2/claude-code__claude-opus-4-7/report.json.gz) | [Source runs](level_2/claude-code__claude-opus-4-7/provenance.json) |
| Claude Code | claude-opus-5-5 | 5/15 | 0.6373 | 0.0293 | [Report](level_2/claude-code__claude-opus-5-5/report.json.gz) | [Source runs](level_2/claude-code__claude-opus-5-5/provenance.json) |
| Codex | gpt-5-2025-08-07 | 0/15 | 0.0000 | 0.0000 | [Report](level_2/codex__gpt-5-2025-08-07/report.json.gz) | [Source runs](level_2/codex__gpt-5-2025-08-07/provenance.json) |
| Codex | gpt-5.6-sol | 3/15 | 0.5315 | 0.0035 | [Report](level_2/codex__gpt-5.6-sol/report.json.gz) | [Source runs](level_2/codex__gpt-5.6-sol/provenance.json) |
| Codex | gpt-6.1-sol | 12/15 | 0.9965 | 0.4685 | [Report](level_2/codex__gpt-6.1-sol/report.json.gz) | [Source runs](level_2/codex__gpt-6.1-sol/provenance.json) |
| Denario | claude-opus-4-7 | 0/15 | 0.0000 | 0.0000 | [Report](level_2/denario__claude-opus-4-7/report.json.gz) | [Source runs](level_2/denario__claude-opus-4-7/provenance.json) |
| Epistemic | claude-opus-4-5-20251101 | 1/15 | 0.2241 | 0.0001 | [Report](level_2/epistemic__claude-opus-4-5-20251101/report.json.gz) | [Source runs](level_2/epistemic__claude-opus-4-5-20251101/provenance.json) |
| Epistemic | claude-opus-4-7 | 0/15 | 0.0000 | 0.0000 | [Report](level_2/epistemic__claude-opus-4-7/report.json.gz) | [Source runs](level_2/epistemic__claude-opus-4-7/provenance.json) |
| Epistemic | claude-opus-5-5 | 0/15 | 0.0000 | 0.0000 | [Report](level_2/epistemic__claude-opus-5-5/report.json.gz) | [Source runs](level_2/epistemic__claude-opus-5-5/provenance.json) |
| Epistemic | gpt-5-2025-08-07 | 0/15 | 0.0000 | 0.0000 | [Report](level_2/epistemic__gpt-5-2025-08-07/report.json.gz) | [Source runs](level_2/epistemic__gpt-5-2025-08-07/provenance.json) |
| Epistemic | gpt-5.6-sol | 7/15 | 0.6631 | 0.1351 | [Report](level_2/epistemic__gpt-5.6-sol/report.json.gz) | [Source runs](level_2/epistemic__gpt-5.6-sol/provenance.json) |
| Epistemic | gpt-6.1-sol | 15/15 | 1.0000 | 1.0000 | [Report](level_2/epistemic__gpt-6.1-sol/report.json.gz) | [Source runs](level_2/epistemic__gpt-6.1-sol/provenance.json) |
| OpenHands | kimi-k2-0905 | 0/15 | 0.0000 | 0.0000 | [Report](level_2/openhands__kimi-k2-0905/report.json.gz) | [Source runs](level_2/openhands__kimi-k2-0905/provenance.json) |
| OpenHands | kimi-k2.5 | 1/15 | 0.2241 | 0.0001 | [Report](level_2/openhands__kimi-k2.5/report.json.gz) | [Source runs](level_2/openhands__kimi-k2.5/provenance.json) |
| OpenHands | kimi-k3.1-pro | 0/15 | 0.0000 | 0.0000 | [Report](level_2/openhands__kimi-k3.1-pro/report.json.gz) | [Source runs](level_2/openhands__kimi-k3.1-pro/provenance.json) |
| ReAct | claude-opus-4-5-20251101 | 0/15 | 0.0000 | 0.0000 | [Report](level_2/react__claude-opus-4-5-20251101/report.json.gz) | [Source runs](level_2/react__claude-opus-4-5-20251101/provenance.json) |
| ReAct | claude-opus-4-7 | 1/15 | 0.2241 | 0.0001 | [Report](level_2/react__claude-opus-4-7/report.json.gz) | [Source runs](level_2/react__claude-opus-4-7/provenance.json) |
| ReAct | claude-opus-5-5 | 0/15 | 0.0000 | 0.0000 | [Report](level_2/react__claude-opus-5-5/report.json.gz) | [Source runs](level_2/react__claude-opus-5-5/provenance.json) |
| ReAct | gpt-5-2025-08-07 | 0/15 | 0.0000 | 0.0000 | [Report](level_2/react__gpt-5-2025-08-07/report.json.gz) | [Source runs](level_2/react__gpt-5-2025-08-07/provenance.json) |
| ReAct | gpt-5.6-sol | 4/15 | 0.5540 | 0.0260 | [Report](level_2/react__gpt-5.6-sol/report.json.gz) | [Source runs](level_2/react__gpt-5.6-sol/provenance.json) |
| ReAct | gpt-6.1-sol | 9/15 | 0.9706 | 0.1386 | [Report](level_2/react__gpt-6.1-sol/report.json.gz) | [Source runs](level_2/react__gpt-6.1-sol/provenance.json) |
| ReAct | kimi-k2-0905 | 0/15 | 0.0000 | 0.0000 | [Report](level_2/react__kimi-k2-0905/report.json.gz) | [Source runs](level_2/react__kimi-k2-0905/provenance.json) |
| ReAct | kimi-k2.5 | 2/15 | 0.3074 | 0.0034 | [Report](level_2/react__kimi-k2.5/report.json.gz) | [Source runs](level_2/react__kimi-k2.5/provenance.json) |
| ReAct | kimi-k3.1-pro | 0/15 | 0.0000 | 0.0000 | [Report](level_2/react__kimi-k3.1-pro/report.json.gz) | [Source runs](level_2/react__kimi-k3.1-pro/provenance.json) |

## Level 3

| Agent | Model | Passed | Pass@5 | Pass^5 | Report | Provenance |
|---|---|---:|---:|---:|---|---|
| AI Scientist | claude-opus-4-7 | 9/15 | 0.9706 | 0.1386 | [Report](level_3/ai-scientist__claude-opus-4-7/report.json.gz) | [Source runs](level_3/ai-scientist__claude-opus-4-7/provenance.json) |
| Claude Code | claude-opus-4-5-20251101 | 9/15 | 0.9706 | 0.1386 | [Report](level_3/claude-code__claude-opus-4-5-20251101/report.json.gz) | [Source runs](level_3/claude-code__claude-opus-4-5-20251101/provenance.json) |
| Claude Code | claude-opus-4-7 | 9/15 | 0.9482 | 0.3402 | [Report](level_3/claude-code__claude-opus-4-7/report.json.gz) | [Source runs](level_3/claude-code__claude-opus-4-7/provenance.json) |
| Claude Code | claude-opus-5-5 | 5/15 | 0.6373 | 0.0293 | [Report](level_3/claude-code__claude-opus-5-5/report.json.gz) | [Source runs](level_3/claude-code__claude-opus-5-5/provenance.json) |
| Codex | gpt-5-2025-08-07 | 8/15 | 0.9673 | 0.0553 | [Report](level_3/codex__gpt-5-2025-08-07/report.json.gz) | [Source runs](level_3/codex__gpt-5-2025-08-07/provenance.json) |
| Codex | gpt-5.6-sol | 13/15 | 0.9966 | 0.6926 | [Report](level_3/codex__gpt-5.6-sol/report.json.gz) | [Source runs](level_3/codex__gpt-5.6-sol/provenance.json) |
| Codex | gpt-6.1-sol | 15/15 | 1.0000 | 1.0000 | [Report](level_3/codex__gpt-6.1-sol/report.json.gz) | [Source runs](level_3/codex__gpt-6.1-sol/provenance.json) |
| Denario | claude-opus-4-7 | 6/15 | 0.7814 | 0.1094 | [Report](level_3/denario__claude-opus-4-7/report.json.gz) | [Source runs](level_3/denario__claude-opus-4-7/provenance.json) |
| Epistemic | claude-opus-4-5-20251101 | 9/15 | 0.9898 | 0.0778 | [Report](level_3/epistemic__claude-opus-4-5-20251101/report.json.gz) | [Source runs](level_3/epistemic__claude-opus-4-5-20251101/provenance.json) |
| Epistemic | claude-opus-4-7 | 8/15 | 0.6665 | 0.2185 | [Report](level_3/epistemic__claude-opus-4-7/report.json.gz) | [Source runs](level_3/epistemic__claude-opus-4-7/provenance.json) |
| Epistemic | claude-opus-5-5 | 0/15 | 0.0000 | 0.0000 | [Report](level_3/epistemic__claude-opus-5-5/report.json.gz) | [Source runs](level_3/epistemic__claude-opus-5-5/provenance.json) |
| Epistemic | gpt-5-2025-08-07 | 3/15 | 0.5315 | 0.0035 | [Report](level_3/epistemic__gpt-5-2025-08-07/report.json.gz) | [Source runs](level_3/epistemic__gpt-5-2025-08-07/provenance.json) |
| Epistemic | gpt-5.6-sol | 11/15 | 0.9740 | 0.4460 | [Report](level_3/epistemic__gpt-5.6-sol/report.json.gz) | [Source runs](level_3/epistemic__gpt-5.6-sol/provenance.json) |
| Epistemic | gpt-6.1-sol | 15/15 | 1.0000 | 1.0000 | [Report](level_3/epistemic__gpt-6.1-sol/report.json.gz) | [Source runs](level_3/epistemic__gpt-6.1-sol/provenance.json) |
| OpenHands | kimi-k2-0905 | 4/15 | 0.5540 | 0.0260 | [Report](level_3/openhands__kimi-k2-0905/report.json.gz) | [Source runs](level_3/openhands__kimi-k2-0905/provenance.json) |
| OpenHands | kimi-k2.5 | 4/15 | 0.5540 | 0.0260 | [Report](level_3/openhands__kimi-k2.5/report.json.gz) | [Source runs](level_3/openhands__kimi-k2.5/provenance.json) |
| OpenHands | kimi-k3.1-pro | 10/15 | 0.9739 | 0.2219 | [Report](level_3/openhands__kimi-k3.1-pro/report.json.gz) | [Source runs](level_3/openhands__kimi-k3.1-pro/provenance.json) |
| ReAct | claude-opus-4-5-20251101 | 14/15 | 0.9999 | 0.7759 | [Report](level_3/react__claude-opus-4-5-20251101/report.json.gz) | [Source runs](level_3/react__claude-opus-4-5-20251101/provenance.json) |
| ReAct | claude-opus-4-7 | 9/15 | 0.6666 | 0.4426 | [Report](level_3/react__claude-opus-4-7/report.json.gz) | [Source runs](level_3/react__claude-opus-4-7/provenance.json) |
| ReAct | claude-opus-5-5 | 2/15 | 0.3074 | 0.0034 | [Report](level_3/react__claude-opus-5-5/report.json.gz) | [Source runs](level_3/react__claude-opus-5-5/provenance.json) |
| ReAct | gpt-5-2025-08-07 | 9/15 | 0.8906 | 0.2186 | [Report](level_3/react__gpt-5-2025-08-07/report.json.gz) | [Source runs](level_3/react__gpt-5-2025-08-07/provenance.json) |
| ReAct | gpt-5.6-sol | 8/15 | 0.9673 | 0.0553 | [Report](level_3/react__gpt-5.6-sol/report.json.gz) | [Source runs](level_3/react__gpt-5.6-sol/provenance.json) |
| ReAct | gpt-6.1-sol | 15/15 | 1.0000 | 1.0000 | [Report](level_3/react__gpt-6.1-sol/report.json.gz) | [Source runs](level_3/react__gpt-6.1-sol/provenance.json) |
| ReAct | kimi-k2-0905 | 6/15 | 0.8614 | 0.0294 | [Report](level_3/react__kimi-k2-0905/report.json.gz) | [Source runs](level_3/react__kimi-k2-0905/provenance.json) |
| ReAct | kimi-k2.5 | 4/15 | 0.5540 | 0.0260 | [Report](level_3/react__kimi-k2.5/report.json.gz) | [Source runs](level_3/react__kimi-k2.5/provenance.json) |
| ReAct | kimi-k3.1-pro | 5/15 | 0.6373 | 0.0293 | [Report](level_3/react__kimi-k3.1-pro/report.json.gz) | [Source runs](level_3/react__kimi-k3.1-pro/provenance.json) |

## Trials passed by task

Each task column counts passes out of five trials. The level numbers
refer to the [Mini v2 task selection](../../../corral_mini/README.md#retrosynthesis).

| Agent | Model | `make_6_lvl2` | `make_9_lvl2` | `make_10_lvl2` | `make_6_lvl3` | `make_7_lvl3` | `make_8_lvl3` |
|---|---|---:|---:|---:|---:|---:|---:|
| AI Scientist | Claude Opus 4.7 | 0 | 0 | 0 | 2 | 4 | 3 |
| Claude Code | Claude Opus 4.5 | 0 | 0 | 0 | 2 | 4 | 3 |
| Claude Code | Claude Opus 4.7 | 0 | 0 | 1 | 2 | 5 | 2 |
| Claude Code | Claude Opus 5.5 | 0 | 2 | 3 | 0 | 2 | 3 |
| Codex | GPT-5 | 0 | 0 | 0 | 3 | 3 | 2 |
| Codex | GPT-5.6 Sol | 2 | 0 | 1 | 5 | 5 | 3 |
| Codex | GPT-6.1 Sol | 4 | 3 | 5 | 5 | 5 | 5 |
| Denario | Claude Opus 4.7 | 0 | 0 | 0 | 1 | 4 | 1 |
| Epistemic | Claude Opus 4.5 | 1 | 0 | 0 | 3 | 3 | 3 |
| Epistemic | Claude Opus 4.7 | 0 | 0 | 0 | 0 | 4 | 4 |
| Epistemic | Claude Opus 5.5 | 0 | 0 | 0 | 0 | 0 | 0 |
| Epistemic | GPT-5 | 0 | 0 | 0 | 1 | 2 | 0 |
| Epistemic | GPT-5.6 Sol | 3 | 0 | 4 | 2 | 5 | 4 |
| Epistemic | GPT-6.1 Sol | 5 | 5 | 5 | 5 | 5 | 5 |
| OpenHands | Kimi K2-0905 | 0 | 0 | 0 | 3 | 1 | 0 |
| OpenHands | Kimi K2.5 | 1 | 0 | 0 | 0 | 3 | 1 |
| OpenHands | Kimi K3.1 Pro | 0 | 0 | 0 | 4 | 4 | 2 |
| ReAct | Claude Opus 4.5 | 0 | 0 | 0 | 5 | 4 | 5 |
| ReAct | Claude Opus 4.7 | 1 | 0 | 0 | 0 | 5 | 4 |
| ReAct | Claude Opus 5.5 | 0 | 0 | 0 | 0 | 2 | 0 |
| ReAct | GPT-5 | 0 | 0 | 0 | 4 | 4 | 1 |
| ReAct | GPT-5.6 Sol | 1 | 0 | 3 | 3 | 3 | 2 |
| ReAct | GPT-6.1 Sol | 2 | 4 | 3 | 5 | 5 | 5 |
| ReAct | Kimi K2-0905 | 0 | 0 | 0 | 1 | 2 | 3 |
| ReAct | Kimi K2.5 | 2 | 0 | 0 | 0 | 3 | 1 |
| ReAct | Kimi K3.1 Pro | 0 | 0 | 0 | 2 | 3 | 0 |

## Run settings and outcomes

### ReAct, Claude Code, Codex and OpenHands

The December 14, 2026 batch ran at `a8922b08d1` with Docker guardrails
enabled, surrender disabled and evaluation awareness off. Each trial had
two CPUs, 6 GiB RAM, a 4,096 PID limit and two threads for BLAS and OpenMP.

| Agent | Limit per trial | Trials at the limit |
|---|---|---:|
| ReAct | 50 interactions | 107/240 |
| Claude Code | 50 turns | 33/90 |
| Codex | 50 model calls | 28/90 |
| OpenHands | 50 iterations | 37/60 |

Claude and GPT models used medium reasoning. Claude Code and Codex
used the default temperature. ReAct and OpenHands used temperature 1.
GPT-5 (`gpt-5-2025-08-07`) ran through OpenRouter. Kimi used zero data
retention with provider fallbacks disabled. Kimi K2.5 ran through Amazon
Bedrock in `us-east-2` and Kimi K3.1 Pro through Modal.

The provider rejected the prompts in seven ReAct GPT-5.6 Sol trials.
These count as failures. No trial had an evaluation error.

### Kimi K2-0905 reruns

On December 29–30, 2026, OpenHands and ReAct ran at `4772f61252` with
temperature 1 and surrender disabled. Local vLLM served
`moonshotai/Kimi-K2-Instruct-0905` in FP8 with a 262,144-token context
window. The run index uses the canonical Kimi model ID from
`build_index.py` for these local runs.

OpenHands reached the 50-iteration limit in 11 of 30 trials. One other
trial ended without an answer submission. ReAct reached the 50-interaction
limit in 14 of 30 trials. All 60 trials have scores.

### AI Scientist and Denario

The December 14–16, 2026 runs used Claude Opus 4.7 with medium reasoning
and a 100-call limit per trial.

- **AI Scientist** used four experiment workers and four LLM workers,
  with structured output disabled. Four trials exhausted the call budget.
- **Denario** used the corrected Python executor with database access and
  prompt caching. Of the 30 trials, 16 resumed from checkpoints and 14
  started fresh. Nineteen exhausted the call budget and one ended without
  a researcher response.

### Epistemic Agent

Each model ran five trials per task with detailed feedback and a 50-iteration
limit. The reports include the local traces. Anthropic’s content filter
stopped all 30 Claude Opus 5.5 trials.

## Provenance

Each report merges 15 single-trial runs and preserves their execution IDs
in the trial index. The December 14–16 runs used the
[merge script](../../../scripts/merge_trial_reports.py). The Kimi K2-0905
reruns used Corral to recompute metrics from the retained trials.
Langfuse tracing was disabled for these local runs, so their
`run-metadata.json` files mark links as unavailable.

The indexes count each trial once. The AI Scientist and Denario provenance
files identify the attempts kept after credit interruptions. Usage totals
include prior calls for resumed trials. Denario's `new_attempt_costs`
covers only the new calls.
