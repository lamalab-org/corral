# Stargazer Mini v2

The Epistemic Agent with Claude Opus 5.5 ran five trials per task on the
refreshed Mini v2 selection. [Stargazer selection PR #523](https://github.com/lamalab-org/corral/pull/523)

| Level | Tasks | Passed | Pass@5 | Pass^5 | Report |
|---|---|---:|---:|---:|---|
| 1 | `seed300025_diff1`, `seed611761_diff5`, `seed630238_diff4` | 15/15 | 1.0000 | 1.0000 | [Level 1 report](level_1/epistemic__claude-opus-5-5/report.json.gz) |
| 2 | `seed122_diff10`, `seed176_diff9`, `seed1_diff8` | 0/15 | 0.0000 | 0.0000 | [Level 2 report](level_2/epistemic__claude-opus-5-5/report.json.gz) |

The tool-calling backbone used medium reasoning, a 50-iteration budget, and
a 128,000-token output cap. Both levels shared one Docker schedule with up
to ten active trials. The watcher recorded zero refusals.

## GPT-6.1 Sol

GPT-6.1 Sol ran the same Level 1 and Level 2 tasks with the Epistemic Agent.
The Docker schedule used medium reasoning, a 128,000-token output cap, a
50-iteration budget per trial, and up to ten active trials. The watcher recorded
zero refusals.

| Level | Passed | Pass@5 | Pass^5 | Report |
|---|---:|---:|---:|---|
| 1 | 15/15 | 1.0000 | 1.0000 | [Level 1 report](level_1/epistemic__gpt-6.1-sol/report.json.gz) |
| 2 | 0/15 | 0.0000 | 0.0000 | [Level 2 report](level_2/epistemic__gpt-6.1-sol/report.json.gz) |

[Run index](runs.csv) · [Trial index](trials.csv)

## Epistemic Agent with neutral feedback

The [neutral-feedback ablation](../../ablations/mini-v2/epistemic-neutral/stargazer/README.md) includes GPT-6.1 Sol (15/30 passed) and Claude Opus 5.5 (14/30 passed). The collection README records refusal counts by model and level.
