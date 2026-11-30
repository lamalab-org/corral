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

[Run index](runs.csv) · [Trial index](trials.csv)
