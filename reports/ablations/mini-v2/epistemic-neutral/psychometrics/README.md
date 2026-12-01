# Psychometrics Mini v2 Epistemic neutral feedback

Claude Opus 5.5 passed 17 of 30 trials on the six Psychometrics tasks from the
[Mini v2 collection](../../../../psychometrics/mini-v2/README.md), with neutral
epistemic feedback.

| Level | Passed | Pass@5 | Pass^5 | Reviews | Neutral prompts | Held submissions | Report |
|---|---:|---:|---:|---:|---:|---:|---|
| 1 | 12/15 | 0.9741 | 0.6701 | 103 | 2 | 0 | [Level 1 report](level_1/epistemic__claude-opus-5-5/report.json.gz) |
| 2 | 5/15 | 0.3333 | 0.3333 | 81 | 1 | 0 | [Level 2 report](level_2/epistemic__claude-opus-5-5/report.json.gz) |

With neutral feedback, a selected unconstructive Motif sends the actor only
"Are you sure this is the correct reasoning?", and a submission is never held.
The settings match the detailed-feedback run in the
[Mini v2 README](../../../../psychometrics/mini-v2/README.md) (Epistemic Agent
section) except `"epistemic_feedback": "neutral"`. Unlike the Wetlab neutral
ablation, explanations stayed on (the default), so Gemma-4-31B-it checked every
selected Motif before a neutral prompt was sent. The watcher flagged no trial.
GPT-6.1 Sol follows after the reruns of the trials that failed when its OpenAI
key was revoked on 2026-12-01.

Langfuse sessions: `psychometrics-mini-v2-epistemic-neutral-l<L>-claude-opus-5-5`.

[Run index](runs.csv) · [Trial index](trials.csv)
