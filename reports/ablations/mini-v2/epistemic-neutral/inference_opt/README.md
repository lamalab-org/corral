# Inference Opt Mini v2 Epistemic neutral feedback

Claude Opus 5.5 passed 16 of 30 trials, GPT-6.1 Sol passed 13 of 30 trials on the six Inference Opt tasks from the
[Mini v2 collection](../../../../inference_opt/mini-v2/README.md), with neutral epistemic feedback.

| Model | Level | Passed | Pass@5 | Pass^5 | Reviews | Neutral prompts | Held submissions | Report |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Claude Opus 5.5 | 1 | 13/15 | 0.9966 | 0.6926 | 176 | 0 | 0 | [Level 1 report](level_1/epistemic__claude-opus-5-5/report.json.gz) |
| Claude Opus 5.5 | 2 | 3/15 | 0.3299 | 0.0259 | 246 | 2 | 0 | [Level 2 report](level_2/epistemic__claude-opus-5-5/report.json.gz) |
| GPT-6.1 Sol | 1 | 13/15 | 0.9966 | 0.6926 | 319 | 0 | 0 | [Level 1 report](level_1/epistemic__gpt-6.1-sol/report.json.gz) |
| GPT-6.1 Sol | 2 | 0/15 | 0.0000 | 0.0000 | 390 | 0 | 0 | [Level 2 report](level_2/epistemic__gpt-6.1-sol/report.json.gz) |

With neutral feedback, a selected unconstructive Motif sends the actor only
"Are you sure this is the correct reasoning?", and a submission is never held.
The settings match the detailed-feedback run in the
[Mini v2 README](../../../../inference_opt/mini-v2/README.md) (Epistemic Agent section)
except `"epistemic_feedback": "neutral"`. Unlike the Wetlab neutral ablation,
explanations stayed on (the default), so Gemma-4-31B-it checked every selected Motif
before a neutral prompt was sent. The watcher flagged no refusal, empty response or
unusual stop reason in the final trials.

Technical reruns (2026-12-01): 61 GPT-6.1 Sol trials across both feedback arms first failed when the
OpenAI key was revoked at about 01:15 UTC ("Your API key has been invalidated", or "a terminal agent
run cannot record turns" for trials in flight), and two Claude Opus 5.5 inference_opt Level 2 trials
were stopped by Anthropic's content filter (`finish_reason='content_filter'`, after the agent's one
retry). All 63 were rerun with the same code, images and settings and completed without errors; the
failed attempts are kept outside the repository.

Langfuse sessions: `inference_opt-mini-v2-epistemic-neutral-l<L>-<model>`.

[Run index](runs.csv) · [Trial index](trials.csv)
