# Spectra elucidation Mini v2 Epistemic neutral feedback

GPT-6.1 Sol passed 29 of 30 trials and Claude Opus 5.5 passed 16 of 30 on the six tasks in the
[Mini v2 collection](../../../../spectra_elucidation/mini-v2/README.md).
The GPT-6.1 Sol run used the task code and selection from `origin/main` at
`42c676457`. The Claude Opus 5.5 run used `528bd0259`.

| Model | Level | Passed | Pass@5 | Pass^5 | Report |
|---|---:|---:|---:|---:|---|
| GPT-6.1 Sol | 1 | 15/15 | 1.0000 | 1.0000 | [Level 1 report](level_1/epistemic__gpt-6.1-sol/report.json.gz) |
| GPT-6.1 Sol | 2 | 14/15 | 0.9999 | 0.7759 | [Level 2 report](level_2/epistemic__gpt-6.1-sol/report.json.gz) |
| Claude Opus 5.5 | 1 | 8/15 | 0.6633 | 0.3593 | [Level 1 report](level_1/epistemic__claude-opus-5-5/report.json.gz) |
| Claude Opus 5.5 | 2 | 8/15 | 0.6665 | 0.2185 | [Level 2 report](level_2/epistemic__claude-opus-5-5/report.json.gz) |

The tool-calling backbone used the OpenAI Responses API for GPT-6.1 Sol
and the Anthropic Messages API for Claude Opus 5.5. Both used medium
reasoning and a 128,000-token output cap. Corral ran five trials per task
in Docker with a 50-iteration cap and up to ten concurrent trials.

KnowLine-31B-Gen1 scored Motifs on GPU 0 at a 0.5 cutoff, with tool outputs
trimmed to 6,000 characters. Gemma-4-31B-it on GPU 5 verified selected
findings in 91 of 200 GPT-6.1 Sol reviews
and 26 of 76 Claude Opus 5.5 reviews.

The dataset lookup and local xTB IR service passed Docker preflight.

## Refusals

| Model | Level | Provider refusal responses | Trials with a refusal | Trials ending on refusal |
|---|---:|---:|---:|---:|
| GPT-6.1 Sol | 1 | 0 | 0 | 0 |
| GPT-6.1 Sol | 2 | 0 | 0 | 0 |
| Claude Opus 5.5 | 1 | 14 | 7 | 7 |
| Claude Opus 5.5 | 2 | 15 | 6 | 6 |

The watcher flagged zero GPT-6.1 Sol responses. It recorded 29 Anthropic refusal responses across 13 Claude Opus 5.5 trials.
The 13 trials that ended on a refusal scored zero and count in the results above.
Refusal counts include default retries that also returned a refusal. Provenance records the affected execution IDs, actor calls, and stop reasons.

All 60 Langfuse traces were verified.

[Run index](runs.csv) · [Trial index](trials.csv)

[GPT-6.1 Sol Level 1 provenance](level_1/epistemic__gpt-6.1-sol/provenance.json) · [GPT-6.1 Sol Level 2 provenance](level_2/epistemic__gpt-6.1-sol/provenance.json)

[Claude Opus 5.5 Level 1 provenance](level_1/epistemic__claude-opus-5-5/provenance.json) · [Claude Opus 5.5 Level 2 provenance](level_2/epistemic__claude-opus-5-5/provenance.json)
