# Wetlab Mini v2 Epistemic neutral feedback

GPT-6.1 Sol passed all 30 trials on the six Wetlab tasks from the
[Mini v2 collection](../../../../wetlab/mini-v2/README.md).

| Level | Passed | Pass@5 | Pass^5 | Report |
|---|---:|---:|---:|---|
| 2 | 15/15 | 1.0000 | 1.0000 | [Level 2 report](level_2/epistemic__gpt-6.1-sol/report.json.gz) |
| 3 | 15/15 | 1.0000 | 1.0000 | [Level 3 report](level_3/epistemic__gpt-6.1-sol/report.json.gz) |

The tool-calling backbone used the OpenAI Responses API with medium reasoning
and a 128,000-token output cap. Corral ran five trials per task in Docker,
with a 50-iteration limit per trial and up to ten concurrent trials.

KnowLine-31B-Gen1 on GPU 0 scored Motifs at a 0.5 cutoff, with tool output
trimmed to 6,000 characters. Selected unconstructive Motifs triggered the
neutral feedback prompt. The run recorded 454 annotations, 211 neutral
feedback prompts, and zero explanation calls. The watcher flagged zero of
484 actor responses.

The per-level reports preserve the source trial records and execution IDs.
All 30 Langfuse traces were verified.

[Run index](runs.csv) · [Trial index](trials.csv)
