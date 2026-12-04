# Wetlab Mini v2 Epistemic neutral feedback

GPT-6.1 Sol passed 29 of 30 trials and Claude Opus 5.5 passed 25 of 30
on the six Wetlab tasks from the
[Mini v2 collection](../../../../wetlab/mini-v2/README.md).

| Model | Level | Passed | Pass@5 | Pass^5 | Report |
|---|---|---:|---:|---:|---|
| GPT-6.1 Sol | 2 | 14/15 | 0.9999 | 0.7759 | [Level 2 report](level_2/epistemic__gpt-6.1-sol/report.json.gz) |
| GPT-6.1 Sol | 3 | 15/15 | 1.0000 | 1.0000 | [Level 3 report](level_3/epistemic__gpt-6.1-sol/report.json.gz) |
| Claude Opus 5.5 | 2 | 13/15 | 0.9966 | 0.6926 | [Level 2 report](level_2/epistemic__claude-opus-5-5/report.json.gz) |
| Claude Opus 5.5 | 3 | 12/15 | 0.9997 | 0.3277 | [Level 3 report](level_3/epistemic__claude-opus-5-5/report.json.gz) |

The tool-calling backbone used the OpenAI Responses API for GPT-6.1 Sol and
the Anthropic Messages API for Claude Opus 5.5. Both used medium reasoning
and a 128,000-token output cap. Corral ran five trials per task in Docker,
with a 50-iteration limit per trial and up to ten concurrent trials.

KnowLine-31B-Gen1 scored Motifs at a 0.5 cutoff, with tool output
trimmed to 6,000 characters. Gemma-4-31B-it on GPU 5 verified selected
findings before they could trigger the generic neutral prompt.
The December 3 GPT-6.1 Sol rerun used KnowLine on GPU 2 and recorded 470
reviews, 234 Gemma verification calls, three neutral prompts, and zero
submission holds. All three prompts addressed `evidence_non_uptake` in
Level 3. The rerun supersedes the earlier classifier-only GPT-6.1 Sol run,
which passed 30 of 30 trials and sent 211 prompts in 454 reviews.
For Claude Opus 5.5, KnowLine ran on GPU 0 and Gemma reviewed selected
findings in 147 of 442 Motif reviews.

## Refusals

Claude Opus 5.5 received provider refusals on only one trial per level.
At Level 2 it was trial 5 of `qualysis_lvl2_01`. At Level 3 it was trial 3
of `qualysis_lvl3_09`. On each trial, the original response and the default
retry both returned a refusal. Both trials failed and count in the totals
above. The watcher flagged zero of the 500 GPT-6.1 Sol actor responses.
The GPT-6.1 Sol trial that scored zero was the first trial of
`qualysis_lvl2_01`. It submitted without a runtime or evaluation error.

The per-level reports preserve the source trial records and execution IDs.
All 60 Langfuse traces were verified.

[Run index](runs.csv) · [Trial index](trials.csv)
