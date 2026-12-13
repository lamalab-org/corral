# Retrosynthesis reports for Corral Mini v2

Codex with GPT-6.1 Sol passed **23 of 30 trials** on Retro v3. Each task
had five independent trials. The two levels use different scoring rules.

[Run index](runs.csv) · [Trial index with Langfuse links](trials.csv)

| Level | Agent | Model | Passed | Pass@5 | Pass^5 | Report | Provenance |
|---|---|---|---:|---:|---:|---|---|
| 2 | codex | gpt-6.1-sol | 8/15 | 0.6633 | 0.3593 | [Level 2 report](level_2/codex__gpt-6.1-sol/report.json.gz) | [Source runs and rescoring](level_2/codex__gpt-6.1-sol/provenance.json) |
| 3 | codex | gpt-6.1-sol | 15/15 | 1.0000 | 1.0000 | [Level 3 report](level_3/codex__gpt-6.1-sol/report.json.gz) | [Source runs](level_3/codex__gpt-6.1-sol/provenance.json) |

## Task results

| Level | Task | Passed | Execution errors |
|---|---|---:|---:|
| 2 | `make_6_lvl2` | 3/5 | 0 |
| 2 | `make_9_lvl2` | 0/5 | 4 |
| 2 | `make_10_lvl2` | 5/5 | 0 |
| 3 | `make_6_lvl3` | 5/5 | 0 |
| 3 | `make_7_lvl3` | 5/5 | 0 |
| 3 | `make_8_lvl3` | 5/5 | 0 |

## Level 2 rescoring

On 2026-12-13, all 11 submitted answers were rescored with
`retrosynthesis-prescribed-route-v4` against the read-only v3 catalog.
The scorer requires the complete reference molecular tree, including
stereochemistry, and accepts any catalog template that reproduces each
step. All five `make_10_lvl2` submissions used valid alternative templates.
Their scores changed from zero to one, bringing Level 2 from 3/15 to 8/15.

Four `make_9_lvl2` trials exhausted the 50-call budget without a submission
and remain failures. No evaluation errors occurred. The Level 3 scores
were verified with the original step and price limits and are unchanged.

## Run settings and provenance

The original trials ran on 2026-12-13 at `918bdf8386` with the corrected
[Mini v2 task selection](../../../corral_mini/README.md#retrosynthesis).
Codex used medium reasoning, the default temperature, 50 model calls per
trial and surrender off. Docker guardrails were on and the evaluation
notice was off. Each trial had two CPUs, 6 GiB RAM, a 4,096 PID limit, no
GPU and two threads for BLAS and OpenMP. Catalog queries used the
`retro_reader` account on the `corral-retro` network.

Each level merges 15 single-trial runs using
[`merge_trial_reports.py`](../../../scripts/merge_trial_reports.py).
The reports redact credentials from tool outputs and messages. The
original submissions, execution IDs, token usage and Langfuse trace links
are preserved. The Level 2 provenance records the original report hash
and the five trials whose scores changed.
