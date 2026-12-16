# Retrosynthesis reports for Corral Mini v2

On Retro v3, **AI Scientist passed 9/30 trials** and **Denario passed 6/30**
with Claude Opus 4.7. Codex with GPT-6.1 Sol passed **23/30**. Each agent
ran five trials per task. The two levels use different scoring rules.

[Run index](runs.csv) · [Trial index with Langfuse links](trials.csv)

The indexes cover 10 runs and 150 trials across Levels 2 and 3. Six runs (90 trials)
use Retro v3. The four [Epistemic Agent](#epistemic-agent) runs (60 trials) use
the earlier benchmark and are reported separately below.

## Retro v3 results

| Level | Agent | Model | Passed | Pass@5 | Pass^5 | Report | Provenance |
|---|---|---|---:|---:|---:|---|---|
| 2 | AI Scientist | claude-opus-4-7 | 0/15 | 0.0000 | 0.0000 | [Level 2 report](level_2/ai-scientist__claude-opus-4-7/report.json.gz) | [Source runs and recovery](level_2/ai-scientist__claude-opus-4-7/provenance.json) |
| 2 | Codex | gpt-6.1-sol | 8/15 | 0.6633 | 0.3593 | [Level 2 report](level_2/codex__gpt-6.1-sol/report.json.gz) | [Source runs and rescoring](level_2/codex__gpt-6.1-sol/provenance.json) |
| 2 | Denario | claude-opus-4-7 | 0/15 | 0.0000 | 0.0000 | [Level 2 report](level_2/denario__claude-opus-4-7/report.json.gz) | [Source runs and recovery](level_2/denario__claude-opus-4-7/provenance.json) |
| 3 | AI Scientist | claude-opus-4-7 | 9/15 | 0.9706 | 0.1386 | [Level 3 report](level_3/ai-scientist__claude-opus-4-7/report.json.gz) | [Source runs and recovery](level_3/ai-scientist__claude-opus-4-7/provenance.json) |
| 3 | Codex | gpt-6.1-sol | 15/15 | 1.0000 | 1.0000 | [Level 3 report](level_3/codex__gpt-6.1-sol/report.json.gz) | [Source runs](level_3/codex__gpt-6.1-sol/provenance.json) |
| 3 | Denario | claude-opus-4-7 | 6/15 | 0.7814 | 0.1094 | [Level 3 report](level_3/denario__claude-opus-4-7/report.json.gz) | [Source runs and recovery](level_3/denario__claude-opus-4-7/provenance.json) |

### Trials passed by task

| Level | Task | AI Scientist | Codex | Denario |
|---|---|---:|---:|---:|
| 2 | `make_6_lvl2` | 0/5 | 3/5 | 0/5 |
| 2 | `make_9_lvl2` | 0/5 | 0/5 | 0/5 |
| 2 | `make_10_lvl2` | 0/5 | 5/5 | 0/5 |
| 3 | `make_6_lvl3` | 2/5 | 5/5 | 1/5 |
| 3 | `make_7_lvl3` | 4/5 | 5/5 | 4/5 |
| 3 | `make_8_lvl3` | 3/5 | 5/5 | 1/5 |

## AI Scientist and Denario

The December 14–16, 2026 runs used Claude Opus 4.7 with medium reasoning
and a 100-call limit per trial. Both agents used the read-only Retro v3
catalog (`ghcr.io/lamalab-org/corral-retro-db:v3@sha256:41c53f20cb32d52941a38df4f192e9a2e8a431dea0799c2a9b3dbe65f462349f`).

- **AI Scientist** used four experiment workers and four LLM workers,
  with structured output disabled. Four trials exhausted the call budget.
- **Denario** used the corrected Python executor with database access and
  prompt caching. Of the 30 trials, 16 resumed from checkpoints and 14
  started fresh. Nineteen exhausted the call budget and one ended without
  a researcher response. The earlier cohort with missing database access
  is excluded.

The indexes include each trial once. The provenance files identify the
attempts kept after credit interruptions. Usage totals include prior calls
for resumed trials. Denario's `new_attempt_costs` covers only the new calls.

## Codex Level 2 rescoring

On 2026-12-13, all 11 submitted answers were rescored with
`retrosynthesis-prescribed-route-v4` against the read-only v3 catalog.
The scorer requires the complete reference molecular tree, including
stereochemistry, and accepts any catalog template that reproduces each
step. All five `make_10_lvl2` submissions used valid alternative templates.
Their scores changed from zero to one, bringing Level 2 from 3/15 to 8/15.

Four `make_9_lvl2` trials exhausted the 50-call budget without a submission
and remain failures. No evaluation errors occurred. The Level 3 scores
were verified with the original step and price limits and are unchanged.

## Codex settings and provenance

The Codex trials ran on 2026-12-13 at `918bdf8386` with the corrected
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

## Epistemic Agent

Each of the 60 detailed-feedback trials began with a Gemma graph whose nodes and
links cite transcript passages. Later reviews extended that graph with new messages.
Of the 1,850 extensions, 14 record Qwen as the annotation model. Submission
decisions used KnowLine. Each actor model ran five trials on each of three tasks
per level with a 50-iteration limit.

| Model | Level | Passed | Pass@5 | Pass^5 | Report |
|---|---:|---:|---:|---:|---|
| Claude Opus 4.5 | 2 | 0/15 | 0.0000 | 0.0000 | [Level 2 report](level_2/epistemic__claude-opus-4-5-20251101/report.json.gz) |
| Claude Opus 4.5 | 3 | 2/15 | 0.3074 | 0.0034 | [Level 3 report](level_3/epistemic__claude-opus-4-5-20251101/report.json.gz) |
| Claude Opus 4.7 | 2 | 0/15 | 0.0000 | 0.0000 | [Level 2 report](level_2/epistemic__claude-opus-4-7/report.json.gz) |
| Claude Opus 4.7 | 3 | 4/15 | 0.3332 | 0.1092 | [Level 3 report](level_3/epistemic__claude-opus-4-7/report.json.gz) |

The reports include the original outcomes for trials whose recovery was cancelled.
