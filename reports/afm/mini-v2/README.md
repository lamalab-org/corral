# AFM reports: corral-mini v2 — Claude, GPT, Kimi, AI Scientist and Denario

36 runs (nine models × native agent/ReAct × two levels), with three tasks per
level × five trials: **540 trials, 334 passes**. Claude contributes 145/180
passes, GPT 129/180 and Kimi 60/180. All 36 planned configurations are represented;
the generic provider failures described below remain provisional.
Two supplementary AI Scientist/Opus 5.5 runs add **30 trials, 29 passes**.
Two AI Scientist/Opus 4.7 runs add **30 trials, 8 passes** (4/15 per level).
Two Denario/Opus 4.7 runs add **30 trials, 10 passes**.
The complete collection contains **42 runs, 630 trials, 381 passes**. These
supplementary runs use a different iteration budget, described below.
Layout follows [`../../README.md`](../../README.md), matching the other mini-v2 collections.

[Run index](runs.csv) · [Trial index with derived Langfuse links](trials.csv)

## Tasks

| Level | Tasks | Origin |
|---|---|---|
| 1 | 1, 4, 10 | New mini-v2 runs |
| 2 | 5, 6, 10 | Eight reused mini-v1 runs and thirteen mini-v2 runs; the task IDs match |

## Results

Passes are out of 15 per level. Pass@5 is the saved report estimator averaged
across the three tasks; Pass^5 and token counts are available in the run index.

| Model | Agent | L1 passes | L1 Pass@5 | L2 passes | L2 Pass@5 |
|---|---|---:|---:|---:|---:|
| claude-opus-5-5 | claude-code | 9 | 0.6666 | 14 | 0.9999 |
| claude-opus-5-5 | react | 10 | 0.8907 | 13 | 0.9966 |
| claude-opus-4-7 | claude-code | 15 | 1.0000 | 7 | 0.7815 |
| claude-opus-4-7 | react | 15 | 1.0000 | 14 | 0.9999 |
| claude-opus-4-5-20251101 | claude-code | 14 | 0.9999 | 10 | 0.8907 |
| claude-opus-4-5-20251101 | react | 13 | 0.9966 | 11 | 0.9740 |
| gpt-6.1-sol | codex | 15 | 1.0000 | 15 | 1.0000 |
| gpt-6.1-sol | react | 15 | 1.0000 | 15 | 1.0000 |
| gpt-5.6-sol | codex | 15 | 1.0000 | 14 | 0.9999 |
| gpt-5.6-sol | react | 15 | 1.0000 | 14 | 0.9999 |
| gpt-5-2025-08-07 | codex | 4 | 0.5540 | 0 | 0.0000 |
| gpt-5-2025-08-07 | react | 3 | 0.3299 | 4 | 0.3332 |
| kimi-k3.1-pro | openhands | 15 | 1.0000 | 15 | 1.0000 |
| kimi-k3.1-pro | react | 15 | 1.0000 | 4 | 0.7556 |
| kimi-k2.5 | openhands | 0 | 0.0000 | 2 | 0.4482 |
| kimi-k2.5 | react | 1 | 0.2241 | 1 | 0.2241 |
| kimi-k2-0905 | openhands | 1 | 0.2241 | 1 | 0.2241 |
| kimi-k2-0905 | react | 1 | 0.2241 | 4 | 0.6148 |
| claude-opus-5-5 | ai-scientist (supplementary) | 15 | 1.0000 | 14 | 0.9999 |
| claude-opus-4-7 | ai-scientist (supplementary) | 4 | 0.5540 | 4 | 0.5540 |
| claude-opus-4-7 | denario (supplementary) | 6 | 0.9222 | 4 | 0.7556 |

## Settings and provenance

The original 36 configurations record 50 iterations, surrender off,
verbose reports, five trials per task, one parallel trial, and a local sandbox.
These are Windows Nanosurf AFM runs using direct Anthropic/OpenAI routes and
OpenRouter for Kimi (Modal for K3.1 Pro, Novita for K2.5/K2-0905, no fallbacks).
Claude/GPT request medium reasoning. K2.5 and ReAct/K3.1 Pro request medium in
the extra request body; OpenHands/K3.1 Pro uses top-level reasoning_effort.
K2-0905 leaves reasoning at the provider/SDK default. The OpenHands/K3.1 Pro
reports do not record an explicit max_tokens; other Kimi reports redact that
field as `[REDACTED]`, so its numeric value cannot be verified from metadata.

The supplementary AI Scientist runs use OpenRouter/Anthropic Opus 5.5 or
direct Anthropic Opus 4.7. Both use 100 iterations and the default config profile, with max_tool_calls=256,
max_actions_per_node=256, max_search_nodes=8 and max_validation_nodes=8.
They also record five trials per task, surrender off, verbose reports and a
local sandbox. Reasoning effort is unspecified; temperature is 1.0. The
Opus 5.5 max_tokens field is redacted, so its numeric cap cannot be verified.
The Opus 4.7 reports do not specify a max_tokens override. Their 22 unsuccessful
trials have no saved terminal or evaluation errors; the scoring causes have not
been independently audited.

Denario uses direct Anthropic Opus 4.7, 100 iterations (model requests),
five trials per task, surrender off, verbose reports, and a local sandbox.
Its agent options are empty; reasoning and temperature are unspecified.
Level 1 combines three separate five-trial runs for tasks 1, 4 and 10.
Aggregate metrics were recomputed with Corral; original trial objects, per-task
metrics, execution IDs and Langfuse sessions are preserved. The merged report
is not a resumable execution. Its provenance includes all three source hashes
and original metadata. Level 2 is one supplied run, imported unchanged.

**Local instrument access is an exception to the shared Docker benchmark setup:**
Docker CPU, memory and PID limits do not apply. Thread environment settings and
Langfuse export success cannot be established from the supplied report files.

Reports and launcher metadata were imported from the supplied
`corral-mini-result/data` (Claude, subsequently renamed `data_claude`),
`corral-mini-result/data_gpt`, `corral-mini-result/data_kimi`,
`corral-mini-result/data_aiscientist`, `corral-mini-result/data_aiscientist_4.7`
and `corral-mini-result/data_denario` folders. Reports use lossless gzip or XZ
compression. The Denario Level 1 report is the offline merge described above.
The Opus 5.5 Level 2 report includes the offline scoring correction below.
Per-run `provenance.json` records source folder names, SHA-256 hashes, original
subset versions and the target v2 manifest hash. Source Git commits were not
recorded in the supplied files and are left unknown.

The 120 reused Level 2 trials (all six Claude runs, GPT-6.1-Sol/Codex and
Kimi K3.1 Pro/OpenHands)
retain their original v1 launcher metadata and run IDs. Their task coverage
matches v2 exactly. Fifteen Denario Level 1 trials come from explicit-task
runs merged to match v2. Original execution IDs and sessions are preserved.

The index builder derives
Langfuse trace/session links using its configured host and project. These links
have **not been verified** against Langfuse; importing reports does not upload
traces. This GitHub update has not been uploaded to Hugging Face.

## Errors and caveats

The original collection has 34 terminal errors: 15 iteration limits, three context limits,
three missing submissions, one missing FinishAction, 11 generic provider errors and one insufficient-credit error.
Denario adds 15 terminal errors: five Windows charmap decoding errors, four
missing researcher_response_formatter results, four model-request budget
exhaustions, one unconfirmed final answer and one unsupported native restart.
All 49 terminal errors retain zero scores. The other 200 zero scores have no saved terminal error;
individual scoring outcomes have not been independently audited. GPT-5/Codex
Level 2 has zero passes out of 15 without saved terminal errors.

**Eleven Kimi K3.1 Pro/ReAct Level 2 trials remain provisional:** their stored
terminal message is only `Provider returned error`. Operator logs from this
configuration showed Modal shared-pool rate limiting, but the report does not
establish the cause of each failed trial. These are published unchanged for
transparency, not classified as confirmed model-performance failures.

**One AI Scientist Level 2 trial remains provisional:** task 6, trial index 4
in `afm-mini-v2-opus55-aiscientist-openrouter-l2-004` failed because the
request exceeded available OpenRouter credits given in-flight requests.
Its original zero score and error are preserved; it needs an infrastructure
rerun before treating it as a model-performance result.

## Validation

Verified source hashes and decompressed byte equality, 630 unique execution IDs,
three exact v2 task IDs per run, five trials per task, and index reconstruction
using the repository's report checker. Full AFM reports remain unchanged.

```bash
python reports/build_index.py reports/afm/mini-v2
python reports/check_reports.py
python reports/find_infra_failures.py afm --mini-v2
```

## Offline scoring correction (2026-12-10)

Opus 5.5 AI Scientist Level 2 Task 5, trial indices 2, 3 and 4 were rescored from 0 to 1
after allowing optional answer fields. All remaining checks passed on the nine
supplied original NID files. The original answer and execution ID are preserved.
See the run’s rescoring-provenance.json for artifact and scorer hashes. This updates local report
scores, not existing Langfuse traces. Earlier no-rescoring statements describe
the original import; this is an explicitly documented subsequent correction.
