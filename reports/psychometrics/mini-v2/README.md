# Psychometrics reports: corral-mini v2

36 runs (18 agent/model pairs × 2 levels), three tasks per level × five trials:
540 trials, 159 passes. 180 trials reuse revised full-task reports; 360 are new.
Layout follows [`../../README.md`](../../README.md).

[Run index](runs.csv) · [Trial index with Langfuse links](trials.csv)

## Tasks

| Level | Tasks |
|---|---|
| 1 | `psy_l1_t01_hsns_structure`, `psy_l1_t05_defensible_comparisons`, `psy_l1_t09_careless_responding` |
| 2 | `psy_l2_t01_group_comparability`, `psy_l2_t03_population_classification`, `psy_l2_t08_misfit_replication` |

## Results

Passes are out of 15 per level; Pass@5 uses the report estimator, averaged
over three tasks. Pass^5 is available in the run index.

| Model | Agent | L1 passes | L1 Pass@5 | L2 passes | L2 Pass@5 |
|---|---|---:|---:|---:|---:|
| claude-opus-5-5 | claude-code | 12 | 0.9965 | 8 | 0.8649 |
| claude-opus-5-5 | react | 8 | 0.8649 | 7 | 0.7815 |
| claude-opus-4-7 | claude-code | 7 | 0.6631 | 3 | 0.3299 |
| claude-opus-4-7 | react | 3 | 0.3299 | 2 | 0.3074 |
| claude-opus-4-5-20251101 | claude-code | 7 | 0.6407 | 0 | 0.0000 |
| claude-opus-4-5-20251101 | react | 7 | 0.6407 | 0 | 0.0000 |
| gpt-6.1-sol | codex | 14 | 0.9999 | 9 | 0.6666 |
| gpt-6.1-sol | react | 8 | 0.6633 | 7 | 0.6407 |
| gpt-5.6-sol | codex | 10 | 0.6667 | 5 | 0.3333 |
| gpt-5.6-sol | react | 9 | 0.6666 | 5 | 0.3333 |
| gpt-5-2025-08-07 | codex | 4 | 0.3332 | 0 | 0.0000 |
| gpt-5-2025-08-07 | react | 0 | 0.0000 | 0 | 0.0000 |
| kimi-k3.1-pro | openhands | 5 | 0.5573 | 4 | 0.3332 |
| kimi-k3.1-pro | react | 5 | 0.3333 | 3 | 0.3299 |
| kimi-k2.5 | openhands | 3 | 0.3299 | 0 | 0.0000 |
| kimi-k2.5 | react | 0 | 0.0000 | 0 | 0.0000 |
| kimi-k2-0905 | openhands | 4 | 0.3332 | 0 | 0.0000 |
| kimi-k2-0905 | react | 0 | 0.0000 | 0 | 0.0000 |

## Settings and provenance

50 iterations, reasoning medium (provider default for Kimi K2-0905), surrender
off, Docker 2 CPUs / 6 GiB / 4096 PIDs, two BLAS/OpenMP threads, verbose output
and Langfuse tracing. Kimi uses OpenRouter with 32768 max tokens and no
fallbacks: Novita for K2 models, Modal for the reused K3.1 Pro trials.
Kimi reasoning is set in the request body; OpenHands metadata retains its SDK default.

New trials ran at main `6773d5b1d`; reused trials ran at `e601ae03b`, with
identical Psychometrics tasks, datasets, and scoring code. Per-run provenance
retains source runs and execution IDs; aggregate subset metrics are recomputed.
The OpenHands image adds `libatomic1` and pins `agent-client-protocol==0.11.0`.
Thirty zero-token SDK import failures were excluded and replaced with distinct IDs.

## Errors and caveats

83 trials retain errors and score zero: 27 requests over 8 MB, 16 context
limits, 26 iteration limits, two missing submissions, two policy refusals,
five provider invalid-request errors, and five generic provider errors.
Large requests followed agents reading whole CSV files into context.

**Five ReAct/Kimi K2.5 L2 `psy_l2_t03_population_classification` trials remain
provisional:** the saved error is only “Provider returned error”; its cause
is unconfirmed. These are included as zero scores, with the original errors
preserved. No explicit credit/quota rejection appears in the saved trial records.

## Epistemic Agent (claude-opus-5-5, gpt-6.1-sol)

The Epistemic Agent (#502) ran three tasks per level with five trials per task and
model, with the default detailed epistemic feedback. Claude Opus 5.5 passed 16 of 30 trials, GPT-6.1 Sol passed 23 of 30 trials.

| Model | Level | Passed | Pass@5 | Pass^5 | Reviews | Feedback shown | Held submissions | Report |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Claude Opus 5.5 | 1 | 10/15 | 0.6667 | 0.6667 | 116 | 4 | 0 | [Level 1 report](level_1/epistemic__claude-opus-5-5/report.json.gz) |
| Claude Opus 5.5 | 2 | 6/15 | 0.5574 | 0.3334 | 81 | 2 | 0 | [Level 2 report](level_2/epistemic__claude-opus-5-5/report.json.gz) |
| GPT-6.1 Sol | 1 | 14/15 | 0.9999 | 0.7759 | 100 | 2 | 0 | [Level 1 report](level_1/epistemic__gpt-6.1-sol/report.json.gz) |
| GPT-6.1 Sol | 2 | 9/15 | 0.6666 | 0.4426 | 76 | 0 | 0 | [Level 2 report](level_2/epistemic__gpt-6.1-sol/report.json.gz) |

Reviews are motif annotations; feedback reached the actor only when a pattern was
selected and Gemma's explanation confirmed it, and no submission was held. The
watcher flagged no refusal, empty response or unusual stop reason in the final trials.
The [neutral-feedback ablation](../../ablations/mini-v2/epistemic-neutral/psychometrics/README.md)
used the same settings.

Technical reruns (2026-12-01): 61 GPT-6.1 Sol trials across both feedback arms first failed when the
OpenAI key was revoked at about 01:15 UTC ("Your API key has been invalidated", or "a terminal agent
run cannot record turns" for trials in flight), and two Claude Opus 5.5 inference_opt Level 2 trials
were stopped by Anthropic's content filter (`finish_reason='content_filter'`, after the agent's one
retry). All 63 were rerun with the same code, images and settings and completed without errors; the
failed attempts are kept outside the repository.

Settings: `--agent epistemic` (tool-calling backbone, #502), agent kwargs
`{"reasoning_effort": "medium", "max_tokens": 128000, "epistemic_feedback": "detailed"}`
(128,000 is both models' output limit), `--max-iterations 50`, surrender off,
verbose, evaluation notice off, env kwarg `repl_timeout_minutes: 15`. Docker sandbox (2 CPUs, 6 GB,
4096 PIDs; guardrails on, bridge network). Motif annotation with the defaults:
0.5 cutoff, tool output trimmed to 6,000 characters, KnowLine-31B-Gen1 decisions
on GPU 0, Gemma-4-31B-it explanations on GPU 5. The annotator ran in the trusted
controller and reached both servers through
`scripts/annotations/relay_docker_annotation.py`. Code: #502 at c13f82614 with
`main` merged locally (a234916b7; task code and the mini-v2 subset identical to
`main`), image `corral-psychometrics:epi-a234916b7` (`docker/benchmark.Dockerfile`,
Langfuse included). Run 2026-11-30/12-01, 10–15 trials at a time. Langfuse
sessions `psychometrics-mini-v2-epistemic-detailed-l<L>-<model>`. Single-trial runs merged
with `scripts/merge_trial_reports.py`.
