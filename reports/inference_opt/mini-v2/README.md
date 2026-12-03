# Inference optimization reports: corral-mini v2

All 36 runs (18 agent/model pairs × levels 1 and 2), k = 5, 540 trials:
12 Claude, 12 OpenAI and 12 Kimi runs. These replace the corral-mini v1
batch-1 reports.
Layout, names and index columns follow [`../../README.md`](../../README.md). The
October full-benchmark runs are in [`../`](..).

[Run index](runs.csv) · [Trial index with Langfuse links](trials.csv)

## Level 1 task change

corral-mini v2 first picked `math_number_theory_a` on level 1. Its student
model, `qwen/qwen-2.5-7b-instruct@phala`, is no longer served by any OpenRouter
provider (see Caveats), so the v2 subset was corrected to pick
`math_number_theory_b` (`corral_mini/README.md`, Corrections). Run IDs are
`inference_opt-mini-v2-l<level>-<agent>-<model>`.

## Tasks

| Level | Task | Student → reference |
|---|---|---|
| 1 | `math_counting_probability_b` | llama-3.1-8b → llama-3.1-70b |
| 1 | `math_geometry_d` | ministral-3b-2512 → ministral-14b-2512 |
| 1 | `math_number_theory_b` (replaces `math_number_theory_a`) | llama-3.1-8b → llama-3.1-70b |
| 2 | `gsm_p1_c`, `gsm_symbolic_c` | llama-3.2-3b → llama-3.1-70b |
| 2 | `gsm_p2_b` | llama-3.1-8b → llama-3.1-70b |

Level 2 `gsm_p1_c` is also in corral-mini v1. Its 10 batch-1 OpenAI trials
come from the v1 runs, with the same task code, and are in the Codex and
ReAct gpt-6.1-sol level 2 runs. Its 10 batch-1 Kimi trials from v1 are in
the kimi-k3.1-pro level 2 runs.

## Results

Passes are out of 15 per level (3 tasks × 5).

| Batch | Agent | Model | L1 passes | L1 pass@5 | L1 pass^5 | L2 passes | L2 pass@5 | L2 pass^5 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 1 | openhands | kimi-k3.1-pro | 3 | 0.67 | 0.00 | 0 | 0.00 | 0.00 |
| 1 | react | kimi-k3.1-pro | 3 | 0.33 | 0.03 | 0 | 0.00 | 0.00 |
| 1 | claude-code | claude-opus-5-5 | 15 | 1.00 | 1.00 | 7 | 0.86 | 0.11 |
| 1 | react | claude-opus-5-5 | 13 | 1.00 | 0.55 | 4 | 0.61 | 0.01 |
| 1 | codex | gpt-6.1-sol | 1 | 0.22 | 0.00 | 0 | 0.00 | 0.00 |
| 1 | react | gpt-6.1-sol | 11 | 0.97 | 0.45 | 0 | 0.00 | 0.00 |
| 2 | openhands | kimi-k2.5 | 0 | 0.00 | 0.00 | 0 | 0.00 | 0.00 |
| 2 | react | kimi-k2.5 | 0 | 0.00 | 0.00 | 0 | 0.00 | 0.00 |
| 2 | claude-code | claude-opus-4-7 | 6 | 0.56 | 0.33 | 0 | 0.00 | 0.00 |
| 2 | react | claude-opus-4-7 | 5 | 0.64 | 0.03 | 0 | 0.00 | 0.00 |
| 2 | codex | gpt-5.6-sol | 4 | 0.55 | 0.03 | 0 | 0.00 | 0.00 |
| 2 | react | gpt-5.6-sol | 4 | 0.55 | 0.03 | 0 | 0.00 | 0.00 |
| 3 | openhands | kimi-k2-0905 | 0 | 0.00 | 0.00 | 0 | 0.00 | 0.00 |
| 3 | react | kimi-k2-0905 | 0 | 0.00 | 0.00 | 0 | 0.00 | 0.00 |
| 3 | claude-code | claude-opus-4-5-20251101 | 5 | 0.64 | 0.03 | 0 | 0.00 | 0.00 |
| 3 | react | claude-opus-4-5-20251101 | 1 | 0.22 | 0.00 | 0 | 0.00 | 0.00 |
| 3 | codex | gpt-5-2025-08-07 | 0 | 0.00 | 0.00 | 0 | 0.00 | 0.00 |
| 3 | react | gpt-5-2025-08-07 | 0 | 0.00 | 0.00 | 0 | 0.00 | 0.00 |

82 of 540 trials pass. Passes per task:

| Level | Task | Passes |
|---|---|---:|
| 1 | `math_counting_probability_b` | 19/90 |
| 1 | `math_geometry_d` | 34/90 |
| 1 | `math_number_theory_b` | 18/90 |
| 2 | `gsm_p1_c` | 4/90 |
| 2 | `gsm_p2_b` | 1/90 |
| 2 | `gsm_symbolic_c` | 6/90 |

On level 2, only claude-opus-5-5 passes any trial: 7 with Claude Code and 4
with ReAct. Kimi passes 6 of 180 trials, all with kimi-k3.1-pro on level 1
(3 with OpenHands, 3 with ReAct; 4 of them on `math_geometry_d`); kimi-k2.5
and kimi-k2-0905 pass none. 72 of the 180 Kimi trials used up the 50-step
budget (OpenHands kimi-k2-0905: 26 of 30). On level 2, no Kimi policy reached
the reference model's template consistency.

115 trials end with an error. They are kept as failures (score 0), because
each one is the agent's own outcome and not an infrastructure fault:

| Cause | Trials |
|---|---:|
| Used the 50-call or 50-step budget: OpenHands 45 (kimi-k2-0905 26, kimi-k2.5 14, kimi-k3.1-pro 5), Codex 33 (gpt-6.1-sol 24, gpt-5.6-sol 9), ReAct 29 (kimi-k3.1-pro 12, kimi-k2-0905 9, kimi-k2.5 6, claude-opus-4-5 1, gpt-5 1), Claude Code 2 | 109 |
| ReAct gpt-5.6-sol on `math_geometry_d`: input over OpenAI's 922k-token limit | 3 |
| ReAct kimi-k2.5 on `gsm_p2_b` (k1): prompt over the 262,144-token context | 1 |
| ReAct gpt-5.6-sol: prompt flagged by OpenAI's usage policy | 1 |
| ReAct kimi-k2-0905 on `gsm_p2_b` (k1): Novita returned "Invalid request: model rejected the request" | 1 |

## Settings

k = 5, 50 iterations, reasoning effort `medium`, surrender off, `--verbose`,
Docker sandbox with 2 CPUs, 6 GB and a 4096 PID limit per trial,
`OPENBLAS_NUM_THREADS`/`OMP_NUM_THREADS`/`MKL_NUM_THREADS` = 2, Langfuse on.
Students were called through OpenRouter, each pinned to the provider in the
task JSON with fallbacks off. Codex enforced the 50-call budget (#465).

Corral at `origin/main` `2ef35fb3c` (corral-mini v2, #479); the reused v1
trials ran at `3cef47eac`, with the same `tasks/inference_opt` code. Sandbox
images were built from `docker/benchmark.Dockerfile` with
`CORRAL_TASK=inference_opt` and pip dependencies pinned to the v1 images'
versions (`PIP_CONSTRAINT`). Unpinned, Playwright 1.65 needs `libatomic.so.1`
and agent-client-protocol 1.0 breaks OpenHands. The images are
`corral-inference_opt:mini-v2` (OpenHands, ReAct), `:mini-v2-claude` and
`:mini-v2-codex`. Claude Code trials started after 2026-11-11 22:45 waited up
to 5 min for the CLI to start (`CLAUDE_CODE_STREAM_CLOSE_TIMEOUT=300000`; the
default is 60 s).

**Kimi.** Kimi models ran through OpenRouter pinned to one provider without
fallbacks: Novita for kimi-k2.5 and kimi-k2-0905 (no reasoning effort for
kimi-k2-0905) and Modal for kimi-k3.1-pro, with `max_tokens` 32768, as in
the corral MD runs. The Kimi trials ran on 2026-11-16 and 17 (the 10 reused
v1 kimi-k3.1-pro trials on 2026-11-08) at `origin/main` `5e1984dc2`
(`tasks/inference_opt` is unchanged since `2ef35fb3c`; `src/` differs only in
AI Scientist branch checkpoints and the `--verbose` default). OpenHands
trials started after 2026-11-16 14:35 UTC ran with a local patch to
`src/corral/agents/openhands.py` that adds litellm `APIError`s with a 5xx
status to the OpenHands SDK's retried exceptions (litellm raises a plain
`APIError`, which the SDK does not retry, for an OpenRouter HTTP 500, so one
transient provider error ended the trial; ReAct already retries these). The
patch only changes whether a 5xx is retried; the image is
`corral-inference_opt:mini-v2` with the patched file
(`:mini-v2-pre-retry` is the unpatched one).

Each trial ran as its own `corral bench --trials 1` run. The reports are
merged with `scripts/merge_trial_reports.py`: metrics are recomputed, messages
and tool calls are rebuilt from each trial's final state, and the source runs
are listed in `provenance.json`.

**Langfuse.** These runs do not use #472's shared sessions: each trial is its
own session, named by its single-trial run ID
(`<agent>__<model>__L<level>__<task>__k<k>`). Use the trial links in
`trials.csv`; the run-level `langfuse_session_url` in `runs.csv` has no
traces. All 450 traces were found (`build_index.py --verify`). Traces of
trials that finished before about 2026-11-11 21:10 have no `benchmark_score`
(the host venv lacked `langfuse`); the scores are in the reports.

## Caveats

- **`math_number_theory_a` replaced.** Its student,
  `qwen/qwen-2.5-7b-instruct@phala`, is no longer served by any OpenRouter
  provider ("404 … no provider serves this model anymore"). It still worked
  for the v1 runs (2026-11-07/08). In the 45 v2 trials of this task, 54 of 69
  dry runs and final evaluations failed with the 404; 27 trials scored 0
  without a single student answer and 18 have no score. None of them measure
  the agent, so they are not in the reports. The corrected v2 selection
  leaves out the four tasks that use this student (`math_number_theory_a`,
  `math_geometry_a`, `math_counting_probability_a`, `gsm_p2_a`) and picks
  `math_number_theory_b`: Spearman 1.00 against the reduced level, $605 for
  7 agents × 5, against $619 for the first set.
- **Reruns.** 73 merged trials are reruns (29 Claude and OpenAI, 44 Kimi);
  the reports hold the reruns only. Some trials were rerun more than once, so
  the causes below add up to more than 73:
  - 9 after OpenRouter refused student calls for lack of credit (one of these
    refusals was transient);
  - 13 after OpenAI refused calls for lack of credit;
  - 5 Claude Code claude-opus-4-5 trials that failed at start with "Control
    request timeout: initialize" when 20 trials started at once on a loaded
    host;
  - 4 Codex trials that hung after an OpenAI "no credits remaining"
    disconnect;
  - 8 Kimi OpenHands trials (9 attempts) that ended on an OpenRouter HTTP
    500 before the retry patch (Settings);
  - 33 Kimi trials cut off when the OpenRouter balance ran out or its
    in-flight credit limit refused a call (402);
  - 1 Kimi trial (ReAct kimi-k2.5 `gsm_p1_c` k5) whose final run hit the
    one-hour limit because its container was paused (below);
  - 2 ReAct kimi-k3.1-pro level 1 trials that ended in the same second on
    "Provider returned error" from Modal (2026-11-17 15:22 UTC).
- **Level 2 final-run timeouts.** 9 Claude trials on `gsm_p1_c` and
  `gsm_symbolic_c` and 1 ReAct kimi-k2.5 trial on `gsm_p1_c` score 0 because their final run hit the one-hour run limit
  (`run_time_limit_s`) before recording any answer. The two trials checked
  used 7–10 samples per question, with at most 8 requests in flight to
  Llama 3.2 3B; in one of them, a 150-question experiment with the same
  sampling took about 50 minutes. The limit is documented in the task, so the
  trials are kept, but whether a final run finishes depends on how fast the
  provider is at the time.
- **Paused Kimi trials.** On 2026-11-16, 10 Kimi trials were paused
  (`docker pause`) for about 2.5 hours while OpenRouter was out of credit,
  then resumed. One of them timed out its final run and was rerun (above);
  the other 9 are in these reports, and their durations include the pause.
- **Machine load.** Runs shared the machine with other environments' pools,
  so wall-clock durations are not comparable with other runs.
- **Comparison with the October runs.** The October runs in [`../`](..)
  cover all tasks per level; compare per task only.

## AI Scientist (claude-opus-4-7)

`ai-scientist__claude-opus-4-7` in each level folder (k = 5, 30 trials).

| Level | Task | Passes (of 5) |
|---|---|---:|
| 1 | `math_counting_probability_b` | 0 |
| 1 | `math_geometry_d` | 4 |
| 1 | `math_number_theory_b` | 0 |
| 2 | `gsm_p1_c` | 0 |
| 2 | `gsm_p2_b` | 0 |
| 2 | `gsm_symbolic_c` | 0 |

4 of 30 trials pass (level 1: 4/15, level 2: 0/15). No trial had an error,
and no trial state records a refused reply. All 30 submitted a policy; none
reached the 100-call budget (41–62 LLM calls per trial). 6 level 2 trials
(`gsm_p1_c` and `gsm_symbolic_c`, k2–k4) score 0 because their final run hit
the one-hour run limit before recording any answer (see "Level 2 final-run
timeouts" above); their policies used 8–12 samples per question, and their
150-question experiments used 900–1,800 student calls.

Settings: `--max-iterations 100` (the AI Scientist's LLM-call budget), agent
kwargs `{"config_profile": "default", "config": {"max_tool_calls": 256,
"max_actions_per_node": 256, "max_search_nodes": 8, "max_validation_nodes": 8,
"final_actions": [{"name": "submit_policy", "arguments": {"policy_path":
"policy"}}]}, "reasoning_effort": "medium"}`, surrender off, Docker sandbox
(2 CPUs, 6 GB, 4096 PIDs; guardrails on, evaluation notice off), image built
from `main` 9269652a4 with the mini-v2 package pins. `final_actions` submits
the promoted policy on the main session, which is what the scorer reads; the
full inference_opt AI Scientist runs set the same action. Students served by
OpenRouter. Run 2026-11-25, 10 trials at a time. These runs did not include
the refusal-retry change used for the other environments' AI Scientist runs.
Single-trial runs merged with `scripts/merge_trial_reports.py`.

A first attempt at the 6 k1 trials without `final_actions` (all 6 scored 0,
"no policy was submitted with submit_policy") is not included; the k1 trials
here are the rerun. Their Langfuse sessions hold both attempts; `trials.csv`
gives each kept trial's trace ID.

## Denario (claude-opus-4-7)

`denario__claude-opus-4-7` in each level folder (k = 5, 30 trials). The reports
are `report.json.xz`, as for the other Denario reports.

| Level | Task | Passes (of 5) |
|---|---|---:|
| 1 | `math_counting_probability_b` | 0 |
| 1 | `math_geometry_d` | 1 |
| 1 | `math_number_theory_b` | 0 |
| 2 | `gsm_p1_c` | 0 |
| 2 | `gsm_p2_b` | 0 |
| 2 | `gsm_symbolic_c` | 0 |

1 of 30 trials passes (level 1: 1/15, level 2: 0/15). 27 trials ended at the
100-request limit before Denario's final submission step: 9 of them had already
called `submit_policy` but not `submit_answer`, and 18 never reached submission.
3 trials submitted: the pass, and two policies scored 0 below the threshold
(`math_number_theory_b` accuracy 17% against 40%; `gsm_p1_c` template
consistency 37% against 53%). No final run hit the one-hour limit, and there
were no infrastructure failures.

Settings as in the other corral-mini v2 Denario runs: `--agent denario --model
anthropic/claude-opus-4-7`, agent kwargs `{"reasoning_effort": "medium"}`,
`--max-iterations 100` (Denario's model-request budget, including planning and
review), surrender off, Docker sandbox (2 CPUs, 6 GB, 4096 PIDs; guardrails on,
evaluation notice off), worker-response limit 256 MiB, `OPENROUTER_API_KEY`
passed to the sandbox for the students. Code: `main` 6cb3563bb, which differs
from the other Denario environments' code (2bd3114b5) only by #522: Denario's
code executor now creates the parent directories of a block's `# filename:`
target. Without it, the first L1 smoke trial crashed when the agent wrote
`policy/policy.py`; both pre-#522 smoke trials were set aside. Image
`corral-inference_opt:denario-6cb3563bb` (`docker/benchmark.Dockerfile`,
`CORRAL_EXTRAS=denario`). Run 2026-11-29/30, three trials per level at a time.
Single-trial runs merged with `scripts/merge_trial_reports.py`.

## Epistemic Agent (claude-opus-5-5, gpt-6.1-sol)

The Epistemic Agent (#502) ran three tasks per level with five trials per task and
model, with the default detailed epistemic feedback. Claude Opus 5.5 passed 12 of 30 trials, GPT-6.1 Sol passed 12 of 30 trials.

| Model | Level | Passed | Pass@5 | Pass^5 | Reviews | Feedback shown | Held submissions | Report |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Claude Opus 5.5 | 1 | 12/15 | 0.9997 | 0.3277 | 170 | 2 | 0 | [Level 1 report](level_1/epistemic__claude-opus-5-5/report.json.gz) |
| Claude Opus 5.5 | 2 | 0/15 | 0.0000 | 0.0000 | 239 | 2 | 0 | [Level 2 report](level_2/epistemic__claude-opus-5-5/report.json.gz) |
| GPT-6.1 Sol | 1 | 12/15 | 0.9965 | 0.4685 | 311 | 0 | 0 | [Level 1 report](level_1/epistemic__gpt-6.1-sol/report.json.gz) |
| GPT-6.1 Sol | 2 | 0/15 | 0.0000 | 0.0000 | 353 | 0 | 0 | [Level 2 report](level_2/epistemic__gpt-6.1-sol/report.json.gz) |

Reviews are motif annotations; feedback reached the actor only when a pattern was
selected and Gemma's explanation confirmed it, and no submission was held. The
watcher flagged no refusal, empty response or unusual stop reason in the final trials.
The [neutral-feedback ablation](../../ablations/mini-v2/epistemic-neutral/inference_opt/README.md)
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
verbose, evaluation notice off, `--sandbox-env OPENROUTER_API_KEY` (students on OpenRouter). Docker sandbox (2 CPUs, 6 GB,
4096 PIDs; guardrails on, bridge network). Motif annotation with the defaults:
0.5 cutoff, tool output trimmed to 6,000 characters, KnowLine-31B-Gen1 decisions
on GPU 0, Gemma-4-31B-it explanations on GPU 5. The annotator ran in the trusted
controller and reached both servers through
`scripts/annotations/relay_docker_annotation.py`. Code: #502 at c13f82614 with
`main` merged locally (a234916b7; task code and the mini-v2 subset identical to
`main`), image `corral-inference_opt:epi-a234916b7` (`docker/benchmark.Dockerfile`,
Langfuse included). Run 2026-11-30/12-01, 10–15 trials at a time. Langfuse
sessions `inference_opt-mini-v2-epistemic-detailed-l<L>-<model>`. Single-trial runs merged
with `scripts/merge_trial_reports.py`.
