# What a passing score leaves open

[Read the draft](draft.pdf). Recompile with `typst compile draft.typ` beside the six PNG files. The tables and prose describe this snapshot and must be reviewed if inputs change.

## Reproduce from the CORRAL repository root

```sh
.venv/bin/python corral_mini/mini-v2/scripts/epistemic_inputs.py
.venv/bin/python corral_mini/mini-v2/scripts/epistemic_study.py
cd corral_mini/mini-v2/outputs/epistemic
typst compile draft.typ
```

The archive mirrors paths relative to corral_mini/mini-v2. The first script needs network access on first use, PyArrow, the local trial indexes and mini_v2_plot_data.csv. The second runs offline from annotated.csv in the project environment. Scripts use the local corral.epistemic_analysis package.

## Provenance and scope

The [December 8 snapshot](https://huggingface.co/datasets/MrtinoRG/corral-annotations/tree/cdcde80e2f10fb89f9766eaceddd27d9f1da67f8) supplies the revised graph index (after field of corral-mini/20261208-reannotated/traces.jsonl) and the main_checks and afm_checks Parquet files. We reuse the revised matches. Rerunning the current graph matcher on historical raw graphs could yield different results. patterns.MOTIFS defines the seven productive and eleven other structural measures. Fixed belief is descriptive. epistemic_prompts.TRACE_CHECK_DEFINITIONS defines the fourteen checks. The snapshot reports automated behavioral labeling with PelaAI/KnowLine-31B-Gen1. We do not infer factual correctness or intent from a flag.

The join requires identical graph ID, input fingerprint, environment, model, agent and level for the two annotation streams. A second join to reports/*/mini-v2/trials.csv requires the execution ID, task, environment, level, model and agent. Of 4,860 benchmark trials, 540 Stargazer trials, seven unrecorded AFM trials and eight replaced AFM executions are outside the match. unmatched.csv records the eight stale annotation IDs. G3 Kimi ReAct lacks the 15 AFM level 2 trials. Each retained model, scaffold and task combination has all five trials. The 4,305 rows include 435 source review flags and 1,824 check review flags, which can overlap. The analysis retains them and reports sensitivity by review state.

## Reading the outputs

- annotated.csv holds one row per matched trace, structural counts, original check statuses and outcome. No messages are included.
- rates files use fractions of trials with a pattern or positive check. pass_no_positive allows uncertain checks and pass_all_absent excludes them. pass_drop_concern omits the submission_with_concerns check. pass_labels and pass_environment are counts among passing trials. uncertain_counts counts uncertain labels for all trials.
- five_attempts counts groups with at least one or all five attempts satisfying each screen. Denominators are 288, 288 and 285 groups. An all-absent screen filters uncertainty as well as positive checks. None of the screens correct the benchmark score.
- contrasts reports differences in percentage points with paired environment bootstrap intervals. The rows labeled Passed minus failed use the 301 groups with both outcomes. The coding comparisons pair within model and task. The generation comparisons pair within family, scaffold and task. The size-standardized rows count environments as pairs. Inference is exploratory, conditional on the observed annotation process and benchmark.
- sensitivity tables give G3 minus G1 fractions per environment. Suffix 2 uses environment and size band. Suffix 4 adds family and scaffold. Standardization conditions on overlapping strata only, weighting by their pooled trial counts across all three generations within environment. Node cut points are 25, 50, 100, 200 and tool-call cut points are 5, 10, 20, 40. Standardizing can remove genuine behavior changes as well as measurement effects.
- contradictions compares a structural pattern with a separate final-reliance check. Their different scopes preclude treating the cross-tabulation as an accuracy test.
