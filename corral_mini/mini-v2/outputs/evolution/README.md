# How scientific agents change across generations

Read [the four-page draft](draft.pdf). The editable Typst source uses the eight adjacent PNGs. Each plot also has a vector PDF.

## Rebuild

Run from the repository root in the project environment with the local report archives available.

```sh
.venv/bin/python corral_mini/mini-v2/scripts/evolution_traces.py
.venv/bin/python corral_mini/mini-v2/scripts/evolution.py
.venv/bin/python corral_mini/mini-v2/scripts/evolution_figures.py
cd corral_mini/mini-v2/outputs/evolution
typst compile draft.typ
```

The first script reads the master mini_v2_plot_data.csv and its 324 non-research report archives. It uses tool categories from plot_activity_steps.py and limit patterns from plot_ablations.py plus the ReAct interaction-budget message. The second uses that master CSV, trials.csv, and the existing v2_model_generations_circuit_candidate_selection.csv and v2_model_generations_circuit_hypothesis_updates_all_trials.csv in the parent directory. It imports load_records from plot_circuit_hypothesis_updates.py. The third script only needs the exported tables and Python with pandas, matplotlib and NumPy. Typst 0.15.1 rendered the draft. Text and numeric results in the manuscript are a snapshot. Review them after changing inputs.

## Cohort

| Family | G1 | G2 | G3 | Coding scaffold |
|---|---|---|---|---|
| Claude | Opus 4.5 | Opus 4.7 | Opus 5.5 | Claude Code |
| Kimi | Kimi K2-0905 | Kimi K2.5 | Kimi K3.1 Pro | OpenHands |
| OpenAI | GPT-5 | GPT-5.6 Sol | GPT-6.1 Sol | Codex |

All nine also ran ReAct. Generation is release order within family. The calendar uses repository dates. Model and scaffold versions, provider behavior and budgets can change together. Associations across time do not isolate training effects.

## Tables and definitions

- trials.csv contains 4,860 derived rows. A task key includes environment and level. Trial is a zero-based within-run index. Each sequence uses recorded tool-call order, including failed and pending calls. R means read/search, S scientific, C code/shell, E edit, P planning/workflow, F submit/finish and X unclassified. Duplicates count repeated tool names with identical JSON arguments after key sorting. Token counts are reported output tokens. Provider accounting can differ. The sequence excludes model-only messages. It omits free text and arguments.
- scores and scores_detail use the report's Pass@5 and Pass⁵ and exact successes per attempt. All scores are fractions. counts and transition tables use raw wins. gain_by_start summarizes within-combination changes. For the four-miss baseline analysis, a zero-win combination qualifies for all five held-out splits and a one-win combination qualifies only when that win is withheld. The reported contribution divides by all combinations.
- features, medians and release summarize trials. phase and phase_detail use fractional call overlap with ten equal bins after dropping F. C9 is shell/code share in the final tenth. Short sequences can contribute a single action to multiple bins. within_task compares successful and failed nonempty work sequences from the same model, task and scaffold. matched_C9 and matched_calls hold outcome fixed between G1 and G3. Conditioning on outcomes selects a subset.
- intervals.csv gives percentile intervals from 30,000 whole-environment draws with replacement (seed 42). Each environment contributes one mean difference. Pass metrics, mixture and selection gaps and four-miss contributions are percentage points. Other differences use their original units, including fractions for shares. Routing intervals keep the original out-of-fold predictions fixed. Nine clusters limit precision. No multiple-comparison adjustment.
- endings applies the first matching category among success, recognized budget limit, error message, surrender, completed submission and residual. recovery uses the first tool call with a failure status or error message. Continued means another tool call is recorded and completed counts immediate next calls with completed status. No attempt is made to infer the cause of an incorrect answer or an agent's intent.
- circuit_updates includes sequential improvements in best public error from the existing recovered candidates. The best public candidate within a message is used. Errors are divided by tolerance. anytime uses the repository's normalized recorded-step checkpoints for the same 90 latest ReAct trials. This clock includes model-only activity and differs from the tool-only clock of Figures 4 and 5. Missing candidates count as no recorded fit. Thresholds alone do not measure benchmark success. The highlighted example was selected to illustrate a reversal.
- diversity is mean pairwise total variation distance on six-category work-call proportions among nonempty attempts. One group lacked two eligible attempts. Family comparisons use ReAct only and retain 54 shared tasks. Equal category frequencies do not imply the same strategy or order.
- routing covers 486 model–task pairs. Coding, ReAct, oracle, global, family_rule, model_rule and pilot are on a 0–5 scale. Divide by five for mean success probability. Global, family and model rules compare win totals on the other eight environments. Ties give equal weight. Pilot averages all 25 ways to hold out one attempt per arm and choose using the other four. Oracle selects using test outcomes. Neither pilot nor oracle represents a five-attempt policy.
- portfolios gives raw expected coverage at each fixed allocation of five attempts. Column k means k coding and 5−k ReAct attempts. For a scaffold with s observed wins, the probability of missing on j uniform draws without replacement is choose(5−s,j)/choose(5,j). Multiply miss probabilities across arms and subtract from one. Repeated trials must be exchangeable to extrapolate this retrospective comparison. The allocation with highest pooled coverage was chosen after inspection.

## Checks

The extract validates task sets and win counts. Analysis checks balance, nonmissing paired outcomes, normalized bin sums and circuit coverage. Separate direct enumeration of all pilot holdouts, fixed-budget subsets and baseline splits reproduced the analytic estimates. The analysis retains the 1,329-call outlier in primary summaries and reports the matched comparison without it.
