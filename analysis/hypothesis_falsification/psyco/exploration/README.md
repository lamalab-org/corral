# Psyco Mini v2 · Model exploration and rescoring

[![Observed model fits and rescored failures by task](../figures/model-exploration.png)](../figures/model-exploration.svg)

[Timing by task](../data/exploration/timing_summary.csv) · [Outcomes by task](../data/exploration/task_summary.csv) · [Outcomes by family](../data/exploration/family_summary.csv) · [By agent, model and trace pattern](../data/exploration/by_group.csv) · [Every failed submission](../data/exploration/failures.csv)

The [unchanged Psyco scorer](../../../../tasks/psychometrics/src/corral_psychometrics/score.py) reproduced [all 570 archived scores](../data/exploration/original_scores.csv). Of 660 attempts, 630 had ordered traces. Of these, 90 lacked a final submission. The primary sample contains the other **540 submissions across six tasks**, with 200 passes and 340 failures. The 30 unpaired submissions are excluded from both primary analyses. Three failures had no parseable answer object and remain failures under every intervention.

The timing analysis measures what could be recognized in the trace. The substitutions use analyst refits on the original task data, including models the agent may never have tried. This is a separate question from the [earlier analysis of discrimination](../README.md), which requires evidence available to the agent.

## When did agents go beyond a basic model?

A basic model assigns each item to one first-order factor. The number of factors and their correlations can change. Extensions include cross-loadings, correlated item residuals, direct effects of gender on items, method or response-style factors, higher-order factors and bifactor structures. A factor-level group effect alone does not count as an item effect.

| First detectable pattern | Submissions | Failures | Failures with a passing alternative | Of these, requiring more than a basic model in this panel |
| --- | ---: | ---: | ---: | ---: |
| Basic followed by extended | 101 | 74 | 43 | 39 |
| Extended first | 104 | 62 | 31 | 29 |
| Both first seen in the same batch | 15 | 10 | 9 | 9 |
| Basic only observed | 138 | 68 | 50 | 36 |
| No classifiable fit | 182 | 126 | 89 | 73 |
| **Total** | **540** | **340** | **222** | **186** |

In 220/540 submissions (40.7%) there was evidence of an extended fit. For the 101/540 (18.7%) with an observed transition, the median first extended fit occurred at **computation 5** (quartiles 3 and 9), two computations after the first basic fit and on the second fit-bearing call, using separate medians. Among all 220, the median first extended fit was at computation 4. Across all 630 ordered attempts, 108 had an observed transition.

| Task | Submitted | Extended observed | Basic then extended | Median transition call |
| --- | ---: | ---: | ---: | ---: |
| HSNS structure | 94 | 29 | 7 | 7 |
| Defensible comparisons | 82 | 1 | 0 | — |
| Cross-instrument correlations | 96 | 3 | 0 | — |
| Group comparability | 95 | 69 | 23 | 4 |
| Population classification | 92 | 55 | 30 | 4.5 |
| Misfit replication | 81 | 63 | 41 | 6 |

[Extraction](extract.py) pairs tool calls with returns, excludes failed or empty returns and stops before the last submission. One step is one usable PythonREPL, terminal, Bash or denario.execute_code return, including data preparation. Several models can appear in the same step. A transition requires a strictly earlier batch with a basic model. The earliest identifiable extension is the event of interest. Parallel calls have no assumed order within a batch.

[Detection](timing.py) uses the following evidence in order.

1. Match printed χ², exact degrees of freedom and CFI or RMSEA against the panel in a single row or labelled block. The χ² tolerance is the greater of 0.02 and 0.01% of the panel value. Index tolerance is 0.001. Discard numerical matches at the same position that span multiple families. Explicitly labelled bifactor or response-style outputs with estimates can also count.
2. Recover one literal model from the code of a fit call with numerical fit output. Exclude ambiguous multi-model literals and reported fitting errors. No agent code is executed.
3. Identify extra paths directly from a printed parameter table. A partial table with no visible extension cannot confirm simple structure.

The stricter output-only screen drops step 2. It finds **192 extended fits and 24 transitions** among 540 submissions, with median transition call 5. This sensitivity matters because dynamically generated models, truncated tables and unprinted fits can obscure a basic fit. A visible specification might also differ from the model responsible for a printed statistic. The detector describes observable events and cannot establish exhaustive exploration, intent or the exact time of a decision. Separately, 279 of 535 classifiable final submissions contained an extension, with five unclassified. Final syntax alone cannot date a fit.

Use [fit events](../data/exploration/fit_events.csv) and [run timing](../data/exploration/timing.csv) joined on `execution_id`. Filter the latter to `submitted=1` for the primary sample. The [group breakdown](../data/exploration/by_group.csv) includes unknown counts because detection rates and task composition differ between models and scaffolds.

## Could a replacement change a failure into a pass?

The [panel generator](panel.py) combines the existing Psyco hypotheses with additional families. The [panel](../data/exploration/panel.csv) contains **193 distinct task-specific specifications and 380 model–sample fits** across 14 groups. Each row gives the exact syntax, data source, sample, admissibility and fit statistics. The four reference populations enter the classification task. The three unknown cases retain the agent's classifications. Relative to the earlier panel the case-only refits have been excluded and additional structures included. This is a finite, partly benchmark-informed search. A pass here describes a possible answer under the scorer, without implying a new agent run or independent validation.

| Task | Original failures | Model alone | Model with optional recalculation | Gains with lowest BIC and recalculation |
| --- | ---: | ---: | ---: | ---: |
| HSNS structure | 25 | 0 | 25 | 25 |
| Defensible comparisons | 38 | 5 | 11 | 11 |
| Cross-instrument correlations | 78 | 0 | 76 | 76 |
| Group comparability | 42 | 12 | 12 | 12 |
| Population classification | 79 | 64 | 64 | 64 |
| Misfit replication | 78 | 34 | 34 | 0 |
| **Total** | **340** | **115** | **222** | **188** |

The second and third numerical columns are nested. The search counted each failed execution once if **any** permitted substitution passed all tiers. Model replacement alone passed 115/340 (33.8%). Recalculation added 107, giving 222/340 (65.3%) and leaving 118 failures. Re-estimating the agent's original model [without changing its structure](../data/exploration/estimate_only.csv) passed six failures. These six can overlap other counts.

- **Model alone.** Replace syntax while keeping numerical responses, interpretations, labels and findings fixed. Align cross-instrument factor names only on identical sets of indicators. For replication retain the reported poor-item omissions. For population classification keep passing model components, test each replacement independently for each failing population and rescore the combined submission. The mixed-family search can use different families across populations.
- **Optional recalculation.** Also try updating standardized loadings (largest absolute loading per item) and the two-factor correlation for HSNS, the two separately fitted gender-specific correlations for defensible comparisons, and the between-instrument correlations for the response-quality task. Only direct model estimates change. On the cross-instrument task this can replace the entire scored numerical answer. Estimates come from the fitted models. No classifications, explanations or findings are supplied from the scoring targets.
- **Counting.** [Substitution code](counterfactual.py) screens out model-level failures shared by submissions and runs the official scorer on every claimed pass. In [trial results](../data/exploration/substitutions.csv.gz) exclude `family=BIC`, select `passed=1` and count distinct execution IDs. Restrict to `mode=replace` for model alone. The `any` rows capture population model combinations. See [component results](../data/exploration/population_models.csv) and [aggregation](summarize.py).

### Statistical improvement and a passing score

Compare the original and alternative on the same variables, respondents and sample, keeping only admissible pairs. Use the pooled sample for the gender task, each reference population separately for classification, and the replication sample with the scorer's [restoration of omitted items](replication.py) for replication. A fit gain means submitted BIC minus alternative BIC exceeds 10. Lower BIC is preferred. The BIC threshold is an analysis choice and does not change the scorer.

Of 340 failures, **280** had at least one matched extended alternative. In **246/280 (87.9%)** one improved BIC by more than 10. In **205/246 (83.3%)** an improving alternative also featured in a passing answer. For classification this requires one improved component in a passing combination. Other components may also need to change. The 60 without matched fits are unevaluable on this measure. See the [underlying comparisons](../data/exploration/fit_gains.csv.gz), [submitted fits](../data/submitted_fits.csv) and [replication fits](../data/exploration/replication_fits.csv).

### What the additional families contributed

Basic models alone could pass 36 failures. Adding cross-loadings, item effects, group controls and presentation factors raised the total to 146. Adding the remaining families raised it to 222. These are unions of passing answers. The 76 incremental passes all came from one task. The comparison group includes combinations of local corrections, rescored separately in the `local` rows for population classification. The family label describes the main change in a candidate and some specifications combine several features.

| Family | Failed submissions with BIC gain / comparable | Model alone | With optional recalculation |
| --- | ---: | ---: | ---: |
| Basic | 91/280 | 5 | 36 |
| Factor splits | — | 0 | 0 |
| Cross-loading | 28/109 | 5 | 36 |
| Item bias | 24/80 | 12 | 12 |
| Group controls | 24/24 | 12 | 12 |
| Format or page factor | 122/122 | 82 | 82 |
| Random intercept (RIIFA) | 96/151 | 12 | 88 |
| S−1 | 157/250 | 12 | 12 |
| S·I−1 | 9/74 | 0 | 0 |
| Restricted S−1 | 54/147 | 0 | 0 |
| Orthogonal bifactor | 12/75 | 0 | 0 |
| Higher-order | 44/147 | 0 | 0 |
| Two-tier | 24/122 | 0 | 0 |
| Correlated uniqueness | 22/130 | 0 | 0 |

Fit gains and successful substitutions are separate counts, with potentially different eligible submissions. Family counts overlap. For classification a single-family pass requires that family to fix every failed model component. Mixed combinations added 16 passes beyond format factors alone on that task. No factor split was admissible. S−1 uses facet anchors for HSNS and the Dirty Dozen. S·I−1 tests each Dirty Dozen reference item. Restricted S−1 constrains the remaining specific factors to be orthogonal. See the [anchor definitions](../BIFACTOR.md). The same 12 submissions passed with S−1, item bias and the group controls. Changing a factor's reference also changes its interpretation, which the score may not capture.

### Models requiring a different estimator or study design

[Additional estimators](special.py) and [controls](controls.py) are kept separate from the main panel.

- **Response quality.** The conventional five-factor fit had a mean absolute error of 0.24365 on the six cross-instrument correlations and failed. RIIFA on all 20,495 complete respondents passed at 0.01393. Removing 1,631 people with constant responses and fitting the conventional model passed at 0.00864. A constrained factor mixture on the remaining sample passed at 0.00867. It used an EM algorithm with a five-trait covariance and an isotropic noise class, retaining the best likelihood across three starts. It assigned about 4.27% of the remaining sample to noise on average. The scorer receives one factor specification and estimated correlations. The mixture is an estimation step. These are four solutions to one task, so the 76 failures repaired by RIIFA provide limited evidence for a general advantage of complexity. See [submissions and errors](../data/exploration/response_methods.csv).
- **Bifactor ESEM.** Fit a measurement-only maximum-likelihood factor model with orthogonal partial-target rotation from ten starts per sample, residualizing gender where present. Eight of twelve samples met the interior-solution checks. Four had near-zero uniqueness. The scorer cannot express the rotation directly. A separate confirmatory approximation retained the general factor and specific loadings of absolute size at least 0.30 with two or more indicators per specific factor, then refit the free paths. It recovered no full failures. See [diagnostics](../data/exploration/diagnostics.csv) and [projected specifications](../data/exploration/esem_projection.csv).
- **CT-C(M−1).** A genuine test requires repeated measurement of the same traits by multiple methods. These tasks lack that design. A diagnostic with correlated page effects in the population task used five factors, exceeded the four-factor limit and failed admissibility. No CT-C(M−1) pass rate can be estimated. Legal page-factor and residual alternatives are included above.

## Fixed selection rule applied to all 540 submissions

The [selection rule](policy.py) chooses the lowest-BIC admissible model within each task, separately for each reference population. It uses pooled data for defensible comparisons and the development data for replication. It does not choose on whether a candidate passes the task. Recalculation uses the same direct-estimate rules when available. The candidate panel draws on the benchmark, so this is a retrospective sensitivity analysis.

| Rule | Gains from failures | Lost original passes | Total passes |
| --- | ---: | ---: | ---: |
| Original | — | — | 200/540 (37.0%) |
| Minimum BIC, keep estimates | 81 | 3 | 278/540 (51.5%) |
| Minimum BIC, update estimates | 188 | 3 | 385/540 (71.3%) |
| Also select using replication data | 222 | 0 | 422/540 (78.1%) |

The last row is a hindsight check. Reusing the replication sample for selection removes its independence as a validation set. The development sample selected `extra_residual` and lost all three original replication passes. Selecting on the replication sample chose `reference`, retaining those three and converting 34 failures. See [every selection and score](../data/exploration/selection.csv). The 540 submissions share six task datasets, so task-level results are essential when interpreting pooled differences.

## Reproduce

Run from the repository root after [rebuilding the parent tables](../README.md#rebuild-the-comparison). Full reproduction requires the archived Mini v2 reports, the task data and the local psychometrics environment. The summary stage and regression tests work from the saved tables.

```sh
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH="$PWD/src:$PWD/tasks/psychometrics/src"
psy=.corral/scientific-efficiency/psy/bin/python
base=analysis.hypothesis_falsification.psyco.exploration
.venv/bin/python -m "$base.extract"
for stage in originals counterfactual special controls replication policy
do
    "$psy" -m "$base.$stage"
done
.venv/bin/python -m "$base.timing"
.venv/bin/python -m "$base.summarize"
.venv/bin/python -m "$base.figure"
.venv/bin/python -m pytest -q -p no:cacheprovider analysis/hypothesis_falsification
```
