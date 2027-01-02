# Psyco

Psyco uses the `psychometrics` environment in the Corral Mini v2 reports.

[Model exploration and scorer replays](exploration/README.md) covers when agents moved beyond basic models and which alternatives could have changed the outcome of a submission.

[Seven findings](data/summary.csv) · [Denominator definitions](../README.md) · [Coverage](data/coverage.csv) · [Task and sensitivity results](data/by_task.csv)

The [bifactor sensitivity analysis](BIFACTOR.md) extends the 194 original fits to 363 using reference-facet, reference-item and conventional bifactor models. It includes a [screen for agent use](data/bifactor_usage.csv) and [comparisons with passing HSNS submissions](data/bifactor_hsns.csv). All seven pooled estimates at ΔBIC > 10 remain unchanged. At ΔBIC > 20, no submission separates all the additional rivals.

## What the evidence can establish

The [run index](data/runs.csv) contains 660 attempts. Of 630 ordered traces, 540 had a submission, with 200 passes and 340 failures. The other 90 ordered traces had no submission. The primary analysis asks when the reported data could support a preferred model for every sample in the task. This question requires statistical comparisons. Different specifications can fit the same observations well.

**The analyst supplied the refits.** All 72 fully discriminated submissions used complete correlation matrices printed by the agents. Independent refits of those matrices alone reproduce the same 72 cases. Without the refits, the detector found zero submissions with numerical fit summaries sufficient to distinguish every rival. A median of two computations therefore describes when enough data were visible for this analysis. It cannot establish when an agent completed the comparisons.

| Task | Submissions | Discriminated | Failed among discriminated |
| --- | ---: | ---: | ---: |
| HSNS structure | 94 | 46 | 6 |
| Defensible comparisons | 82 | 0 | — |
| Careless responding | 96 | 1 | 1 |
| Group comparability | 95 | 0 | — |
| Population classification | 92 | 25 | 20 |
| Misfit replication | 81 | 0 | — |
| Total | 540 | 72 | 27 |

**Population classification.** Rerunning the task scorer reproduced all 97 archived submission scores, including submissions outside the paired traces. Join [population checks](data/population_checks.csv) to [trials](data/trials.csv) by `execution_id`, selecting `analysis=available` and `evidence=unique`. All 25 qualifying submissions classified all three cases correctly. Twenty failed the model check for population C and four of these also failed population B. The remaining five passed the entire task. These 20 model failures account for 20 of the 27 failures in the first row of the [comparison](../README.md).

## Candidate models

[Reference code](reference.py) and [variant code](variants.py) build 53 [base fits](data/psych_models.csv) and 141 [additional fits](data/variants.csv). The 194 rows count model–dataset combinations. Repeated samples get their own fits. The panel covers specified structural variations, with continuous parameters estimated by the fitter.

The [candidate comparison table](data/comparisons.csv) gives the benchmark reference flag, fitted BIC, preferred model, BIC difference and admissibility for each specification on the original data. The three unlabeled cases have no reference flag. The replay separately tests whether the trace supports each comparison.

For **HSNS structure**, the model with item 9 loading on both factors has BIC 251.248, compared with 716.689 for the benchmark reference. The data favour the additional loading under this rule. This task contributes 46 of the 72 discriminated submissions and all 28 passing submissions with a disfavoured component. A statistical preference can therefore diverge from the benchmark's scoring objective.

| Task | Fits | Compared structures |
| --- | ---: | --- |
| HSNS structure | 41 | One factor, correlated or orthogonal two-factor models, single cross-loadings, and splits of either factor into two groups with at least two items each |
| Defensible comparisons | 17 × 3 | One factor, correlated or orthogonal factors, and single cross-loadings, fitted separately to the pooled sample and two gender groups |
| Careless responding | 12 | Multidimensional model, collapsed scales and pairwise factor merges |
| Group comparability | 16 | Every subset of four direct item-bias paths |
| Population classification | 6 × 7 | Three traits, trait merges, a format factor and one factor, each fitted to four populations and three cases. A and D share a structure |
| Misfit replication | 16 × 2 | Combinations of a format factor, a cross-loading, a bias path and a residual covariance in development and replication samples |

## Decision rule

1. Fit using the psychometrics scorer and semopy on the same complete cases and observed variables within each dataset. The scorer calculates relative BIC as χ² + k ln(n), where k is the free parameter count and n is the sample size. Use the lowest-BIC admissible model within each dataset as the comparison point. Admissibility uses the [scorer's checks](../../../tasks/psychometrics/src/corral_psychometrics/score.py), including convergence, variance, degrees of freedom, standard errors, factor correlations and loadings.
2. [Extract](prepare.py) successful, nonempty [computation outputs](data/calls.csv) before the final submission request from PythonREPL, terminal, Bash and denario.execute_code. Exclude detected tracebacks and execution failures. Count each retained call once, even if it reports several fits. No archived agent code is run.
3. For **printed fits**, [detect](matches.py) a numerical signature for each model in the same dataset. Within 300 characters on each side, require chi-square and fit-index labels, χ² from 10 to 1,000,000 within the larger of 0.02 and 0.01% of the reference value, the degrees of freedom and CFI or RMSEA within 0.001. Both models must be recognised by this point in the trace. [Matches](data/matches.csv) are approximate. Other formats can be missed and coincident values can match.
4. For **matrix refits**, [extract](matrices.py) a complete labelled, symmetric, positive-definite correlation matrix with unit diagonal. Every cell must match within 0.005 of a single identifiable dataset's complete-case correlations. Refit the models on the displayed values with the benchmark sample size supplied by the analyst. See [matrix occurrences](data/matrix_calls.csv), [base refits](data/matrix_fits.csv) and [variant refits](data/matrix_variants.csv).
5. [Compare](analysis.py) each rival against the preferred admissible model. Count a rival as disfavoured if it fails admissibility or its BIC is **more than 10** higher. This is an analysis choice. The matrix route requires the decision on both the original data and the displayed matrix. Untested comparisons remain unknown. A trial requires every rival in every dataset to be disfavoured for the panel to be discriminated. The [replay](data/replay.csv) gives the first decisive computation for each comparison. Later-only checks start with an empty set of outputs.

## Checking the submitted answer

The benchmark may also score classification, parameters, replication or other components. Its pass flag remains unchanged. For the third finding, [validate and refit](submitted.py) the submitted model on the same variables, then compare it with at least one distinct admissible rival supported by the trace. Exclude near-identical fits with the same degrees of freedom and χ² within the larger of 0.04 and 0.02% of the submitted value. Use the replication sample for misfit replication and model components for population classification. One disfavoured component counts once per submission. See [submitted fits](data/submitted_fits.csv), [matrix refits of submissions](data/matrix_submitted.csv) and [pairwise checks](data/model_comparisons.csv).

Of 340 failed submissions, 69 supported a comparison and 55 of these had a disfavoured component. Among 200 passes, 73 supported a comparison and 28 of these also had a disfavoured component. The 55/69 result is a model-preference proxy. A task may accept a model even when another model is preferred. Of 200 passes, 155 lacked a decisive panel or a demonstrated surviving alternative. The second finding covers only the other 45.

## Sensitivity

Filter [trials](data/trials.csv) by the analysis names below or use [by_task.csv](data/by_task.csv) with `scope=all`. In these tables, `conflict` refers to a disfavoured submitted component.

| Analysis | Failure after discrimination | Additional check |
| --- | ---: | --- |
| `available` | 27/72 (37.5%) | Enlarged panel, both routes, ΔBIC > 10 |
| `original_53` | 27/74 (36.5%) | The smaller panel admitted two more population-classification submissions |
| `printed` | Undefined (0 eligible) | 1/40 evaluable failures had a disfavoured component |
| `matrices_only` | 27/72 (37.5%) | Exclude printed fit summaries |
| `gap_6` | 27/72 (37.5%) | ΔBIC > 6 |
| `gap_20` | 7/47 (14.9%) | ΔBIC > 20. Seven of 47 assessable passes had a surviving rival |

Stricter cutoffs can remove entire tasks from the denominator. The pooled failure rate is sensitive to task composition.

## Rebuild the comparison

Run from the repository root. The final command alone regenerates the seven findings and replay from the saved evidence tables. To rebuild everything, use the scorer environment for the refits. The temporary trace cache lives under `.corral/scientific-efficiency/`.

```sh
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH="$PWD/src:$PWD/tasks/psychometrics/src"
psy=.corral/scientific-efficiency/psy/bin/python
"$psy" -m analysis.hypothesis_falsification.psyco.reference
.venv/bin/python -m analysis.hypothesis_falsification.psyco.prepare
for stage in submitted matrices variants bifactor
do
    "$psy" -m "analysis.hypothesis_falsification.psyco.$stage"
done
.venv/bin/python -m analysis.hypothesis_falsification.psyco.matches
.venv/bin/python -m analysis.hypothesis_falsification.psyco.bifactor_usage
.venv/bin/python -m analysis.hypothesis_falsification.psyco.analysis
```

## Separate replication and HSNS analyses

- The [model table](data/psych_models.csv) contains 53 fits on task-specific complete cases. The [replication figure](figures/05-replication.png) compares BIC within each sample for the level 2 misfit task.
- The [trial table](data/psych_trials.csv) includes all 660 attempts. The [HSNS figure](figures/06-hsns.png) uses passing trials with ordered traces. The first matching computation must show all ten submitted loadings with their item labels and the factor correlation in one output, within 0.005.
- The [HSNS submission table](data/hsns_submitted.csv) compares each set of submitted estimates with complete reference models.

### Rebuild the figures

Run from the repository root. The saved CSVs suffice for the figures.

```sh
.venv/bin/python -m analysis.hypothesis_falsification.psyco.figures
```

To regenerate the data first, use a Python environment with the psychometrics scorer dependencies and `semopy`. The commands below use the local refitting environment.

```sh
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH="$PWD/src:$PWD/tasks/psychometrics/src"
.corral/scientific-efficiency/psy/bin/python -m analysis.hypothesis_falsification.psyco.reference
.venv/bin/python -m analysis.hypothesis_falsification.psyco.traces
```
