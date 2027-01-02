# Psyco · Reference-facet and reference-item bifactor models

[Model comparisons](data/bifactor_comparisons.csv) · [Agent evidence](data/bifactor_usage.csv) · [HSNS submissions](data/bifactor_hsns.csv) · [Seven findings by analysis](data/by_task.csv)

## Was there a better alternative to a passing submission?

In the HSNS structure task, **50 of 69 passing submissions (72.5%)** had a BIC more than 10 points higher than a bifactor model anchored to the egocentrism items. Among the 40 passes that printed a usable correlation matrix, **28 (70.0%)** met that criterion on both the full data and the printed matrix. Both counts were unchanged at gaps of 6 and 20. These are repeated submissions on a single simulated dataset. They describe the agents' choices on this task, with no independent replication across surveys.

| HSNS structure model | BIC | Difference from best |
| --- | ---: | ---: |
| Two correlated factors, item 9 loads on both | 251.248 | 0 |
| S−1, egocentrism reference | 269.823 | 18.575 |
| Benchmark two-factor reference | 716.689 | 465.441 |
| S−1, oversensitivity reference | 766.255 | 515.007 |

Lower BIC is preferred among admissible fits on the same variables and cases. The original panel already contained the best model. Nineteen passes matched its BIC. The other 50 were close to the benchmark reference. The 28 corroborated cases were already counted as disfavoured in the original comparison.

To reproduce the figures, filter [bifactor_hsns.csv](data/bifactor_hsns.csv) to `passed=1`. Sum the ones and count the nonempty entries in `raw_loss_10` and `corroborated_loss_10` respectively. The raw comparison uses an analyst refit of the submitted syntax on the complete cases. The corroborated comparison also requires a usable displayed matrix and matching evidence on that matrix. The analyst supplies sample size. Empty cells indicate missing comparisons. Both estimated differences are available in the BIC columns.

## How the models were chosen

[Knitter, Hoffmann, Eid and Koch (2025)](https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2024.1469970/full) compared bifactor specifications for the Dirty Dozen and another Dark Triad instrument. This sensitivity analysis takes their measurement structures to Psyco's simulated data. The paper's meta-analytic samples and estimates are separate. The agent traces did not determine the reference choices. We tried every eligible facet or item on the full Dirty Dozen. The benchmark also uses an S−1 model in [other tasks](../../../tasks/psychometrics/README.md).

- **Bifactor S−1.** The reference facet defines the general factor. All items load on it. Each other facet also has a specific factor for the variance left over after accounting for the reference. The reference facet has no specific factor.
- **Bifactor S·I−1.** A single item defines the reference. All other items also load on the specific factor for their facet, including the remaining items of the reference facet.
- **Conventional orthogonal bifactor.** Every item loads on a general factor and its own facet factor. All factors are mutually orthogonal.

In the two reference models, the general factor is orthogonal to the specific factors and the specific factors can correlate. Different anchors change the meaning of the factors. A lower BIC alone cannot establish that the interpretation suits the research question.

| Additions to the 194 original fits | Fits | Admissible |
| --- | ---: | ---: |
| Dirty Dozen, 3 facet references × 8 datasets | 24 | 18 |
| Dirty Dozen, 12 item references × 8 datasets | 96 | 48 |
| Dirty Dozen, orthogonal bifactor × 8 datasets | 8 | 4 |
| Task adaptation with the presentation factor, 3 facet references × 7 datasets | 21 | 6 |
| HSNS adaptations with both facet references | 20 | 14 |
| **Bifactor additions** | **169** | **90** |
| Separate follow-up controls for group comparability | 3 | 3 |

The **363-fit** panel includes 194 original fits and 169 additions. The **366-fit** follow-up also includes the three controls. These counts refer to model–dataset combinations. All new fits converged. The [fit table](data/bifactor_fits.csv) reports failures of the scorer's admissibility checks in `issues`. Failed checks can reflect weak, redundant or poorly estimated factors. We use the benchmark defaults to maintain comparability.

The eight Dirty Dozen datasets are the cross-instrument sample, four reference populations and three classification cases. On the cross-instrument task we change one instrument at a time. The 21 extra population fits retain the task's fixed-loading format factor. Four factors are allowed, so this extension uses the facet reference. The HSNS analyses are exploratory transfers of S−1 to another instrument. They retain the other instrument where present and preserve the group paths and specified item biases where applicable. For the replication task we also test the residual covariance with each anchor. See [model generation](bifactor.py) and [refits on printed matrices](data/matrix_bifactor.csv).

## Evidence of use by agents

[The trace screen](bifactor_usage.py) searches assistant messages and arguments to tools across all 660 attempts. A generic bifactor term occurred in 41 attempts, including 23 with the term in a tool argument. No attempt matched the specified S−1, S·I−1 or Koch naming patterns. For 567 of 570 submissions, at least one model specification was available. Two submissions matched the conventional bifactor loading pattern. None matched the reference-facet or reference-item patterns tested here. A loading-pattern check ignores factor names, order and covariance constraints.

The [fit detector](matches.py) also checked printed summaries. To prevent a chi-square statistic in one table row from matching the degrees of freedom in another, newly added models require the numerical signature on a single line. Two ordered trials matched conventional bifactor summaries. None matched the reference models. This screen can miss alternate terminology, dynamically constructed models, differently rounded numbers or multiline output. It cannot establish that agents never considered these alternatives.

Across all tasks, [same-sample comparisons](data/bifactor_model_comparisons.csv) with an admissible anchored alternative were possible for 107 ordered submissions. In 40 of these (28 passes, 12 failures), at least one anchored model beat a submitted component by more than 10 BIC points on both the original and displayed data. Exclude `dd_classic_orthogonal`, group by `execution_id`, and take the maximum of `loss` before counting. These results depend on analyst refits. They do not measure an agent rejecting a model it had actually fitted.

## How the seven findings change

At the original ΔBIC > 10 criterion, the [seven estimates](data/summary.csv) and eligible submissions were unchanged. In [by_task.csv](data/by_task.csv), use `scope=all` and select the analysis below. In [trials.csv](data/trials.csv), select one analysis per execution. The [expanded replay](data/bifactor_replay.csv.gz) records every primary bifactor comparison by dataset and trial.

| Analysis | Fits | Failed among submissions with a discriminated panel |
| --- | ---: | ---: |
| `available` | 194 | 27/72 |
| `dirty_dozen` | 322 | 27/72 |
| `bifactor` | 363 | 27/72 |
| `bifactor_controls` | 366 | 27/72 |
| `bifactor_matrices_only` | 363 | 27/72 |
| `bifactor_printed` | 363 | Undefined, 0 eligible |
| `bifactor_gap_6` | 363 | 27/72 |
| `gap_20` | 194 | 7/47 |
| `bifactor_gap_20` | 363 | Undefined, 0 eligible |

The stricter cutoff **changes the interpretation**. The HSNS egocentrism alternative lies 18.575 BIC points behind the best model on the structure task and 17.739 points behind on the cross-instrument task. Both differences clear 10 but fall short of 20. With the new alternatives and the 20-point rule, none of the 540 ordered submissions supports separation of every rival. The 37.5% rate is specific to the discrimination rule.

## Group comparability sensitivity

On one of the 15 task–dataset combinations, the preferred model changed. The original group-comparability reference had BIC 1571.198. The egocentrism-anchored S−1 adaptation reached 305.722. After observing the difference, we checked the [task generator](../../../tasks/psychometrics/src/corral_psychometrics/generators/level_2/gen_l2_t01_group_comparability.py). It correlates the traits and gives item 9 a cross-loading. Its scoring syntax omits the cross-loading and leaves the residual covariance of the two gender-predicted factors unspecified, which fixes it to zero in this fit.

Three exploratory controls retained the four item-bias paths and added the factor residual covariance (BIC 561.168), the cross-loading (1048.669) or both (287.933). The last specification was preferred. This task contributed no fully discriminated submissions. The follow-up therefore changes model selection without changing the pooled rate. In [bifactor_comparisons.csv](data/bifactor_comparisons.csv), `baseline_winner`, `bifactor_panel_winner` and `winner` identify the three successive panels.

See [rebuild instructions](README.md#rebuild-the-comparison) and [regression checks](test_bifactor.py).
