# How much does scaffold choice matter on CORRAL mini-v2?

The family-specific coding scaffold scored **35.39%** against **33.87%** for ReAct. That 1.52 percentage point advantage is sensitive to which environments are represented. Psychometrics contributes the largest gain (+11.48 points). Dropping it reduces the average to +0.28. Across all nine leave-one-environment-out checks the average ranges from +0.28 to +2.22.

![Paired estimates and variance decomposition](overview.png)

## Matched design

The current master CSV contains exactly three generations per family. The primary comparison holds model, environment, level and task set fixed. Each of 162 pairs includes three tasks with five attempts each per scaffold, giving 4,860 attempts. All 360 reports including research agents were checked for identical task IDs within setting, trial counts and successful trial totals. Pass@1 is successes divided by all attempts, retaining errors. The two tiers mean the lower and higher available levels within each environment (2/3 for Wetlab and Retrosynthesis, 1/2 elsewhere).

Each model and setting receives equal weight. Positive gaps favor the coding scaffold. Intervals are percentile ranges from 30,000 paired environment bootstrap draws, keeping both levels and all models together. With only nine environments, interpret them as sensitivity to the environment mix. They condition on these models and observed tasks. All subgroup comparisons are exploratory without multiplicity adjustment.

| Comparison | Pass@1 gap (pp) | 95% interval | Pass@5 gap | Pass⁵ gap | Error rate gap |
|---|---:|---:|---:|---:|---:|
| Overall | +1.52 | −1.44 to +4.81 | +2.60 | +0.82 | +4.65 |
| Claude Code vs ReAct | +6.42 | +1.36 to +11.36 | +7.54 | +4.90 | −0.74 |
| OpenHands vs ReAct (Kimi) | −2.47 | −5.93 to +1.48 | −3.71 | −1.13 | +7.04 |
| Codex vs ReAct (OpenAI) | +0.62 | −5.31 to +6.42 | +3.98 | −1.32 | +7.65 |

Claude gains across all three generations (+5.19, +3.70, +10.37 points), while Kimi loses about 2.5 points in each. OpenAI moves from +4.81 to −1.48 and −1.48. The Claude versus Kimi difference in gains is +8.89 points (paired interval +2.59 to +15.56). Family and coding scaffold identity are confounded. Error rates also change, so the comparison captures execution reliability alongside problem solving. Secondary metrics use the benchmark's exported estimates.

Lower levels show +2.88 points and higher levels +0.16. The paired difference of +2.72 has an interval of −1.65 to +7.41. Evidence for a systematic level interaction is weak.

![Model and environment differences](settings.png)

One extra success changes a heatmap cell by 6.67 points. Individual extremes need replication.

## Variance decomposition

We partition the population variance of 324 observed Pass@1 scores using balanced fixed-factor ANOVA. The factors are model (nine identities including generation), setting (18 environment–level combinations) and scaffold (two options). Mean-centering along included axes and averaging over other axes gives orthogonal components whose variances sum to total variance.

Model accounts for 34.91%, setting 34.44%, and their interaction 25.15%. The common scaffold shift accounts for **0.047%**. Including interactions raises the scaffold share to **5.50%**, mostly the three-way interaction (4.31%). This measures score dispersion, not the percentage gain in accuracy or what a deployable scaffold selector would achieve.

With one score per cell, the three-way term also absorbs trial noise. As a sensitivity check, estimate each cell mean's sampling variance as the sum of the three within-task sample variances divided by 45 (five repeats and three equally weighted tasks). Under independent repeats and cells, subtract the mean sampling variance times component degrees of freedom divided by 324 from each component. Renormalizing gives **3.54%** for all scaffold terms combined. Shared outages or correlated attempts could change that estimate. Task sampling uncertainty remains.

## Research agents

For Opus 4.7, restrict all four agents to the same eight environments and both levels because Denario lacks AFM. Pass@1 averages 35.00% for Claude Code, 27.92% for ReAct, 24.17% for AI Scientist and 17.92% for Denario. Denario recorded errors on 43.75% of attempts. Opus 5.5 AI Scientist covers only AFM. These results cannot establish an across-family ranking.

## Follow-up experiment

Cross ReAct and at least one identical portable coding scaffold with every model. Retain family-specific agents as extra arms. Match tools, budgets, model versions and task inputs, randomize execution order within blocks, and log infrastructure failures separately. Predefine overall paired Pass@1 and family differences as primary comparisons. Use the observed paired variability to simulate power for a practically meaningful gain before choosing sample size. Add independent tasks and environments to test generalization, and repeat batches to estimate run variability. Evaluate any scaffold selection rule on held-out environments.

## Reproduction

Run `.venv/bin/python corral_mini/mini-v2/scripts/scaffold_effect.py` from the repository root with the master CSV and local report archives available. The script regenerates PNG and PDF figures and CSVs. In pairs.csv, native and react are fractions, differences are percentage points and noise is estimated variance in squared points. In verified.csv, score and errors are fractions. effects.csv and research.csv use percentages. variance.csv gives variances on the fraction scale and shares in percent.
