# Image log

Generated images and the shared data table live in `outputs/`. Some figures
also have PDF exports.
Run all figures with the [Snakemake workflow](README.md).

The master source for every plot is
[`outputs/mini_v2_plot_data.csv`](outputs/mini_v2_plot_data.csv): 360 rows
with levels kept separate, all three metrics as fractions, model/agent/family
labels, generation order, colors, counts, and report provenance. The workflow
exports it from report indexes before plotting. See the README for grouping examples.

## Data and metrics

Source: `reports/<environment>/mini-v2/runs.csv`, using the corrected v2 task
selection. There are three tasks per level and five trials per task. Each
point averages the report metric across the environment's two levels with
equal level weight (30 trials per point). No smoothing or fitted trends.

- Pass rate uses `pass_at_1`.
- Pass@5 uses `pass_at_k`, the reports' estimate of success in at least one
  of five attempts, averaged across tasks and levels.
- Pass⁵ uses `pass_hat_k`, the reports' consistency score for success on all
  five attempts, averaged across tasks and levels.

Metrics come from the report indexes, retaining their four-decimal rounding.
Reported model failures count toward the scores.

The generation figures cover 324 Native coding and ReAct runs and 4,860
trials across nine environments, yielding 162 level-averaged points. The
research-agent figure covers AI Scientist and Denario.

## Compact Pass@5 environment trajectories

Figure: `outputs/v2_model_generations_pass_at_5_environment_trajectories.png`.
Script: `scripts/plot_environment_trajectories.py`; included in the Snakefile.
Dimensions: 7.25 × 4.2 inches with the lama-aesthetics `main` theme.

Each environment occupies one column with an alternating background band.
Within a column, OpenAI, Claude, and Kimi occupy separate horizontal slots,
in that order, using the shared family colors. Each trajectory places the
three generations left to right; horizontal distance has no quantitative
meaning. The latest generation has a larger marker. Native coding uses
filled circles and solid lines; ReAct uses open circles and dashed lines.
Both retain all three points at full opacity, without directional arrows.
Native and ReAct receive a slight horizontal offset to reduce exact overlap.

Scores are Pass@5 averaged equally over the two levels. All 162 points are
shown in the same environment order as the other generation plots.

## Performance versus model release date

Figure: `outputs/v2_model_generations_release_frontier.png`.
Script: `scripts/plot_release_frontier.py`; included in Snakemake.
Dimensions: 7.25 × 3.8 inches, lama-aesthetics `main` theme, PNG only.

Two panels show Native coding and ReAct. Performance is Pass@5 with the same
equal-level, equal-environment averaging over nine shared environments used
above. Both available levels are included for every environment: levels 1/2
for AFM, MD, inference optimization, Psychometrics, resistor, spectra, and Stargazer; levels 2/3 for retrosynthesis and wetlab.
Colors identify families. All nine model releases appear in each panel.

The black step is the highest score among the plotted models released by
each date. Filled circles set a new record; open circles are dominated by an
earlier release with an equal or higher score. A later release must strictly
increase score to enter the frontier. On the same date, only the highest
score is eligible. No fitting, smoothing, or interpolation is used.

This is a retrospective release-date/performance frontier among the tested
models. It is not a historical measurement of scores at launch, a frontier
over every model available in the market, or a latency/cost Pareto curve.
Benchmark scores were measured in the current reports with the current
agent scaffolds. The date axis uses the public release announcement date,
not training cutoff, model snapshot suffix, evaluation date, or runtime.

### Release dates and primary sources

Dates are pinned in [`data/model_release_dates.csv`](data/model_release_dates.csv)
and exported into the master plot CSV. Sources checked 2026-11-16.

| Model | Public date used | Source |
|---|---|---|
| GPT-5 | 2025-08-07 | [OpenAI developer launch](https://openai.com/index/introducing-gpt-5-for-developers/) |
| GPT-5.6 Sol | 2026-07-09 | [OpenAI public launch](https://openai.com/index/gpt-5-6/) |
| GPT-6.1 Sol | 2026-09-29 | [OpenAI DevDay recap](https://openai.com/index/devday-2026-recap/) |
| Claude Opus 4.5 | 2025-11-24 | [Anthropic launch](https://www.anthropic.com/news/claude-opus-4-5) |
| Claude Opus 4.7 | 2026-04-16 | [Anthropic launch](https://www.anthropic.com/news/claude-opus-4-7) |
| Claude Opus 5.5 | 2026-09-22 | [Anthropic launch](https://www.anthropic.com/claude-opus-5-5) |
| Kimi K2-0905 | 2025-09-05 | [Moonshot platform changelog](https://platform.kimi.ai/blog/posts/changelog) |
| Kimi K2.5 | 2026-01-27 | [Moonshot research index](https://www.kimi.com/en/blog/) |
| Kimi K3.1 Pro | 2026-10-24 | [Moonshot research index](https://www.kimi.com/en/blog/) |

GPT-5.6 uses broad public availability, excluding earlier restricted access.
Opus 4.5's `20251101` suffix is a checkpoint date, not its November 24 public
launch. Kimi K2 uses the September checkpoint date rather than the original
July K2 launch. K3.1 Pro uses the vendor index's October 24 calendar date;
contemporary UTC launch reports give October 23. This one-day discrepancy is
recorded explicitly rather than treated as exact timestamp precision. It
does not alter frontier membership. The planned November weights release is
distinct from its [app/API launch](https://www.kimi.com/en/blog/kimi-k3-1-pro).

### Single-column overlay

`outputs/v2_model_generations_release_frontier_single_column.png` uses
lama-aesthetics' `ONE_COL_WIDTH` and a height of 3.8 inches. It combines all
18 points on one axis using the same dates, Pass@5 averages, colors, and
source CSV as the two-panel version.

Here fill encodes scaffold: filled circles are Native coding and open circles
are ReAct, regardless of frontier membership. Separate black solid (Native)
and dashed (ReAct) steps show the two frontiers. Open points are slightly
larger so nearly coincident scaffold results remain visible. Dates and scores
are not shifted. Each model has one label anchored to its higher scaffold
score. This version is generated by `plot_release_frontier.py` and included
in the Snakemake workflow.

## Taxonomy-ordered individual score dots

Script: `scripts/plot_taxonomy_dots.py`. Figures are 7.25 × 4.6 inches with
the lama-aesthetics main theme.

The taxonomy orders environments as wetlab and spectra (choose a measurement),
circuits, Stargazer, and Psychometrics (infer a model from observations),
retrosynthesis and inference optimization (design a strategy), and MD and AFM
(execute a protocol).

`outputs/v2_model_generations_pass_at_5_taxonomy_dots_all_generations.png`
and `outputs/v2_model_generations_pass_pow_5_taxonomy_dots_all_generations.png`
show all nine models with scores for Native coding and ReAct.

Each environment has two adjacent level columns: white background on the left for the lower available level and very light
gray (`#F7F9FA`) on the right for the higher level. Thus L1/L2 for AFM, MD, Psychometrics, spectra, circuits, inference optimization, and Stargazer;
L2/L3 for wetlab and retrosynthesis. No level IDs are printed below the names.
Colors identify family with one constant color per family. Dot area encodes
generation: earliest 9 pt², middle 20 pt², latest 36 pt². The legend shows
matching dot sizes. These settings live in `scripts/common.py`.
All points are filled circles; agent type is not visually encoded.

Within each level column, horizontal jitter minimizes overlap using rendered
marker radii. Scores are never moved vertically. Dots are enlarged relative
to the previous version, with a thin white edge; smaller points are drawn
above larger points so densely tied scores remain visible. There are
324 dots per figure, 36 for each environment (9 models × 2 agents × 2 levels).
Each dot averages only the three tasks for its environment/level/model/agent.

Maximum and minimum annotations are computed across both level columns within
an environment. They are omitted if more than two distinct models tie at the
extreme. Otherwise up to two model names are shown, once per model, with
connectors to all corresponding points. The master CSV records the agent,
model, generation, level, and score for each point.

## Scaffold score dots by environment

The [scaffold score dots](outputs/v2_model_generations_scaffold_score_dots.png)
show Pass@5 and Pass⁵ for all nine environments. Each point gives the two Mini
v2 levels equal weight. Copper, cyan, and indigo identify the Opus, GPT, and
Kimi series. Filled circles mark ReAct, triangles mark Native coding (Claude
Code, Codex, and OpenHands), squares mark AI Scientist, and diamonds mark
Denario. Each panel shades the half of an environment column with more scores
strictly above or below 50%. Ties leave the column unshaded. The ReAct and
Native coding series use Opus 5.5, GPT-5.6 Sol, and Kimi K3.1 Pro. AI Scientist
uses Opus 4.7 in eight environments and Opus 5.5 on AFM. Denario uses Opus 4.7
and has no AFM runs in the Mini v2 report index.

The [mean line version](outputs/v2_model_generations_scaffold_score_dots_mean_line.png)
draws a horizontal segment at the arithmetic mean of the displayed points in
each environment, separately for Pass@5 and Pass⁵. Both panels order the
environments from the smallest to the largest gap between these two means.
Each displayed system has equal weight, so the AFM mean uses seven points and
the other means use eight. The mean-line version uses the same blue, dark
violet, and plum family palette as the latest scaffold comparison figures.

The [mean-centered version](outputs/v2_model_generations_scaffold_score_dots_relative_to_mean.png)
shows each point's difference from the same environment mean in percentage
points, with a shared zero reference and scale across both panels.
Colored vertical lines show each model’s range across its displayed scaffolds.

## Pass@5 and evidence-linked Pass@5 by model release

The [release plot](outputs/v2_model_generations_submission_evidence_by_release.png)
uses the benchmark's Pass@5 estimator and detected evidence paths at the last recorded
`submit_answer` call. See [plots.log](plots.log) for the caption, coverage,
and denominator definitions.

The [Pass⁵ version](outputs/v2_model_generations_submission_evidence_by_release_pass_pow_5.png)
shows the all-five frontiers from the same trials, without standard-deviation bars.

## Performance tables

The [Pass@5 table](outputs/v2_model_generations_pass_at_5_performance_table.png)
and [Pass⁵ table](outputs/v2_model_generations_pass_pow_5_performance_table.png)
show the level-averaged percentages for 20 Corral-Mini model and scaffold
combinations. Both tables omit the AFM-only Opus 5.5 AI Scientist row.
See [plots.log](plots.log) for the caption and coverage details.

## Performance across experiments

The [experiment performance table](outputs/v2_model_generations_experiment_performance.png)
shows environment and trial counts, Pass@1, Pass@5, and Pass⁵ for each model
and scaffold combination within the seven coverage and cost cohorts.
See [plots.log](plots.log) for the weighting and cohort details.

## Run coverage and estimated token cost

See [plots.log](plots.log) for the caption, aggregation, and pricing notes for
the [coverage matrix](outputs/v2_model_generations_run_coverage_cost.png).

## AI Scientist and Denario

[`v2_model_generations_research_agents.png`](outputs/v2_model_generations_research_agents.png)
shows Pass@1, Pass@5, and Pass⁵ by environment. Each point gives equal weight
to both levels. The diamond marks AFM's supplementary AI Scientist Opus 5.5
runs. The circles show Opus 4.7 AI Scientist runs in all nine environments.
The squares show Opus 4.7 Denario runs in eight environments. Green triangles
show the best Opus 4.7 coding scaffold.
For each environment and metric, Claude Code and ReAct are each averaged over
the two levels before selecting the higher score. The winning scaffold can
vary by metric. All 36 research-agent runs are in the master CSV.

## Opus 4.7 Pass@5 across scaffolds

[`v2_model_generations_pass_at_5_scaffold_slopes.png`](outputs/v2_model_generations_pass_at_5_scaffold_slopes.png)
shows Spectroscopy, Wet lab, and the mean across the eight environments with
Opus 4.7 results for all four scaffolds. Native coding is Claude Code. Each
environment score gives its two levels equal weight, and the mean gives each
eligible environment equal weight. AFM falls outside the shared four-scaffold
set because Denario has no AFM runs.

The [all-environment slope chart](outputs/v2_model_generations_pass_at_5_scaffold_slopes_all_environments.png)
shows one line for each of the nine environments. AFM's line ends at AI Scientist,
and the dashed mean uses the eight environments with all four Opus 4.7 scores.

## Environment background in release-date plots

Both release-date figures show one faint frontier per environment and scaffold,
computed across all available model families rather than separately for each
family. Only models that strictly improve the best score available by release
date are drawn; dominated points are omitted. Black post-step lines connect the frontier
points, holding each record until the next improving release, with opacity 0.16 in the two-panel figure and 0.10 in the
single-column figure. Small points retain family colors. Native lines are
solid with filled points; ReAct lines are dashed with open points.

Scores average the environment's two levels equally, without averaging across
environments. Every environment frontier uses the same post-step convention as the
overall frontier, extending its last record to the right edge of the plot.
The foreground aggregate and background frontiers both draw from all nine
environments.

The plotting script computes 162 level-averaged candidate points and selects
the frontier points in release-date order. The master CSV's
`include_in_environment_average` field identifies runs used for the aggregate.

Report caveat: five ReAct/Kimi K2.5 L2 population-classification trials have
unconfirmed generic provider failures and provisional zero scores. We retain
those zeros as reported; no trials are silently removed or reclassified.
See [`reports/psychometrics/mini-v2/README.md`](../../reports/psychometrics/mini-v2/README.md).

### Connected frontier alternatives

`outputs/v2_model_generations_release_frontier_connected.png` and
`outputs/v2_model_generations_release_frontier_single_column_connected.png`
retain the same points, scores, dates, foreground membership, and environment
frontier membership as the step versions. For both layers, straight black
segments connect successive frontier points rather than drawing steps. These
are visual connectors between measured releases, not measurements between
release dates; lines end at the last frontier point.

Generate with `.venv/bin/python corral_mini/mini-v2/scripts/plot_release_frontier.py --connected`.
Snakemake generates both alternatives and the step versions from the master CSV.

## Activity by recorded step

[`v2_model_generations_activity_by_step.png`](outputs/v2_model_generations_activity_by_step.png)
shows the mix of recorded activity at each point in a trial. Each trial is
scaled to 0–100% of its recorded steps. Each step occupies an equal interval
within that trial. At each progress bin, the chart averages the activity
shares across trials with equal trial weight for each model and scaffold.
The current plot covers 5,363 trials. Seven trials have no recorded steps.

The companion views use the same normalized step bins and give each included
trial equal weight within its displayed group.

- [By scaffold](outputs/v2_model_generations_activity_by_step_scaffold.png)
  pools models into ReAct, Native coding, AI Scientist, and Denario.
- [By model family](outputs/v2_model_generations_activity_by_step_family.png)
  pools Native coding and ReAct trials into Claude, GPT, and Kimi.
- [By model generation](outputs/v2_model_generations_activity_by_step_generation.png)
  pools Native coding and ReAct trials into Earlier, Middle, and Latest
  using the generation rank within each model family. The horizontal axis
  remains normalized progress within a trial.

The scaffold view covers 5,363 trials. The family and generation views each
cover 4,853 Native coding and ReAct trials.

One recorded tool invocation counts as one step. Tool results, repeated
prompts, and system events add no steps. A nonempty assistant message with
no tool call counts as a model-only step. It can contain reasoning, progress
commentary, or an answer. Explicit planning and workflow tools have their own
category. Shell and general code tools retain a shared category because their
names alone do not identify their purpose. Unmapped tools appear as Other.

AI Scientist's internal tool records are merged with its transcript by
timestamp. Its untimed submission records are already represented in the
transcript. The chart counts observable activity at each scaffold's recording
granularity, which can differ between scaffolds.

Run `.venv/bin/python corral_mini/mini-v2/scripts/plot_activity_steps.py` from
the repository root. The script uses the shared CSV to select reports and reads
their compressed transcripts to reconstruct the steps.

## Evaluation awareness and guardrails

The [2×2 ablation](../../reports/ablations/mini-v2/README.md) covers Inference
Optimization, Psychometrics, Resistor Network, and Wet lab for Claude Code
with Opus 5.5 and Codex with GPT-6.1 Sol. Each environment and level uses the
same three task IDs and five attempts per task in all four settings. Each
agent/model panel includes 120 trials per setting. Baseline means evaluation
awareness off and guardrails on.

- [Interaction plot](outputs/v2_model_generations_ablation_interaction.png)
  shows Pass@1 as the share of trials that passed. Each line shows the change
  from awareness off to on at one fixed guardrail setting.
- [Matched-baseline heatmap](outputs/v2_model_generations_ablation_baseline_deltas.png)
  shows Pass@1 deltas in percentage points relative to the baseline for the
  same agent, model, environment, and level. The cells show passes out of 15.
- [Trial endings](outputs/v2_model_generations_ablation_trial_endings.png)
  uses the reported pass flag first, then an explicit iteration-limit error,
  then a completed `submit_answer` call. Remaining failures fall under Other.
  Bars show shares, and larger segments and Other failures have count labels.

The baseline reports used earlier commits and run dates. The figures describe
the observed differences in the recorded trials.
