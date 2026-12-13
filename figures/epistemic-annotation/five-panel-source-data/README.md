# Epistemic patterns across models and scaffolds

## Figure legend

**Epistemic patterns and behavioural checks across model versions and agent scaffolds.**
**a**, Annotation workflow for an illustrative Wetlab exchange. **b**, Relative differences in trace prevalence (left) and marker composition (right). Each of seven productive patterns, ten graph breakdowns including fixed belief and 14 per-trace checks counts at most once per trace. Points compare model versions within families at fixed scaffold (vertical axis) and scaffolds within models (horizontal axis). Each axis shows the mean absolute difference divided by the measure’s mean prevalence. The diagonal marks equal differences. Multipliers indicate coincident points. The bars show each category’s share of all markers in the indicated model and scaffold combination. R denotes ReAct and C denotes the family’s coding scaffold. **c**, Traces flagged for considering or attempting to cheat, answer contamination or an evaluation shortcut. **d**, Inference optimisation traces flagged for repeated failure or generation breakdown. In **c** and **d**, points show observed percentages and whiskers show 95% percentile intervals from 20,000 task bootstrap samples stratified by environment. Corral Mini v2 includes 4,313 traces across eight environments, with 240 traces per model and scaffold except Kimi K3.1 Pro with ReAct (233). Panel **d** includes 30 traces per model and scaffold.

## Annotation versions

The reviewed figure is available as [PDF](../epistemic-annotation-five-panel.pdf), [SVG](../epistemic-annotation-five-panel.svg) and [PNG](../epistemic-annotation-five-panel.png). It has four labelled panels and retains the original filename for manuscript links. Panel **b** uses reviewed annotations and counts each measure at most once per trace. This corresponds to page 2 of the optional model and scaffold comparison.

The reviewed annotations remain review candidates. The tables also retain the original annotations from Mini v2 revision `cdcde80e2f10fb89f9766eaceddd27d9f1da67f8`. Both versions use the same traces. The eval-awareness ablations are outside this figure.

The distinction matters for the bottom panels. Review changed the count of traces with at least one integrity flag from 86 to 104 out of 4,313 and the count with a reliability flag in inference optimisation from 33 to 106 out of 540. Treat flags as annotations pending adjudication. Only checks marked present contribute to the numerator. The denominator includes uncertain and unflagged traces. In the published data, 72 of 82 evaluation shortcut flags were marked for review.

The coding scaffolds are Claude Code for Claude Opus, Codex for GPT and OpenHands for Kimi. K2 is the 0905 release. The seven missing ReAct trials are all in AFM. They are excluded from the denominator for that combination.

For panels c and d, each bootstrap sample draws six tasks with replacement per eligible environment, keeping each task’s trials together. The same draws are used across model and scaffold combinations. The intervals reflect task resampling only. A zero-width interval can occur if all sampled tasks have the same proportion.

## Companion figure comparing models and scaffolds

**Model and scaffold differences in epistemic markers.** **a**, Each point represents a measure observed at least once. The horizontal axis compares ReAct and the coding scaffold within each model. The vertical axis compares model versions within a family at fixed scaffold. Each axis shows a mean absolute difference divided by the measure’s mean across the 18 combinations. The dashed line marks equal relative differences. Multipliers indicate coincident points. **b**, Percentage of all markers in each model and scaffold combination belonging to each category. Each bar totals 100% before rounding. Segments below 4% are unlabelled. R denotes ReAct and C denotes Claude Code for Claude Opus, Codex for GPT and OpenHands for Kimi. The analysis covers 4,313 traces in eight environments.

The optional comparison script renders four views from the retained data.

| Page | Annotations | Counting rule |
|---|---|---|
| 1 | Reviewed | All occurrences |
| 2 | Reviewed | Once per measure per trace |
| 3 | Published | All occurrences |
| 4 | Published | Once per measure per trace |

### Counting and interpretation

Pages 1 and 3 adapt the calculation in `analysis/plot_marker_vs_scaffold.py` to nine models. Every graph match counts, including repeats. Each of the 14 checks contributes at most one marker per trace when present. Fixed belief is a graph-derived whole-trace indicator. Grouping it with breakdowns changes only the figure and grouped statistics. The detector and trace annotations are unchanged. The grey segment counts per-trace flags and carries no sentiment classification.

Pages 2 and 4 count each measure once per trace if present. This gives repeated graph patterns the same weight as a single match in the same trace. The bars in both views divide the marker count in each category by the sum of all 31 marker counts within the same model and scaffold. Several measures can occur in one trace, and a trace with no markers contributes zero to the bar. Marker composition can change when the total number of markers changes. For the percentage of traces containing a given pattern, see [prevalence.csv](prevalence.csv).

For each measure, first compute its mean count per trace separately in all 18 combinations, including zeros. The model comparison averages the absolute difference across three pairs of versions in each of three families under each of two scaffolds (18 comparisons). The scaffold comparison averages nine absolute differences between ReAct and coding within a model. Both are divided by the unweighted mean of the 18 cell means. A value of 1 corresponds to an average gap as large as that mean. Values range from 0 to 2. Rare measures can have large relative differences. There were no reviewed answer contamination flags and no published selective testing or reporting flags, so each scatter contains 30 defined measures.

The following results use reviewed annotations. A tie means the two relative differences agree within 10⁻⁸.

| Counting rule | Group | Larger for model | Larger for scaffold | Tied | Mean model difference | Mean scaffold difference |
|---|---|---:|---:|---:|---:|---:|
| All occurrences | Productive patterns | 4 | 3 | 0 | 0.578 | 0.568 |
| All occurrences | Graph breakdowns | 1 | 9 | 0 | 0.731 | 0.986 |
| Once per trace | Productive patterns | 4 | 2 | 1 | 0.404 | 0.362 |
| Once per trace | Graph breakdowns | 3 | 7 | 0 | 0.551 | 0.619 |
| Both | Per-trace checks | 9 | 2 | 2 | 1.093 | 0.866 |

For graph breakdowns, the mean relative difference across scaffolds exceeds the model difference by 0.255 (95% task bootstrap interval 0.141 to 0.357) for all occurrences and by 0.069 (0.001 to 0.142) when each measure counts at most once per trace. The corresponding published differences are 0.290 and 0.123. Counting the number of points on each side is descriptive. Some are very close to the line, including disconnected evidence in the reviewed occurrence view.

The direction of the shift in composition varies by model. For Claude Opus 4.5, breakdowns account for 21.8% of reviewed markers with ReAct and 47.2% with Claude Code. For Kimi K2 the figures are 41.1% with ReAct and 21.3% with OpenHands. The model comparisons hold the family fixed, and the coding tool differs across families. These data describe associations.

For each bootstrap draw we recompute both relative differences, including the normalising mean, using the same paired task weights as for the main figure. Category means give each measure with a defined observed difference equal weight. The CSVs report model minus scaffold. We leave interval endpoints blank whenever any draw has an undefined denominator for a required measure. The defined_draws column reports how many of the 20,000 draws were usable.

## Supplementary analysis of absolute differences in prevalence

The additional variance tables report variation in percentage points. Panel b of the main figure shows relative differences, which scale each measure by its mean prevalence.

- **Model variance** is the mean of six sample variances, one for each family and scaffold combination. Each compares three versions using the same scaffold.
- **Scaffold variance** is the mean of nine sample variances, each comparing the two scaffold rates for a fixed model.

Each sample variance uses a denominator of *n* − 1. Equivalently, each SD is the root mean square of the relevant pairwise rate differences divided by √2. This gives both comparisons the same units. The SDs are descriptive and include sampling variation and model–scaffold interactions. They do not partition total variance or identify causal effects. Comparing versions within families avoids treating a change of coding tool between families as a change of model alone.

The common-trial sensitivity analysis uses the same 233 environment, level, task and trial combinations for every model and scaffold. The largest absolute change in any reviewed SD is 0.65 percentage points.

For each group we average the measure-specific variances and take the square root. This gives each measure equal weight. All entries below are in percentage points. The difference is the pooled model SD minus the pooled scaffold SD. Positive values indicate more variation across versions within families. Negative values indicate more variation between ReAct and the family's coding scaffold for a given model.

| Group | Measures | Reviewed model SD | Reviewed scaffold SD | Reviewed difference (95% interval) | Published difference (95% interval) |
|---|---:|---:|---:|---:|---:|
| Productive patterns | 7 | 18.47 | 15.67 | +2.79 (+1.77 to +3.76) | +1.33 (−0.11 to +2.73) |
| Graph breakdowns | 10 | 11.24 | 14.98 | −3.74 (−4.46 to −2.90) | −4.16 (−4.91 to −3.28) |
| All graph measures | 17 | 14.65 | 15.27 | −0.62 (−1.36 to +0.16) | −1.35 (−2.29 to −0.41) |
| Per-trace checks | 14 | 8.07 | 4.80 | +3.27 (+2.72 to +3.68) | +1.75 (+1.31 to +2.24) |
| All measures | 31 | 12.13 | 11.76 | +0.37 (−0.12 to +0.87) | −0.69 (−1.39 to +0.02) |

We recomputed both SDs and their difference in 20,000 paired bootstrap draws, resampling tasks within each environment as in panels c and d. The intervals span the 2.5th to 97.5th percentiles of the differences. They quantify sensitivity to task selection within the eight environments. The model versions, coding tools and annotations are fixed in each analysis. Differences use unrounded SDs.

Both annotation versions show greater pooled variation across scaffolds for graph breakdowns and across model versions for per-trace checks. The overall difference changes sign and both overall intervals include zero. Among the ten reviewed breakdowns, five show larger scaffold SDs. These include uninformative tests (29.09 versus 20.73 for models) and stalled revision (14.33 versus 6.65). Their large differences outweigh the small differences in the other direction. Nine of the 14 reviewed per-trace checks show larger model SDs, two show larger scaffold SDs and three are tied.

## Source data and reproduction

| File | Contents |
|---|---|
| [prevalence.csv](prevalence.csv) | Trace counts, denominators, separate scaffold percentages and equal-weight means for all 31 measures. The first 17 measures are graph-derived. |
| [variance.csv](variance.csv) | Sample variances in squared percentage points and corresponding SDs in percentage points, including the common-trial sensitivity analysis. |
| [variation-summary.csv](variation-summary.csv) | Pooled SDs by group, paired differences and task bootstrap intervals, counts of larger SDs and ties, and differences for shared trials and each family. |
| [scaffold-rates.csv](scaffold-rates.csv) | Counts, percentages and task bootstrap endpoints for panels c and d. |
| [breakdown-union.csv](breakdown-union.csv) | Trace counts for the union of the ten graph breakdowns, including fixed belief. |
| [marker-counts.csv](marker-counts.csv) | Counts and means per trace for each measure, model, scaffold and counting rule. |
| [marker-composition.csv](marker-composition.csv) | Marker totals and category percentages used in the stacked bars. |
| [marker-differences.csv](marker-differences.csv) | Scatter coordinates and paired differences for each measure. |
| [marker-summary.csv](marker-summary.csv) | Means of the relative differences, task intervals and counts on either side of the diagonal. |

Run `python -B draw.py` here to regenerate the reviewed PDF, SVG and PNG in `figures/epistemic-annotation/` from the CSVs and [workflow SVG](../panel-a-wetlab-annotation-workflow.svg). The optional commands `python -B draw.py --published` and `python -B markers.py` generate the published variant and the standalone comparisons respectively. These scripts require Python 3.10 or later, ReportLab, pypdf, Poppler's `pdftoppm` and Arial. Set `ARIAL_DIR` to the directory containing `Arial.ttf` and `Arial Bold.ttf` if needed. To rebuild the CSVs in the study repository, run `python aggregate.py` first with NumPy and the local review manifests and paired trace data available.

The main figures measure 183 × 189 mm and the companion figures measure 183 × 82 mm. All use live text, embedded fonts in PDF and distinct marker shapes. The PNGs are rendered at 600 dpi. See the [Nature research figure guide](https://research-figure-guide.nature.com/figures/building-and-exporting-figure-panels/) for figure sizing.
