# Rebuilding the Corral figures

Run the [Snakemake workflow](Snakefile) from the Corral root in the project environment.

```sh
python -m snakemake -s figures/Snakefile --cores 2
```

The default target, `paper_results`, builds the figures, tables and numerical snapshots and installs them in `corral-paper/`. It merges the estimates from the plots and Table S7 with the manuscript-only values and regenerates `corral-paper/generated/results_commands.tex`. The paper's validator checks the complete update in a temporary directory before any changes are installed.

Snakemake automatically creates `.corral/paper/results/results.json` and the matching Table S7 for numbers-only imports. Both files are disposable. Artwork goes directly from `figures/` to the temporary validation directory.

For a sibling checkout, append `--config paper_dir=../corral-paper`. To build the local files without a paper checkout, append `figures_only`. Add `--forceall` to repeat every calculation or `--dry-run` to see which steps are due.

[Figure 1](overview/) and [Extended Data Figure 1](extended-data-1/) are drawn by hand in SVG. The workflow renders their PDFs with [render_artwork.py](scripts/render_artwork.py).

The [scripts](scripts/) directory holds the shared data loader, paper installer and optional Figure 2 task-score exporter. [main_figure_results.py](scripts/main_figure_results.py) computes estimates for the main plots. [export_paper_results.py](scripts/export_paper_results.py) writes the figure snapshots and combines them for the paper’s LaTeX commands. Use the project environment or install the [tested dependencies](scripts/requirements.txt) with `python -m pip install -r figures/scripts/requirements.txt` in a Python 3.13 environment. Install Cairo with FreeType support and the regular and bold CMU Sans Serif OpenType fonts (cmunss.otf and cmunsx.otf). The artwork renderer was tested with Cairo 1.18.4. Extended Data uses the [original TrueType fonts](extended-data-1/fonts/) to preserve its text measurements.

From the Corral root, you can also check the existing paper or typeset it.

```sh
# Check saved artwork, pass metrics and paper exports offline.
python -m pytest figures/tests

# Rebuild in Corral and compare against the paper without writing to it.
python -m snakemake -s figures/Snakefile --cores 2 --forceall check_paper

# Refresh the paper and typeset the article and supplement.
make -C corral-paper

# Typeset the saved files offline.
make -C corral-paper pdf
```

The installer preserves the historical `fig5-evidence` filename for Figure 4. Set `HF_HUB_OFFLINE=1` after the first complete download to repeat the build from the Hugging Face cache.

## Coverage in the current paper

| Item | Entry point under `figures/` | Inputs |
| --- | --- | --- |
| Figure 1 | [scripts/render_artwork.py](scripts/render_artwork.py) | [Overview SVG](overview/fig1-overview.svg) |
| Figure 2 | [Performance figure](performance/performance_mini_v2.py) | Corral Mini v2 trials, task scores and release dates, checked against the Mini task definitions |
| Figure 3 | `epistemic-annotation/five-panel-source-data/draw.py` | Mini reports, annotations and the authored workflow SVG |
| Figure 4 and S4 | `hypothesis-falsification/scripts/refresh.py`, then `figure4.py` and `draw_by_agent.py` | Falsification annotations and simulations |
| Figure 5 | `epistemic-scaffold/scripts/feedback.py --pdf` | Matched Mini and REINS trials, annotations and replay comparisons |
| Extended Data Figure 1 | [scripts/render_artwork.py](scripts/render_artwork.py) | [Environment vignettes SVG](extended-data-1/environment-reasoning-vignettes-workflow-style.svg) |
| Figure S1 | `openalex/draw_publications.py` | Annual publication counts |
| Figure S2 and Table S6 | `epistemic-annotation/five-panel-source-data/draw_prevalence.py` and `table_prevalence.py` | Mini annotations by arm and environment |
| Figure S3 | `human-annotation/draw.py` | Human consensus and paired automated annotations |
| Figures S5 to S9 | `epistemic-scaffold/scripts/agent_appendix.py` | Regenerate task, graph, feedback and held-out prediction CSVs before plotting |
| Figures S10 and S11 | [mini-selection/draw.py](mini-selection/draw.py) | Replay the Mini v2 selection from the full reports, then compare costs, scores and ranks against the eligible pool |
| Figure S12 | [reviewer-family/draw.py](reviewer-family/draw.py) | Circuit Inference audit counts from Corral Annotation Bias |
| Figure S13 | [tool-verbosity/draw.py](tool-verbosity/draw.py) | Tool description levels and mean scores from the preprint evaluation reports |
| Tables S1 to S5 | `epistemic-annotation/five-panel-source-data/table_definitions.py` | Check all seven node types, 19 directed edge triples and the selected 31 indicator fields against the 5,400 graphs. Table S1 uses the pinned prompt text. Table S2 uses the permitted pairs. The [templates](epistemic-annotation/table-templates/) supply the layout, interpretations and TikZ diagrams. |
| Table S7 | `epistemic-scaffold/scripts/table_refusals.py` | Refused trials before task exclusions, checked against Figure S5 |

## Data

[figure_data.py](scripts/figure_data.py) pins the revisions of all eleven public Hugging Face datasets. It verifies files against published checksums or pinned SHA-256 digests. The full build reads the released inputs directly and regenerates the CSVs used by the plotting scripts. The figures require no private annotations or Hugging Face token.

| Dataset | DOI | Use |
| --- | --- | --- |
| [Environment tasks](https://huggingface.co/datasets/jablonkagroup/corral-environment-tasks) | [12948](https://doi.org/10.57967/hf/12948) | Validate the 54 Mini tasks and obtain the spectroscopy targets for the disclosure audit. |
| [Full-environment reports](https://huggingface.co/datasets/jablonkagroup/corral-full-envs-reports) | — | Full runs and replacement tasks, historical selection scores, manifest and token prices for Figures S10 and S11. |
| [Corral Mini v2](https://huggingface.co/datasets/jablonkagroup/corral-mini-v2) | [12939](https://doi.org/10.57967/hf/12939) | Match 7,320 attempts to reports, outcomes, costs, tool calls and feedback timing. |
| [Mini annotations](https://huggingface.co/datasets/jablonkagroup/corral-mini-annotations) | [12921](https://doi.org/10.57967/hf/12921) | Graphs, patterns and checks for 5,400 Mini trials. |
| [Epistemic Agent annotations](https://huggingface.co/datasets/jablonkagroup/corral-epistemic-agent-annotations) | [12922](https://doi.org/10.57967/hf/12922) | Annotations and content-filter flags for 1,620 attempts. |
| [Hypothesis falsification annotations](https://huggingface.co/datasets/jablonkagroup/corral-hypothesis-falsification-annotations) | [12924](https://doi.org/10.57967/hf/12924) | Ratings and matched controls for 300 intervention trials. |
| [Hypothesis falsification simulations](https://huggingface.co/datasets/jablonkagroup/corral-hypothesis-falsification-simulations) | [12950](https://doi.org/10.57967/hf/12950) | Evidence and challenge timing for 1,560 attempts, checked against 681,779 candidate comparisons. |
| [Human annotations](https://huggingface.co/datasets/jablonkagroup/corral-human-annotations) | [12946](https://doi.org/10.57967/hf/12946) | Consensus and reference graphs for 80 traces and 1,065 paired check ratings. |
| [Corral Annotation Bias](https://huggingface.co/datasets/jablonkagroup/corral-annotation-bias) | — | Incident and control counts from three reviewer-family pilots for Figure S12. |
| [Corral run reports](https://huggingface.co/datasets/jablonkagroup/corral_runs_reports) | [8337](https://doi.org/10.57967/hf/8337) | The 590 task and subtask reports used for Figure S13. |
| [Rise of AI scientists](https://huggingface.co/datasets/jablonkagroup/rise_ai_scientists) | [12949](https://doi.org/10.57967/hf/12949) | Annual OpenAlex publication counts for 2018–2026. |

The loader matches each annotation's `source_trial_id` to the report's `execution_id`, then verifies the model, scaffold, environment, task, level and repeat. Repeated runs can share a task ID and repeat number.

Run `python figures/reviewer-family/draw.py` to rebuild Figure S12 and [counts.csv](reviewer-family/counts.csv) from the dataset's `counts` configuration. It covers all three pilots, including the single-folder pilot for which only aggregate results are available. To refresh just the CSV, run `python figures/reviewer-family/refresh.py`.

### Selecting Corral Mini v2 (Figures S10 and S11)

Run `python figures/mini-selection/draw.py` from the Corral root, or run the `mini_selection` rule in the workflow. Add `--paper-dir corral-paper` to the Python command to install both figures and regenerate the manuscript commands together. The script downloads the small tables and JSON inputs from [the pinned release](https://huggingface.co/datasets/jablonkagroup/corral-full-envs-reports/tree/5641fdabb28367b5c5461da36d4425bf1a57889b). It needs neither local run archives nor an access token.

[selection.py](mini-selection/selection.py) checks all 7,140 trial records against the task totals. It replaces four obsolete orbit tasks and excludes four tasks with an unavailable student model. This leaves 6,860 trials on 196 tasks. The price calculation uses each trial's model, including Opus 4.7 on the four replacement AI Scientist tasks. The selector checks its 54 choices against both the manifest and the separately published task definitions.

- [Figure S10](mini-selection/mini_selection.pdf) and [level data](mini-selection/mini_selection.csv) show the eligible triples, the ties at the best rank, estimated costs and within-level correlations. The mean cost of the best triples is the expected cost of breaking each rank tie uniformly at random. The held-out check repeats selection without one model family at a time. A level counts once if any pair involving that family ties or reverses despite a full-level Pass⁵ gap of at least five percentage points.
- [Figure S11](mini-selection/mini_scores.pdf) and [scores](mini-selection/mini_scores.csv) use the same five trials per task for both comparisons. Each task contributes equally within a level and each level contributes equally to the overall mean. The 126 rows give results for seven configurations across 18 levels. The AI Scientist column groups both Opus versions under the original selection key.

For exact reproduction, the selector uses the original October `selection_pass_hat_5` values for the three coding harnesses in Circuit Inference. These used the all-five indicator, which differs from the plug-in estimate for 28 task–configuration pairs. The selector also retains the original calculation of the subset mean as the full mean plus the deviation. Floating-point differences can break ties in Molecular Simulation level 2 and Inorganic Qualitative Analysis level 3. Both the tie audit and the selection use [the same comparison keys](../scripts/corral_mini_common.py). For Figure S10c and Figure S11 we hold the released tasks fixed, use the Figure 2 estimators for every configuration and round means to 12 decimals before ranking. A constant full-level score has no defined correlation.

### Tool description verbosity

Run `python figures/tool-verbosity/draw.py` to regenerate Figure S13 as PDF and editable SVG, the [scores and report counts](tool-verbosity/scores.csv) and the [paper estimates](tool-verbosity/tool_verbosity.json). Append `--paper-dir corral-paper` to install this figure and refresh the manuscript commands.

The preprint means match all 20 model–environment configurations in [revision da75a60](https://huggingface.co/datasets/jablonkagroup/corral_runs_reports/tree/da75a60a70c1d9797f322a20ecedc61f49b7aa0c) plus the three wet-lab configurations in [revision a897bde](https://huggingface.co/datasets/jablonkagroup/corral_runs_reports/tree/a897bde85238ece4f888b3b80a5c447f704ff70b). Using the later revision throughout would include GPT-OSS-120B in AFM and change other reports. The [checksum manifest](tool-verbosity/SHA256SUMS) pins the 23 Parquet files. The script averages each report's `Average Score` with equal weight within each group and description level. Panel b subtracts each environment's brief mean from its workflow and comprehensive means.

## Reasoning graph definitions

The figure scripts use [the definitions from Corral main at `1fe2d9e031`](epistemic-annotation/five-panel-source-data/main_ontology.py). Table S1 prints the seven node definitions from that revision. Table S2 checks that the 19 directed combinations in the released Mini graphs match the permitted combinations exactly. These definitions also match the paper's cited revision `a7c91fcd08`.

[The graph reader](epistemic-annotation/five-panel-source-data/graph_rules.py) applies neutral precedence when a tool call received both test and neutral labels. It handles the historical `test_over_neutral` flag without changing the saved annotations. Human agreement retains neutral labels. Reasoning measures exclude neutral actions and their flagged tool outputs. Evidence can inform a later test directly. Figure 5e and Figure S7 count a judgement-led follow-up only when an interpretation leads to another test that yields evidence.

Prevalence estimates use the reviewed pattern counts from Hugging Face. The build never reruns the annotator. To check the saved definitions against a local copy of the pinned source, run the following command from the Corral root.

```sh
python figures/epistemic-annotation/five-panel-source-data/snapshot_ontology.py \
  /path/to/pinned-corral/src/corral/epistemic_analysis --check
```

## Repeated-attempt metrics

[pass_metrics.py](scripts/pass_metrics.py) implements the Figure 2 estimates. Within each task, model and scaffold, let `p` be the number of successes divided by five. Pass@k is the probability of at least one success in k independent attempts, `1 - (1 - p)**k`. Pass^k is the probability of k successes, `p**k`. Compute both before averaging over tasks. Environment, difficulty level and task ID together identify a task. Keep intervention conditions separate.

Figure S5 applies the same estimates for k = 1 through 5, including tasks with refusals. The two measures agree at k = 1. Its filled sectors show observed outcomes. Trial annotations, fractions conditional on a submission or an observation, and replay counts retain their original denominators in Figures 3–5 and S2–S9.

## Figure 2

Run the following command from the Corral checkout to write [the PDF](performance/fig2-performance.pdf), [the editable SVG](performance/fig2-performance.svg) and [the numerical results](performance/performance.json).

```sh
python figures/performance/performance_mini_v2.py
```

To refresh just Figure 2 in a paper checkout, run `python figures/performance/performance_mini_v2.py --paper-dir corral-paper`. This installs the PDF and SVG, replaces the `performance` entries in `results/results.json` and regenerates `generated/results_commands.tex`. Other figures and commands stay in place.

Figure 2 uses [the shared main figure exporter](scripts/main_figure_results.py) alongside Figures 3–5. Both the single-figure command and the full build pass the same measurements to the plotting and export functions. The result IDs retain the `performance.` prefix for compatibility with the manuscript.

Figure 2a uses the same four shaded headings and environment order as [Figure 1c](overview/fig1-overview.svg). The gaps between headings extend through the heatmap. Keep `ENVIRONMENT_GROUPS` in [the Figure 2 script](performance/performance_mini_v2.py) in sync with the overview when changing this order. Tasks within each environment are ranked by mean success across rows.

Figures 2, 3 and 5 use open teal circles for ReAct, berry squares for native coding, borderless yellow diamonds for AI Scientist and purple plus signs for Denario. Figures S2 and S5 use the same scaffold colours for bars and task symbols. The [shared style](epistemic-annotation/five-panel-source-data/figure_style.py) defines the baseline markers, row shading and teal heatmap scale. The [research scaffold styles](epistemic-annotation/five-panel-source-data/scientist_baselines.py) define the diamond and plus. In Figure 2b, headings identify the model families and filled and open circles distinguish the two success measures.

The export includes the trial counts, model and scaffold averages, family records and gaps, fitted slopes, environment trends and scaffold differences. Figure 2 and its Results section use all 54 tasks. The export also retains the earlier 48-task Opus 4.7 comparison of costs, token use and reliability, which excludes AFM. The observed-count preview cannot publish paper results.

The renderer calls [the task score exporter](scripts/export_task_scores.py) in memory. It downloads the pinned releases through the shared Hugging Face loader or uses the verified local cache. The key for a task includes the environment, level and task ID, since task IDs recur across levels. Each of the 20 model and scaffold combinations covers all 54 tasks, including the earliest Kimi retrosynthesis runs and both research scaffolds on Opus 4.7. The figure excludes REINS.

Panel a shows actual successes out of five. For panels b–d the default uses the Results estimates `1 - (1 - p)^5` and `p^5` for each task before averaging, where `p` is the observed success fraction. Panel b selects the higher ReAct or native coding mean separately for each metric and tracks the family record. Panel c fits annual changes across all nine models within each environment. Panel d compares each scaffold with ReAct on the same second-generation model. Use `--estimator observed --output-dir /tmp/corral-observed` to compare with the earlier any-success and all-success indicators without replacing the paper version.

## Main figures

- **Figure 2** — Run `python figures/scripts/export_task_scores.py > /tmp/mini_v2_task_scores.csv` to export the 1,080 scores on demand. Each of the 20 model and scaffold combinations covers 54 tasks across nine environments. The exporter checks the three pass metrics against all five trials. The export includes the Opus 4.7 AI Scientist and Denario arms on AFM.
- **Figure 3** — The main annotation analysis uses all 5,400 Mini attempts. The crossed comparisons use ReAct and native coding for all nine models. Panel c fits separate least-squares lines for Pass@5 and warrant (the fraction of individual traces without a reasoning breakdown) against release date. The numerical export also includes Pass⁵. Each model contributes one observation per measure, averaging ReAct and native coding equally. Slopes are percentage points per year (365.25 days). AI Scientist and Denario appear separately for Opus 4.7. The environment prevalence table pools 600 traces per environment.
- **Figure 4** — Run `python figures/hypothesis-falsification/scripts/refresh.py` before `figure4.py` to refresh the offline tables. The first three rows of panels a and b describe individual trials. The last row shows Pass@5 averaged over six tasks for each of five model and scaffold combinations. The numerical export also includes the pooled estimate. The refresh checks the recorded candidate comparisons and first differences against the released trial classifications. It uses the published simulator outputs. The timing curve uses contradicted mixture submissions.
- **Figure 5** — We ran REINS (Review of Evidence and Inferential Support) on six models. The source data use the identifier `epistemic`. In panel c, we exclude a task from all three scaffolds for Claude Opus 5.5 if we classified any of its attempts as a refusal. This leaves 27 tasks for Opus 5.5 and all 54 for each other model. We average the paired Pass⁵ differences within each model and weight the six model means equally. The same exclusions apply to every bootstrap draw. The [Figure 5 script](epistemic-scaffold/scripts/feedback.py) writes the [excluded tasks and refusal counts](epistemic-scaffold/data/agent_refusal_exclusions.csv) on each rebuild. The supplementary success curves include all attempts. The 16 content filters before the first assistant turn have zero scores and no graph. Graph statistics use the 1,604 annotated REINS attempts and the matching comparison arms. The estimates average defined trial fractions by task and then by model. Variance shares are sequential reductions in residual variance in the displayed order, which allows for missing annotations. For older graphs without dispatch metadata, a recorded test must have an explicit edge to a later tool observation. The submission panel uses the same replay conditions as Figure 4 for the six shared models.

### Rebuild Figure 5 alone

From the Corral root, run the following command in the project environment.

```sh
python figures/epistemic-scaffold/scripts/feedback.py --pdf
```

The script draws panels a–g together and writes `epistemic-scaffold/scaffold-and-trial-feedback.pdf` and its SVG alongside the script directory. It reads the pinned Mini v2 reports, Mini annotations, Epistemic agent annotations and hypothesis falsification simulations from Hugging Face. The build needs neither pre-rendered panels nor local replay tables.

Panel g selects submitted answers for which the replay identified a single correct candidate. For each environment and scaffold, the error rate is the number of incorrect submissions divided by all selected submissions across the six models. The script exports the underlying counts by model, including unanswered trials in a separate column, to [feedback_evidence.csv](epistemic-scaffold/data/feedback_evidence.csv).

### Check Figure 5d on held-out repeats (Figure S9)

Run `python figures/epistemic-scaffold/scripts/agent_appendix.py` to refit the models from the pinned releases and rebuild Figures S5–S9. To redraw [Figure S9](epistemic-scaffold/agent_prediction.pdf) offline from its saved CSVs, run `python figures/epistemic-scaffold/scripts/draw_prediction.py`. Add `--paper-dir corral-paper` to either command to update the paper's graphics and numerical commands.

[Figure 5d and S9 share the trial scores and design matrices](epistemic-scaffold/scripts/metrics.py). [The validation](epistemic-scaffold/scripts/agent_data.py) holds out each repeat index across all tasks, models and scaffolds together. Each of the 4,844 annotated trials is scored once. The check measures prediction on another run of a known task. It cannot establish performance on unseen tasks or the causal effect of a scaffold.

In [agent_prediction.csv](epistemic-scaffold/data/agent_prediction.csv), `fitted` sums the unrounded Figure 5d shares. The `pooled` column gives `100 × (1 − SSE_model / SSE_mean)`, summing squared errors across folds before division. Each fold uses its own training mean. The five factor columns show signed changes in this score in percentage points, in Figure 5d order. The repeat columns give individual fold scores. [agent_calibration.csv](epistemic-scaffold/data/agent_calibration.csv) reports observed and predicted means on the original score scale by prediction decile. We retain negative linear predictions in both calculations.

### Refusals in Figure S5 and Table S7

[sources.py](epistemic-scaffold/scripts/sources.py) counts each refused trial once. It combines provider refusals and content filters with one reviewed Claude Opus 5.5 ReAct trial in Circuit Inference. That trial exhausted its interaction budget after 44 empty replies without a provider stop reason. The script verifies this trial against the released trace and preserves the original provider flags.

Figure S5 uses one red ring per task and scaffold with at least one refusal. Table S7 sums the individual refused trials by model, scaffold and environment. Both use all attempts before the Figure 5c exclusions. [The task counts](epistemic-scaffold/data/agent_refusals.csv) and [the reviewed trial](epistemic-scaffold/data/agent_react_flags.csv) document the calculation. The build compares Figure S5 with Table S7 in every model, scaffold and environment cell. In this release 40 rings represent 113 refused trials.

## Additional figures

The paper installer copies both cost plots to `corral-paper/figures/cost-frontier/`. The [best-agent plot](cost-frontier/pass5-vs-trace-cost-best-agent-per-release.pdf) selects the highest mean Pass⁵ per model, breaking ties by lower cost. The [average plot](cost-frontier/average-across-agents.pdf) weights that model's scaffolds equally for both cost and Pass⁵. Both use the mean cost of one trace on the horizontal axis.

Both Pass⁵ cost plots use the 5,400 Mini trials across 20 model and scaffold combinations. They include ReAct and native coding for every release, plus AI Scientist and Denario for Opus 4.7. They exclude REINS before selecting the best agent or averaging across agents.

The [OpenAlex directory](openalex/) holds the query, calculation and plotting scripts for Figure S1. The figure build reads the pinned annual Parquet shard and writes `openalex/yearly_counts.csv` for inspection. Running the live OpenAlex query is optional. Human agreement uses the paired graphs and message maps from the human annotation release. The spectroscopy audit reads the Mini task definitions from the environment release. Static artwork, fonts and the separate Figure 1 and Figure 2 manuscript layouts are outside the datasets.
