# Rebuilding the Corral figures

From the repository root, run the following command in the project environment.

```sh
python figures/scripts/rebuild.py
```

The default build writes the data-driven figures, tables and numerical snapshots in their own directories under `figures/`. [Figure 1](overview/) and [Extended Data Figure 1](extended-data-1/) are supplied as finished artwork. Keep each illustration’s SVG and PDF together.

The [scripts](scripts/) directory holds the shared data loader, build command, paper installer and optional Figure 2 task-score exporter. Use the project environment or install the [tested dependencies](scripts/requirements.txt) with `python -m pip install -r figures/scripts/requirements.txt` in a Python 3.13 environment. The plots use CMU Sans Serif.

With the paper checkout available, use one of these commands from the Corral root.

```sh
# Rebuild in Corral and compare against the paper without writing to it.
python figures/scripts/rebuild.py --paper-dir corral-paper --check

# Rebuild, validate the staged files, install the changed assets and typeset the PDFs.
python figures/scripts/rebuild.py --paper-dir corral-paper
make -C corral-paper pdf
```

The paper path can also point to a sibling checkout. The installer uses the paper's validator to check the figure hashes, numerical commands and table paths before writing. It preserves paper-only results, captions and prose. It keeps the historical `fig5-evidence` filename for Figure 4. Set `HF_HUB_OFFLINE=1` after the first complete download to repeat the build from the Hugging Face cache.

## Coverage in the current paper

| Item | Entry point under `figures/` | Inputs |
| --- | --- | --- |
| Figure 1 | [Overview artwork](overview/) | The installer copies the authored SVG and PDF unchanged. |
| Figure 2 | [Performance figure](performance/performance_mini_v2.py) | Corral Mini v2 trials, task scores and release dates, checked against the Mini task definitions |
| Figure 3 | `epistemic-annotation/five-panel-source-data/draw.py` | Mini reports, annotations and the authored workflow SVG |
| Figure 4 and S8 | `hypothesis-falsification/scripts/refresh.py`, then `figure4.py` and `draw_by_agent.py` | Falsification annotations and simulations |
| Figure 5 | `epistemic-scaffold/scripts/feedback.py --pdf` | Matched Mini and Epistemic trials, annotations and replay comparisons |
| Extended Data Figure 1 | [SVG and PDF](extended-data-1/) | The installer copies the authored artwork unchanged. |
| Figure S1 | `openalex/draw_publications.py` | Annual publication counts |
| Figure S2 and Table S6 | `epistemic-annotation/five-panel-source-data/draw_prevalence.py` and `table_prevalence.py` | Mini annotations by arm and environment |
| Figure S3 | `human-annotation/draw.py` | Human consensus and paired automated annotations |
| Figures S4 to S7 | `epistemic-scaffold/scripts/agent_appendix.py` | Regenerate task, graph and feedback CSVs before plotting |
| Tables S1 to S5 | `epistemic-annotation/five-panel-source-data/table_definitions.py` | Check all seven node types, 19 directed edge triples and the selected 31 indicator fields against the 5,400 graphs. Table S1 uses the pinned prompt text. Table S2 uses the permitted pairs. The [templates](epistemic-annotation/table-templates/) supply the layout, interpretations and TikZ diagrams. |
| Table S7 | `epistemic-scaffold/scripts/table_refusals.py` | Refused trials before task exclusions, checked against Figure S4 |

## Data

[figure_data.py](scripts/figure_data.py) pins all eight public Hugging Face releases. It verifies the files against their published checksums or, for the annual publication counts, a pinned SHA-256 digest. The full build reads the released inputs directly and regenerates the CSVs used by the plotting scripts. All data come from Hugging Face. The default build needs no second checkout, private annotations or Hugging Face token.

| Dataset | DOI | Use |
| --- | --- | --- |
| [Environment tasks](https://huggingface.co/datasets/jablonkagroup/corral-environment-tasks) | [12948](https://doi.org/10.57967/hf/12948) | Validate the 54 Mini tasks and obtain the spectroscopy targets for the disclosure audit. |
| [Corral Mini v2](https://huggingface.co/datasets/jablonkagroup/corral-mini-v2) | [12939](https://doi.org/10.57967/hf/12939) | Match 7,320 attempts to reports, outcomes, costs, tool calls and feedback timing. |
| [Mini annotations](https://huggingface.co/datasets/jablonkagroup/corral-mini-annotations) | [12921](https://doi.org/10.57967/hf/12921) | Graphs, patterns and checks for 5,400 Mini trials. |
| [Epistemic Agent annotations](https://huggingface.co/datasets/jablonkagroup/corral-epistemic-agent-annotations) | [12922](https://doi.org/10.57967/hf/12922) | Annotations and content-filter flags for 1,620 attempts. |
| [Hypothesis falsification annotations](https://huggingface.co/datasets/jablonkagroup/corral-hypothesis-falsification-annotations) | [12924](https://doi.org/10.57967/hf/12924) | Ratings and matched controls for 300 intervention trials. |
| [Hypothesis falsification simulations](https://huggingface.co/datasets/jablonkagroup/corral-hypothesis-falsification-simulations) | [12950](https://doi.org/10.57967/hf/12950) | Evidence and challenge timing for 1,560 attempts, checked against 681,779 candidate comparisons. |
| [Human annotations](https://huggingface.co/datasets/jablonkagroup/corral-human-annotations) | [12946](https://doi.org/10.57967/hf/12946) | Consensus and reference graphs for 80 traces and 1,065 paired check ratings. |
| [Rise of AI scientists](https://huggingface.co/datasets/jablonkagroup/rise_ai_scientists) | [12949](https://doi.org/10.57967/hf/12949) | Annual OpenAlex publication counts for 2018–2026. |

The loader matches each annotation's `source_trial_id` to the report's `execution_id`, then verifies the model, scaffold, environment, task, level and repeat. Repeated runs can share a task ID and repeat number.

## Reasoning graph definitions

The figure scripts use [the definitions from Corral main at `1fe2d9e031`](epistemic-annotation/five-panel-source-data/main_ontology.py). Table S1 prints the seven node definitions from that revision. Table S2 checks that the 19 directed combinations in the released Mini graphs match the permitted combinations exactly. These definitions also match the paper's cited revision `a7c91fcd08`.

[The graph reader](epistemic-annotation/five-panel-source-data/graph_rules.py) applies neutral precedence when a tool call received both test and neutral labels. It handles the historical `test_over_neutral` flag without changing the saved annotations. Human agreement retains neutral labels. Reasoning measures exclude neutral actions and their flagged tool outputs. Evidence can inform a later test directly. Figure 5e and Figure S6 count a judgement-led follow-up only when an interpretation leads to another test that yields evidence.

Prevalence estimates use the reviewed pattern counts from Hugging Face. The build never reruns the annotator. To check the saved definitions against a local copy of the pinned source, run the following command from the Corral root.

```sh
python figures/epistemic-annotation/five-panel-source-data/snapshot_ontology.py \
  /path/to/pinned-corral/src/corral/epistemic_analysis --check
```

## Figure 2

Run the following command from the Corral checkout to write [the PDF](performance/fig2-performance.pdf), [the editable SVG](performance/fig2-performance.svg) and [the numerical results](performance/performance.json).

```sh
python figures/performance/performance_mini_v2.py
```

To refresh just Figure 2 in a paper checkout, run `python figures/performance/performance_mini_v2.py --paper-dir corral-paper`. This installs the PDF and SVG, replaces the `performance` entries in `results/results.json` and regenerates `generated/results_commands.tex`. Other figures and commands stay in place.

Figure 2 uses [the shared main figure exporter](../scripts/main_figure_results.py) alongside Figures 3–5. Both the single-figure command and the full build pass the same measurements to the plotting and export functions. The result IDs retain the `performance.` prefix for compatibility with the manuscript.

Figures 2, 3 and 5 use open teal circles for ReAct, berry squares for native coding, borderless yellow diamonds for AI Scientist and purple plus signs for Denario. Figures S2 and S4 use the same scaffold colours for bars and task symbols. The [shared style](epistemic-annotation/five-panel-source-data/figure_style.py) defines the baseline markers, row shading and teal heatmap scale. The [research scaffold styles](epistemic-annotation/five-panel-source-data/scientist_baselines.py) define the diamond and plus. In Figure 2b, headings identify the model families and filled and open circles distinguish the two success measures.

The export includes the trial counts, model and scaffold averages, family records and gaps, fitted slopes, environment trends and scaffold differences. Figure 2 and its Results section use all 54 tasks. The export also retains the earlier 48-task Opus 4.7 comparison of costs, token use and reliability, which excludes AFM. The observed-count preview cannot publish paper results.

The renderer calls [the task score exporter](scripts/export_task_scores.py) in memory. It downloads the pinned releases through the shared Hugging Face loader or uses the verified local cache. The key for a task includes the environment, level and task ID, since task IDs recur across levels. Each of the 20 model and scaffold combinations covers all 54 tasks, including the earliest Kimi retrosynthesis runs and both research scaffolds on Opus 4.7. The figure excludes the Epistemic scaffold.

Panel a shows actual successes out of five. For panels b–d the default uses the Results estimates `1 - (1 - p)^5` and `p^5` for each task before averaging, where `p` is the observed success fraction. Panel b selects the higher ReAct or native coding mean separately for each metric and tracks the family record. Panel c fits annual changes across all nine models within each environment. Panel d compares each scaffold with ReAct on the same second-generation model. Use `--estimator observed --output-dir /tmp/corral-observed` to compare with the earlier any-success and all-success indicators without replacing the paper version.

## Main figures

- **Figure 2** — Run `python figures/scripts/export_task_scores.py > /tmp/mini_v2_task_scores.csv` to export the 1,080 scores on demand. Each of the 20 model and scaffold combinations covers 54 tasks across nine environments. The exporter checks the three pass metrics against all five trials. The export includes the Opus 4.7 AI Scientist and Denario arms on AFM.
- **Figure 3** — The main annotation analysis uses all 5,400 Mini attempts. The crossed comparisons use ReAct and native coding for all nine models. Panel c fits separate least-squares lines for Pass@1 and warranted reasoning against release date. Each model contributes one observation per measure, averaging ReAct and native coding equally. Slopes are percentage points per year (365.25 days). AI Scientist and Denario appear separately for Opus 4.7. The environment prevalence table pools 600 traces per environment.
- **Figure 4** — Run `python figures/hypothesis-falsification/scripts/refresh.py` before `figure4.py` to refresh the offline tables. The refresh checks the recorded candidate comparisons and first differences against the released trial classifications. It uses the published simulator outputs. The timing curve uses contradicted mixture submissions.
- **Figure 5** — The Epistemic scaffold was run on six models. In panel c, we exclude a task from all three scaffolds for Claude Opus 5.5 if we classified any of its attempts as a refusal. This leaves 27 tasks for Opus 5.5 and all 54 for each other model. We average the paired Pass⁵ differences within each model and weight the six model means equally. The same exclusions apply to every bootstrap draw. The [Figure 5 script](epistemic-scaffold/scripts/feedback.py) writes the [excluded tasks and refusal counts](epistemic-scaffold/data/agent_refusal_exclusions.csv) on each rebuild. The supplementary success curves include all attempts. The 16 content filters before the first assistant turn have zero scores and no graph. Graph statistics use the 1,604 annotated Epistemic attempts and the matching comparison arms. The estimates average defined trial fractions by task and then by model. Variance shares are sequential reductions in residual variance in the displayed order, which allows for missing annotations. For older graphs without dispatch metadata, a recorded test must have an explicit edge to a later tool observation. The submission panel uses the same replay conditions as Figure 4 for the six shared models.

### Rebuild Figure 5 alone

From the Corral root, run the following command in the project environment.

```sh
python figures/epistemic-scaffold/scripts/feedback.py --pdf
```

The script draws panels a–g together and writes `epistemic-scaffold/scaffold-and-trial-feedback.pdf` and its SVG alongside the script directory. It reads the pinned Mini v2 reports, Mini annotations, Epistemic agent annotations and hypothesis falsification simulations from Hugging Face. The build needs neither pre-rendered panels nor local replay tables.

Panel g selects submitted answers for which the replay identified a single correct candidate. For each environment and scaffold, the error rate is the number of incorrect submissions divided by all selected submissions across the six models. The script exports the underlying counts by model, including unanswered trials in a separate column, to [feedback_evidence.csv](epistemic-scaffold/data/feedback_evidence.csv).

### Refusals in Figure S4 and Table S7

[sources.py](epistemic-scaffold/scripts/sources.py) counts each refused trial once. It combines provider refusals and content filters with one reviewed Claude Opus 5.5 ReAct trial in Circuit Inference. That trial exhausted its interaction budget after 44 empty replies without a provider stop reason. The script verifies this trial against the released trace and preserves the original provider flags.

Figure S4 uses one red ring per task and scaffold with at least one refusal. Table S7 sums the individual refused trials by model, scaffold and environment. Both use all attempts before the Figure 5c exclusions. [The task counts](epistemic-scaffold/data/agent_refusals.csv) and [the reviewed trial](epistemic-scaffold/data/agent_react_flags.csv) document the calculation. The build compares S4 with S7 in every model, scaffold and environment cell. In this release 40 rings represent 113 refused trials.

## Additional figures

Both Pass⁵ cost plots use the 5,400 Mini trials across 20 model and scaffold combinations. They include ReAct and native coding for every release, plus AI Scientist and Denario for Opus 4.7. They exclude the Epistemic scaffold before selecting the best agent or averaging across agents.

The publication trend reads the annual Parquet shard and writes `openalex/yearly_counts.csv` for inspection. Human agreement uses the paired graphs and message maps from the human annotation release. The spectroscopy audit reads the Mini task definitions from the environment release. Static artwork, fonts and the separate Figure 1 and Figure 2 manuscript layouts are outside the datasets.
