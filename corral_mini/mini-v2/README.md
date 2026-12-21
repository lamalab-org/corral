# CORRAL mini-v2 plots

From the repository root, regenerate the master CSV and all workflow plots:

```bash
.venv/bin/snakemake --snakefile corral_mini/mini-v2/Snakefile --cores 1
```

Force a complete rebuild with `--forceall`; preview work with `--dry-run`.
The workflow tracks report indexes, the activity and ablation plots' compressed trial
reports, scripts, the v2 manifest, and dependency definitions. It uses the
same Python interpreter as Snakemake.
Snakemake is already a project dependency; lama-aesthetics is declared in the
`irt` extra.

| Location | Contents |
|---|---|
| `scripts/common.py` | Model and environment names, generation order, colors, styles, report loading, averaging, filenames, PNG export |
| `scripts/export_plot_data.py` | Combine the report indexes into the master CSV, keeping levels separate |
| `scripts/plot_environment_trajectories.py` | Compact Pass@5 overview with environment columns and generation trajectories |
| `scripts/plot_level_dumbbells.py` | Lower versus higher level Pass@5 and Pass⁵ by environment, scaffold, and generation |
| `scripts/plot_taxonomy_dots.py` | Taxonomy-ordered individual Pass@5 and Pass⁵ dots for all generations, keeping levels separate |
| `scripts/plot_scaffold_score_dots.py` | Pass@5 and Pass⁵ for selected models and scaffolds, with shaded, environment mean line, and mean-centered versions |
| `scripts/plot_performance_tables.py` | Pass@5 and Pass⁵ score tables across the nine environments, omitting the AFM-only Opus 5.5 AI Scientist row |
| `scripts/plot_run_coverage.py` | Coverage and estimated token cost by model, agent, and environment |
| `scripts/plot_experiment_costs.py` | Coverage, tokens, trial time, estimated cost, and interaction totals for Corral-Full, Corral-Mini, and ablations |
| `scripts/plot_experiment_performance.py` | Environment and trial counts, Pass@1, Pass@5, and Pass⁵ by model and scaffold within each experiment |
| `scripts/plot_agent_environment_activity.py` | Tool and LLM calls, recorded steps, and trial hours by agent and environment |
| `scripts/plot_release_frontier.py` | Pass@5 versus public release date: two-panel and single-column versions with faint per-environment frontiers |
| `data/model_release_dates.csv` | Vendor-sourced model release dates, labels, and date caveats |
| `scripts/plot_research_agents.py` | AI Scientist, Denario, and the best Opus 4.7 coding scaffold by environment and metric |
| `scripts/plot_scaffold_slopes.py` | Opus 4.7 Pass@5 across four scaffolds, with example and all-environment views |
| `scripts/plot_activity_steps.py` | Activity shares by model–scaffold pair, scaffold, model family, and model generation |
| `scripts/plot_ablations.py` | Pass@1 interactions, changes from matched baselines, and trial endings for the 2×2 ablation |
| `outputs/` | Workflow figures, a shared CSV of run-level scores, and standalone analysis outputs |
| `image_log.md` | Figure definitions, agent mappings, weighting, and missing-data notes |

Figures use lama-aesthetics at two-column width, except the release-frontier
overlay, which uses `ONE_COL_WIDTH`. Family-colored figures
use OpenAI `#A1C181`, Claude `#86BBD8`, and Kimi `#CF4D6F`, with solid lines
and circle markers. The compact trajectory overview uses solid/filled marks
for Native coding and dashed/open marks for ReAct; the release plot fills
frontier points and leaves other points open. Shared settings live in
`scripts/common.py`.

Figures are exported as PNG. The level comparison also exports a PDF. To
enable PDF export for figures that use the shared default, uncomment its export
line in `scripts/common.py`.

Inputs remain under `reports/<environment>/mini-v2/`; no Hugging Face download
is required. Legacy subset-selection and full-versus-mini comparison figures
remain in `corral_mini/figures/` with their existing scripts.

## One CSV for every plot

[`outputs/mini_v2_plot_data.csv`](outputs/mini_v2_plot_data.csv) is the shared
input for the workflow plots. The core score plots compute aggregates from
it at render time. The activity plot reads transcripts from its report paths.
The ablation plots use its matched Mini v2 baseline reports and the archives
under `reports/ablations/mini-v2/`.
The coverage plot joins the CSV to the run indexes for token counts and uses
the [reference API rates](data/model_token_prices.csv) to estimate cost.
The experiment comparison reads the archived October indexes from Git at
`d2882940c` for Corral-Full, the Mini v2 trial indexes for Corral-Mini, and
records for the ablation runs.
The interactions in the experiment comparison and agent activity figure and
CSV also use archived October transcripts. Their Git LFS objects must be
available locally.
The CSV has 360 rows and 5,400 trials across all nine
environments, with one row per environment × level × agent × model. The
generation figures use the 324 Native coding and ReAct runs. The research-agent
figure uses all 20 AI Scientist runs and 16 Denario runs. AFM has AI Scientist
results with Opus 4.7 and Opus 5.5. Eight task-matched runs retain their
original Mini v1 run IDs. Denario covers the other eight environments.

The three score columns are `pass_at_1`, `pass_at_5`, and `pass_pow_5` (Pass⁵).
All are fractions in [0, 1]; multiply by 100 for percentages. Other columns
include environment labels, model family, agent, panel labels, model IDs,
generation order/labels, public release dates and source URLs, colors,
task/trial/pass/error counts, and report
provenance. `include_in_environment_average` flags the Native coding and ReAct
runs used to compute family averages over all nine environments.

For example, in pandas:

```python
import pandas as pd

df = pd.read_csv("corral_mini/mini-v2/outputs/mini_v2_plot_data.csv")
metrics = ["pass_at_1", "pass_at_5", "pass_pow_5"]
keys = ["family", "agent", "panel", "model", "generation"]

# Average the two levels equally for each environment.
by_environment = df.groupby(["environment", *keys])[metrics].mean()

# Overall plot: same nine environments for every family and generation.
shared = df[df["include_in_environment_average"]]
overall = shared.groupby(["environment", *keys])[metrics].mean()
overall = overall.groupby(keys)[metrics].mean()
```

The plotting scripts also accept `--data /path/to/mini_v2_plot_data.csv`.
Once exported, this CSV is sufficient to regenerate the core score plots directly.
To export only the CSV:

```bash
.venv/bin/python corral_mini/mini-v2/scripts/export_plot_data.py
```

## Submission evidence by model release

The [release plot](outputs/v2_model_generations_submission_evidence_by_release.png)
and [trial data](outputs/v2_model_generations_submission_evidence_by_release.csv)
use the December 8 revised graph export from the
[Corral annotations dataset](https://huggingface.co/datasets/MrtinoRG/corral-annotations/tree/cdcde80e2f10fb89f9766eaceddd27d9f1da67f8/corral-mini/20261208-reannotated).
This analysis runs separately from the local-report workflow. Download
`traces.jsonl` and both configurations under `parquet/` from the revised export.

```bash
.venv/bin/python corral_mini/mini-v2/scripts/plot_submission_evidence.py \
  --parquet-export /path/to/corral-mini/20261208-reannotated
```

Run the same script without arguments to redraw the figure from the existing
trial data. Add `--average-scaffolds` for the
[single-panel average](outputs/v2_model_generations_submission_evidence_by_release_scaffold_average.png)
or `--by-family` for [one panel per model family](outputs/v2_model_generations_submission_evidence_by_release_scaffold_average_by_family.png).
Both layouts give Native coding and ReAct equal weight and show point estimates.
Run it with `--pass-pow-5` to draw the all-five version without
standard deviation bars. The historical December 7 export remains readable
using `--archive completed-graphs.tar.zst --trace-index traces.jsonl` with
`zstd` available.

## Scientific-support verdicts from traces and annotations

The [combined audit](outputs/scientific_support/traces.csv) emits one verdict
per Mini v2 execution. The summaries group verdicts by
[environment](outputs/scientific_support/by_environment.csv) and
[model and scaffold](outputs/scientific_support/by_model_scaffold.csv).
Each row retains the domain check, the reason for the combined verdict, the
validation message indices, graph identity, and behavioral review flags.

| Verdict | Rule |
|---|---|
| Supported | The submitted candidate passes the implemented deterministic check, a matching validation result appears before submission, and an annotation path links that tool result to a final claim. The behavioral checks are complete, with no relevant present or uncertain flag, and the graph shows no contradiction of a retained hypothesis. |
| Insufficiently supported | A deterministic check rejects the candidate on the observed evidence or a public requirement. |
| Unassessable | The implemented checks cannot establish support or a deterministic rejection, a required witness or annotation is missing, or an annotation concern needs review. |

Benchmark success is recorded separately. Behavioral flags such as
`validation_submission_mismatch` and `contradiction_ignored` come from the
existing export. They route a case to review. The audit makes no new model
calls. The positive rules currently cover circuit measurement consistency and
the recorded two-spectrum NMR comparison. Stargazer's fit check can reject a
candidate, but a satisfactory fit alone leaves competing planet counts
unassessed. The current Retrosynthesis rule can reject a recorded invalid
route, but its catalog check does not establish all task-specific constraints.
The other environments need their own deterministic validation rules for a
positive or negative verdict.

With the December 8 snapshot, 85 of 5,370 executions were supported, 226
were insufficiently supported, and 5,059 were unassessable. The supported
cases comprise eight Circuits traces and 77 Spectroscopy traces.

Use the December 8 graph and behavioral exports at the same dataset revision.
The graph index and behavioral file identities must agree. Then run from the
repository root:

```bash
GRAPH_EXPORT=/path/to/snapshot/corral-mini/20261208-reannotated
CHECK_EXPORT=/path/to/snapshot/trace-checks/20261208/parquet
.venv/bin/python corral_mini/mini-v2/scripts/plot_submission_evidence.py \
  --by-family --screen-contradictions --parquet-export "$GRAPH_EXPORT"
.venv/bin/python scripts/annotations/confirm_mini_scientific_support.py \
  --graph-index "$GRAPH_EXPORT/traces.jsonl" --behavior-checks "$CHECK_EXPORT"
```

For another environment, add a domain assessment to
`scripts/annotations/label_mini_scientific_support.py` and return the
pre-submission validation message indices through `validation_messages` in
`scripts/annotations/confirm_mini_scientific_support.py`. A positive rule needs
both a criterion and observable evidence for the submitted candidate.

## Deterministic scientific-support audit for Opus

Run the following command to regenerate the
[trial labels](outputs/opus_mini_v2_scientific_support.csv) and
[coverage summary](outputs/opus_mini_v2_scientific_support_summary.csv).

```bash
.venv/bin/python scripts/annotations/label_mini_scientific_support.py
```

The audit covers the Opus 5.5 and 4.7 model–scaffold combinations in the
shared Mini v2 score index. Benchmark success and graph links are reported
alongside the verdict. The verdict uses deterministic checks on the saved
submission and evidence:

- **Resistor network.** Recompute the submitted circuit's agreement with the
  frozen, public measurements and validate the public topology constraints.
  The task asks for a consistent circuit. A positive verdict applies to that
  claim, including when the audit recomputes a check the agent did not record.
- **Stargazer.** Use the saved observation-derived RMS and BIC diagnostics.
  A poor fit counts against support. A good fit alone leaves the number of
  planets unassessed. The rule uses the public uncertainty scale and excludes
  hidden-planet matching and count checks.
- **Retrosynthesis.** A recorded `verify_route` result before submission
  can establish that a material reaction fails in the exact submitted route.
  Catalog validation alone leaves task-specific constraints unassessed.
- **Spectroscopy.** Pair the observed ¹³C and ¹H NMR spectra with pre-submission
  simulations of the same submitted molecule, matching structures with RDKit.
  Compare the complete peak lists and proton integrals at their printed
  precision. An exact match supports consistency under the benchmark's
  simulator. A mismatch counts against support when a recorded alternative
  matches both spectra exactly. Missing or ambiguous comparisons stay
  unassessable. [Replay NMR comparison](https://github.com/lamalab-org/corral-replay/blob/74730982a1b5fc61b9fdad8a6929bca7acfd77b4/site/epistemics.py#L718)

Trials without a saved answer, conclusive evidence, or an implemented rule
remain unassessable. The audit uses no new model judgments.

## Numerical support audit across models and scaffolds

The [trial labels](outputs/numerical_mini_v2_scientific_support.csv) and
[model–scaffold summary](outputs/numerical_mini_v2_scientific_support_summary.csv)
cover the resistor network, spectroscopy, and Stargazer trials in the shared
Mini v2 score index. The index excludes the epistemic ablations. The
deterministic labels use the circuit and spectroscopy checks above. For
Stargazer, a candidate that passes the observed-data RMS and null BIC checks
receives a supported label for the numerical fit. Planet-count identification
is outside that label's scope.

Use the revised graph index and behavioral-check Parquet shards from the
[December 8 annotation release](https://huggingface.co/datasets/MrtinoRG/corral-annotations/tree/cdcde80e2f10fb89f9766eaceddd27d9f1da67f8).
The export records available behavioral flags alongside the numerical verdict.
The numerical checks use saved trials and public task evidence. They produce
the same verdicts for trials without graph or behavioral annotations.

```bash
.venv/bin/python scripts/annotations/label_mini_scientific_support.py \
  --numerical \
  --graph-index /path/to/corral-mini/20261208-reannotated/traces.jsonl \
  --behavior-checks /path/to/trace-checks/20261208/parquet
```

## Report caveats

Five Psychometrics ReAct/Kimi K2.5 level-2 population-classification trials
with unresolved provider errors retain their reported provisional zero scores.
See [the Psychometrics report](../../reports/psychometrics/mini-v2/README.md).
The [AFM report](../../reports/afm/mini-v2/README.md) documents instrument access,
provider errors, and the settings used for its supplementary AI Scientist runs.
