# CORRAL mini-v2 plots

From the repository root, regenerate the master CSV and all twenty-four plots:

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
| `scripts/plot_taxonomy_dots.py` | Taxonomy-ordered individual Pass@5 and Pass⁵ dots for all generations, keeping levels separate |
| `scripts/plot_scaffold_score_dots.py` | Pass@5 and Pass⁵ for selected models and scaffolds, with shaded, environment mean line, and mean-centered versions |
| `scripts/plot_performance_tables.py` | Pass@5 and Pass⁵ score tables across the nine environments, omitting the AFM-only Opus 5.5 AI Scientist row |
| `scripts/plot_run_coverage.py` | Coverage and estimated token cost by model, agent, and environment |
| `scripts/plot_experiment_costs.py` | Coverage, tokens, trial time, estimated cost, and interaction totals for Corral-Full, Corral-Mini, and ablations |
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

Figures are exported as PNG. To enable PDF export, uncomment its export line
in `scripts/common.py`.

Inputs remain under `reports/<environment>/mini-v2/`; no Hugging Face download
is required. Legacy subset-selection and full-versus-mini comparison figures
remain in `corral_mini/figures/` with their existing scripts.

## One CSV for every plot

[`outputs/mini_v2_plot_data.csv`](outputs/mini_v2_plot_data.csv) is the shared
input for all twenty-four plots. The core score plots compute aggregates from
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
The CSV has 358 rows and 5,370 trials across all nine
environments, with one row per environment × level × agent × model. The
generation figures use the 324 Native coding and ReAct runs. The research-agent
figure uses all 18 AI Scientist runs and 16 Denario runs. AFM has AI Scientist
results with Opus 5.5 and uses eight task-matched runs with their original
Mini v1 run IDs. Denario covers the other eight environments.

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
use the December 7 graph export from the
[Corral annotations dataset](https://huggingface.co/datasets/MrtinoRG/corral-annotations/tree/104ab26808665a76b06c5ba7aad1e20c84c6237c/corral-mini/20261207).
This analysis runs separately from the local-report workflow because it reads the
private graph archive. Download `completed-graphs.tar.zst` and `traces.jsonl`
from that export and run the following command with `zstd` available.

```bash
.venv/bin/python corral_mini/mini-v2/scripts/plot_submission_evidence.py \
  --archive /path/to/completed-graphs.tar.zst \
  --trace-index /path/to/traces.jsonl
```

Run the same script without arguments to redraw the figure from the existing
trial data. Add `--pass-pow-5` to draw the all-five version without standard
deviation bars.

## Report caveats

Five Psychometrics ReAct/Kimi K2.5 level-2 population-classification trials
with unresolved provider errors retain their reported provisional zero scores.
See [the Psychometrics report](../../reports/psychometrics/mini-v2/README.md).
The [AFM report](../../reports/afm/mini-v2/README.md) documents instrument access,
provider errors, and the settings used for its supplementary AI Scientist runs.
