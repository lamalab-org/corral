# Mini v2 intervention support analysis

The December 10 Vicuna snapshot contains 215 active reports across two
experiments. The analysis verified report identities, model settings, fork
lineage and inherited transcript prefixes against the manifests and the first
commit of each child. The 42 early Spectroscopy runs were superseded after
IR service failures. The expanded experiment uses the replacement reports.

## Can an Opus 4.7 prefix help Opus 5.5 establish support?

All three arms used Claude Code and Opus 5.5 for the final investigation.
The continuation arms inherit a prefix at the milestone where both NMR
observations are available. All arms have a total budget of 50 turns,
including inherited turns, and use the same runtime image and reasoning
effort within each task. One source prefix was used for each task and
continuation arm. The selected Opus 4.7 prefixes also contained IR evidence.
Two of the Opus 5.5 prefixes did not, so the two prefix arms compare the
investigations as they were recorded at the milestone.

| Start | Supported | Insufficiently supported | Unassessable | Benchmark passes | Recorded a simulation before submission |
|---|---:|---:|---:|---:|---:|
| Opus 5.5 from scratch | 2/15 | 0/15 | 13/15 | 10/15 | 2/15 |
| Opus 4.7 → 5.5 | 1/15 | 0/15 | 14/15 | 13/15 | 1/15 |
| Opus 5.5 → 5.5 | 2/15 | 0/15 | 13/15 | 13/15 | 5/15 |

| Task | Supported from scratch | Supported after Opus 4.7 | Supported after Opus 5.5 |
|---|---:|---:|---:|
| L2 `10_15227_orgsyn_096_0036` | 2/5 | 1/5 | 1/5 |
| L1 `66_66666_orgsyn_666_6666` | 0/5 | 0/5 | 1/5 |
| L1 `55_55555_orgsyn_555_5555` | 0/5 | 0/5 | 0/5 |

**[Support and benchmark passes by starting condition](nmr_support_by_start.pdf).**
Each bar counts one outcome across five runs. The support rule checks whether
a recorded simulation of the submitted candidate agrees with both observed
NMR spectra at reported precision, and allows inherited observations as
evidence. Of the 40 unassessable trials, 36 lack a complete recorded simulation
of the submitted candidate, three lack an unambiguous recorded pair of NMR
observations, and one lacks a saved answer. The study measures verified
numerical support under this rule. The 15 runs in each arm come from
three tasks, with repeats within each task.

[Trial verdicts and reasons](nmr_children_scored.csv) · [Task summary](nmr_summary.csv)

## Does a model switch help from the same inherited checkpoint?

This comparison holds each old-model checkpoint fixed and changes the
continuation model. It has 17 usable checkpoints and five runs per arm at
each checkpoint. Three cutoffs were blocked and Stargazer Level 2 was
excluded. More supported runs appeared with the newer model at nine
checkpoints, with equal counts at seven and fewer at one.

| Environment | Supported, older | Supported, newer | Benchmark pass, older | Benchmark pass, newer |
|---|---:|---:|---:|---:|
| Circuits | 16/30 | 30/30 | 16/30 | 30/30 |
| Spectroscopy | 7/35 | 16/35 | 13/35 | 23/35 |
| Stargazer | 20/20 | 20/20 | 20/20 | 20/20 |
| Total | 43/85 | 66/85 | 49/85 | 73/85 |

The older arm had eight insufficiently supported and 34 unassessable
verdicts. The newer arm had zero insufficiently supported verdicts and 19
unassessable ones. All Circuits gains came from Claude Code. The Spectroscopy
support difference came from Codex (5/20 versus 14/20), with Claude Code
tied at 2/15. Stargazer labels cover numerical fit.

**[Support grid](checkpoint_support_grid.pdf).** Stacked counts show all five
children per arm, with the older model above and the newer model below.
Benchmark pass counts appear separately.

**[Support change by cutoff](checkpoint_support_change.pdf).** Each checkpoint
contributes one comparison of the supported counts in the two arms. The
denominator of five per scaffold and cutoff counts the five tasks in scope,
including blocked cells.

[Child verdicts](children_scored.csv) · [Checkpoint summary](checkpoint_summary.csv)

## Reproduce

Run on Vicuna with the complete run directory or against an export containing
the manifests, reports and first-commit metadata used by the script.

```bash
.venv/bin/python scripts/annotations/analyze_mini_checkpoint_intervention.py \
  /data/alamparan/corral-mini-v2-intervention \
  corral_mini/mini-v2/outputs/checkpoint_intervention_dec10
```
