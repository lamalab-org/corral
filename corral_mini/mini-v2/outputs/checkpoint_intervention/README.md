# Mini v2 checkpoint intervention

The pilot produced 102 child reports from 17 checkpoints, with three children
per model at each checkpoint. Five source tasks entered the pilot. Three of
their 20 checkpoints were blocked. Stargazer Level 2 was excluded from the
pilot. The analysis verifies each child's fork event, model configuration,
checkpoint hash, and inherited transcript against the manifests and report.

| Environment | Supported, older | Supported, newer | Benchmark pass, older | Benchmark pass, newer |
|---|---:|---:|---:|---:|
| Circuits | 9/18 | 18/18 | 9/18 | 18/18 |
| Spectroscopy | 2/21 | 11/21 | 8/21 | 16/21 |
| Stargazer | 12/12 | 12/12 | 12/12 | 12/12 |
| Total | 23/51 | 41/51 | 29/51 | 46/51 |

The older models had 5 insufficiently supported and 23 unassessable
continuations. The newer models had 10 unassessable continuations and zero
insufficiently supported ones. Newer models produced more supported
continuations at 9 checkpoints, the same count at 7, and fewer at 1.
Counts include unassessable runs in the denominator. The three children per
arm estimate outcomes within a checkpoint. Only the checkpoints are paired.
Cutoffs share parent traces, so the 17 checkpoints also share information.

- **[Support grid](checkpoint_support_grid.pdf).** Stacked counts show all
  three children per arm, with the older model above and the newer model below.
  Benchmark passes are printed separately. Blocked and excluded cells are shown.
- **[Change by cutoff](checkpoint_support_change.pdf).** The unit is a
  checkpoint. Compare the number of supported outcomes out of three in each
  arm. The denominator of five per scaffold and cutoff counts the five tasks
  in scope. Blocked cells stay in the denominator.
- **[Spectroscopy examples](checkpoint_evidence_examples.pdf).** These
  examples show the recorded evidence used in the audit for the first
  replicate at step 2 of task `10_15227_orgsyn_096_0036`. The two NMR results
  were inherited by Claude Code. Opus 5.5 simulated its final candidate after
  the fork and achieved an exact match. Both Codex models gathered the
  spectra and ran a candidate simulation after the fork. GPT-6.1 Sol's
  simulation matched both spectra, while GPT-5.6 Sol's did not match exactly.

The numerical support rules check circuit consistency, exact recorded NMR
comparisons, and the public residual and null-BIC fit criteria for Stargazer.
This Stargazer rule covers fit only. The spectroscopy rule leaves incomplete
or ambiguous comparisons unassessable. Four Claude Code control children
reached the iteration limit and had no saved answer. The benchmark scores
and support verdicts are recorded independently.

Use the [per-child results](children_scored.csv) or
[checkpoint summary](checkpoint_summary.csv) for the plotted counts.
Regenerate from a complete run directory or a local export containing
`children.csv`, `checkpoints.csv`, the `runs/` report tree, and optional
`forks.json` extracted from the first child commit of each report.

```bash
.venv/bin/python scripts/annotations/analyze_mini_checkpoint_intervention.py \
  /data/alamparan/corral-mini-v2-intervention \
  corral_mini/mini-v2/outputs/checkpoint_intervention
```
