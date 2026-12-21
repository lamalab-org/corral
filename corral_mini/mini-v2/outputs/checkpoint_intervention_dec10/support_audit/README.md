# Numerical consistency and trace support

The audit covers both Circuits and Spectroscopy in the December 10 intervention
snapshot. The **before** rows are completed historical Mini v2 trials on the
same task and scaffold combinations. The **after** rows are the completed
intervention arms, including the fresh Opus 5.5 control in the NMR experiment.
The checkpoint itself precedes the final submission. The selected-parent file
contains the final outcomes of the original runs that supplied those prefixes.
The same historical Spectroscopy trials can serve as baselines for both
experiments. Codex Circuits baselines cover task 7 because task 5 was blocked
at both cutoffs.

## What the two labels measure

- **Numerical consistency.** For Circuits, recompute the resistance residuals
  for the submitted topology against all public measurements. For
  Spectroscopy, compare the submitted candidate with the observed carbon and
  proton spectra using a recorded simulation from any audited run on the
  same task. Require a unique observed pair and a unique prediction for the
  candidate. A mismatch is classified as insufficiently supported when a
  recorded candidate matches both observations. Missing or conflicting data
  stay unassessable. The simulation donor IDs are in the trial data. This
  retrospective comparison uses cached predictions from both experimental
  arms and original runs, so assessability depends on which candidates were
  simulated in the dataset.
- **Trace support.** For Circuits, require a pre-submission numeric check
  that can be tied to the submitted topology. The audit accepts a matching
  validation call over all public measurements, a complete per-pair
  prediction table that matches the independently recomputed candidate, or a
  tool result containing the exact weighted topology and a matching maximum
  residual. For Spectroscopy, require a pre-submission comparison of the
  exact submitted candidate with both observed spectra in the same trace.
  The original exact-NMR support rule applies. Inherited observations can
  support the final answer. The trial data records whether quantitative
  evidence appeared after the fork.
- **Annotation links.** Read the December 8 graphs by exact execution ID
  and verify their checksums. Count quote-verified evidence paths to the
  final submission and check whether those paths reference the same tool
  result that qualifies as quantitative evidence. The graphs can corroborate
  the trace linkage. Directly verifiable links are usable for children
  without graphs. A generic annotation link alone establishes traceability
  and does not establish a fit. The audit identifies recorded support under
  these rules. An unassessable result can also reflect an undocumented check
  or a form of recorded reasoning that the audit does not parse.

## Files

- **[Switching models at a shared checkpoint](checkpoint_switch_two_support_measures.pdf).**
  Numerical consistency and trace support are shown for each continuation
  model. Each bar includes all runs in its arm and the label gives the verified
  count. Claude Code compares Opus 4.7 with Opus 5.5. Codex compares GPT-5.6 Sol
  with GPT-6.1 Sol. Each pair starts from the same inherited checkpoints.
- **[Opus 5.5 and the NMR prefix](nmr_starts_two_support_measures.pdf).**
  Benchmark pass, numerical consistency, and trace support are shown by
  starting condition for each task and across all three tasks. Each
  continuation begins after the two NMR observations are available. The fresh
  runs use the same test environment and total turn budget.
- [Summary by model and arm](summary.csv)
- [Breakdown by task](by_task.csv) and [by cutoff](by_cutoff.csv)
- [Exact historical source trials](selected_parents.csv)
- [Per-trace verdicts and annotation matches](traces.csv)

```bash
.venv/bin/python scripts/annotations/audit_intervention_support.py \
  corral_mini/mini-v2/outputs/checkpoint_intervention_dec10 \
  /data/alamparan/corral-mini-v2-intervention \
  /path/to/corral-mini/20261208-reannotated \
  corral_mini/mini-v2/outputs/checkpoint_intervention_dec10/support_audit
```

Render the figures as PDF and PNG from the generated score tables.

```bash
.venv/bin/python scripts/annotations/plot_intervention_support.py
```
