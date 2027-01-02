# Spectra · Corral Mini v2

[Seven findings](data/summary.csv) · [Denominator definitions](../README.md) · [Coverage](data/coverage.csv) · [Task and sensitivity results](data/by_task.csv)

## What was observed

The [run index](data/runs.csv) contains 660 attempts in `spectra_elucidation`. Of 630 traces with paired tool returns, 572 had a final answer. The benchmark accepted 217 and rejected 355. The other 58 ordered traces had no submission. Only three of the six level–task combinations contributed to the 289 submissions with full discrimination.

**Within-trial check.** In 148 of the 271 parseable failures, the agent acquired a sample NMR spectrum and in a later batch simulated that same type of NMR spectrum for the structure it eventually submitted. All 148 had a mismatch, including under the looser shift comparison below. In 159 passing trials with that sequence, all matched. These counts use distinct `execution_id` values in [self_checks.csv](data/self_checks.csv), which has one row per measurement–prediction pair. This comparison uses only returns from the same trial. It establishes that both outputs were available before submission.

For example, in `spectra_elucidation-L1-codex-gpt-5.6-sol-66_66666_orgsyn_666_6666-k1:66_66666_orgsyn_666_6666:0`, the target and proposed structure both had formula C₁₁H₁₅NO₂. The second-highest carbon shift in the sample was 144.78 ppm (batch 3). The simulated value for the submitted structure was 137.11 ppm (batch 5). The submitted structure was `COC(=O)c1ccc(CC(C)N)cc1` and the target was `COC(=O)c1ccc(C(C)CN)cc1`.

## Panel and predictions

1. [Preparation code](prepare.py) reads Mini v2 reports and links each request to its return. It uses successful observations available before the final submission request. The [candidate table](data/candidates.csv) pools the known target, all parseable submitted molecules and structures proposed to successful simulation calls in ordered traces. Structures use canonical non-isomeric SMILES. One target occurs at both levels and shares a panel. The five task panels have 61, 93, 118, 362 and 1,723 entries, including one target each. This yields 2,352 rivals. The panels depend on the sampled agents' proposals and cover a fraction of chemical space.
2. Compute mass spectra locally from 411 formulas using the benchmark's isotope package and formatter. Pool [archived simulations](data/prediction_sources.csv) by canonical structure for proton and carbon NMR. Use a prediction only if there is exactly one distinct recorded value for the modality. For 55 proton and 52 carbon entries the prediction was absent or inconsistent.
3. Check that the target reproduces every observed mass, proton and carbon spectrum exactly for each task. As a second check, take the first simulation of the target following a measurement in an earlier batch, once per trial and modality. [Controls](data/controls.csv) matched in 169/169 trials for each NMR type and 3/69 for IR. IR was too variable and HSQC lacked a comparable candidate prediction bank. Both count as acquisitions and neither can eliminate a rival. The analysis uses local calculations and archived returns only.
4. [Analysis code](analysis.py) replays each trial's [sample acquisitions](data/observations.csv) in order. The clock counts successful mass, proton, carbon, IR and HSQC acquisitions, including repeats. Requests for possible fragments and simulations of proposed structures are excluded from this clock. For each of the three scored modalities, compare the recorded string with each candidate's predicted string. See [comparisons](data/comparisons.csv). One observed difference eliminates a candidate, even if a different modality is missing. Otherwise missing predictions for a measured, scored modality leave that rival unresolved.

## Reading the results

Filter [trials](data/trials.csv) to `analysis=full`. Join the [replay](data/replay.csv.gz) by `execution_id`, then use `candidate` and `task_id` to look up each rival. A trial becomes discriminating at the first acquisition where every rival has differed. The check of a wrong submission needs only a difference for that particular structure.

- Of 355 failures, 84 answers could not be parsed, 20 lacked sufficient predictions and 251 conflicted with at least one observation. The conflict rate of 100% uses those 251 evaluable submissions. The test can draw on predictions from other trials. The 148 within-trial checks above provide a more direct measure of what the agent saw.
- Of 217 correct submissions, 122 had every rival eliminated and 95 had unresolved predictions. No remaining rival was demonstrably compatible among the 122 assessed. An unresolved comparison supplies no evidence either way.
- Among 94 correct trials with further acquisitions after discrimination, 85 again distinguished a last rival and 14 distinguished all rivals from the later acquisitions alone. The nine other trials had only unscored modalities later. Those acquisitions may still have been informative.

## Sensitivity

Filter [by_task.csv](data/by_task.csv) to `scope=all` for pooled estimates. The other rows are task-specific.

| Analysis | Change | Result |
| --- | --- | --- |
| `valid_answers` | Exclude unparseable submissions from the failure calculation | 131/253 (51.8%) failed after discrimination, versus 167/289 (57.8%) overall |
| `loose_shifts` | Require equal peak counts and sorted shifts within 0.1 ppm for proton and 1 ppm for carbon. Ignore splitting, coupling and integration | 159/280 (56.8%) failed, 1/122 correct had a surviving rival, 251/251 evaluable failures conflicted |
| `complete` | Restrict rivals to those with all three predictions | 348/565 (61.6%) failed. Later acquisitions alone distinguished all rivals in 209/211 (99.1%) |
| `submitted` | Restrict rivals to submitted structures | 172/295 (58.3%) failed. Later acquisitions alone distinguished all rivals in 84/119 (70.6%) |
| `scored_only` | Count only mass and the two scored NMR acquisitions | 0/122 had three additional acquisitions |
| `decision_batches` | Collapse acquisitions requested together to one step | The seven pooled values were unchanged |

The shift tolerances are a sensitivity check on simulator outputs. The later-only result depends heavily on which candidates have predictions. A trial can enter or leave the denominator when the panel changes.

## Rebuild

Run from the repository root. To regenerate the replay, sensitivity analyses and summaries using saved candidates and returns, run the last command alone. Rebuilding the inputs requires the archived reports, RDKit, Node and the task's local `isotopic-distribution` dependency.

```sh
export PYTHONPATH="$PWD/src:$PWD/tasks/spectra_elucidation"
export CORRAL_SPECTRA_JS_DIR="$PWD/tasks/spectra_elucidation/CORRAL_WORK_DIR/js"
.venv/bin/python -m analysis.hypothesis_falsification.spectra.prepare
.venv/bin/python -m analysis.hypothesis_falsification.spectra.analysis
```
