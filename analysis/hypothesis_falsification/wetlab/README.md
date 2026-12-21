# WetLab

[Summary](data/summary.csv) · [Model counts](data/models.csv) · [Generations figure](figures/09-generations.png)

## Data

- The [trial table](data/trials.csv) includes all 660 attempts. Of these, 625 had paired observations that the target reproduced. The summary uses 557 accepted answers within those trials. The generations figure uses 540 attempts with matched tasks and agent frameworks. Its right panel divides conflicts by all audited answers for each model.
- The [candidate table](data/candidates.csv) lists compositions by task. The panel combines one-cation substitutions with the incorrect ion sets actually submitted, using all distinct assignments of the task concentrations for those sets. Across six tasks, 1,184 alternatives had clear starting solutions. Uniqueness is relative to this finite panel.
- [Replay](data/replay.csv.gz) pairs each eligible trial with each clear alternative for its task. Join on `execution_id`, then use `task_id` and `substitution` for the composition. Positive `first_difference` values index successful experiments from 1. Zero means the alternative matched throughout. −1 indicates an unresolved replay. If all values are positive, their maximum is `first_unique`.
- The [answer check table](data/answer_permutations.csv) records the first disagreement for each tested assignment of a wrong submission. Of 256 audited wrong answers, eight had no clear starting solution. The conflict rate uses the remaining 248.
- For correct trials that continued after identification, `rechecked` indicates a later difference from at least one rival eliminated at the identification step. `fresh_full` requires later experiments using no earlier products to reproduce the target and distinguish every alternative. `block_ends` records additional identifications using direct tests alone.

## Rebuild from saved trials

Run from the repository root.

```sh
.venv/bin/python -m analysis.hypothesis_falsification.wetlab.analysis
.venv/bin/python -m analysis.hypothesis_falsification.wetlab.figures
```

## Rebuild trials from archived reports

The simulator stages use the WetLab Conda environment with Python 3.14. Intermediate files stay in `.corral/scientific-efficiency/`. The expanded replay cache depends on the simulator version. Regenerate it when the simulator changes.

```sh
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH="$PWD/src:$PWD/tasks/wetlab"
replay=analysis.hypothesis_falsification.wetlab.replay
(
    set -e
    for stage in wet_replay wet_metrics submissions answer_sensitivity late_tests verification
    do
        conda run -n wetlab python -m "$replay.$stage"
    done
    conda run -n wetlab python -m "$replay.wide_panel" --memoize
    conda run -n wetlab python -m "$replay.wide_checks" --memoize
    .venv/bin/python -m "$replay.prepare"
)
```

Then run the two commands under **Rebuild from saved trials**.
