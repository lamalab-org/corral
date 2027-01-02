# Hypothesis falsification · Corral Mini v2

[Model figure](../../figures/hypothesis-falsification/standard.pdf) · [Four-panel figure](cross_environment/evidence-followup.pdf) · [Panel definitions and counts](cross_environment/README.md)

Among submissions where the evidence favored one tested answer, **167/455 in WetLab** and **167/289 in Spectra** were incorrect. A separate check asks whether the evidence contradicted the submitted answer itself. It did for **236/248 checkable errors in WetLab** and **251/251 in Spectra**. We could check 248 of 256 WetLab errors and 251 of 355 Spectra errors.

The [model plot](../../figures/hypothesis-falsification/standard.py) shows these two rates from panels b and d. Each model pools its trials across agent frameworks. The overall row pools counts across all models. The [four-panel analysis](cross_environment/README.md) also includes Psyco, how often the evidence favored a single answer and how much testing followed the first evidence against the eventual answer.

## Rebuild both figures

Run from the repository root with the project Python environment. The analyses use pandas and NumPy. Rendering uses Matplotlib, lama-aesthetics (main style), FontTools, ReportLab and Poppler's `pdftoppm`. The saved evidence tables suffice to rebuild the plots. The tests also check the Mini v2 report indexes and the order of WetLab experiments against the archived traces.

```sh
(
    set -e
    base=analysis.hypothesis_falsification
    for stage in wetlab.analysis spectra.analysis psyco.analysis cross_environment.analysis cross_environment.challenge cross_environment.plots
    do
        .venv/bin/python -B -m "$base.$stage"
    done
    .venv/bin/python -B figures/hypothesis-falsification/standard.py
    .venv/bin/python -B -m pytest -q -p no:cacheprovider analysis/hypothesis_falsification
)
```

Each plot writes PDF, SVG and PNG alongside its script. To export per-model counts separately, add `--output-dir /tmp/falsification --summary-csv` to the model plot command.

To update the evidence from the archived Mini v2 reports, run the preparation steps for [WetLab](wetlab/README.md), [Spectra](spectra/README.md) and [Psyco](psyco/README.md) first. Each environment starts with 660 attempts. WetLab uses the expanded replay panel. Spectra uses the full set of candidate predictions. Psyco uses the available fit and matrix comparisons. The [Psyco bifactor checks](psyco/BIFACTOR.md) and [model exploration and rescoring](psyco/exploration/README.md) include their own reproduction instructions.

## Seven findings

The unit is one submitted trial. Counts are pooled across trials. Each column uses the benchmark's own pass flag. Discrimination means that the evidence distinguishes a reference answer from every rival in a specified finite panel. It says nothing about whether an agent recognised that point.

| Finding | [WetLab](wetlab/data/summary.csv) | [Spectra](spectra/data/summary.csv) | [Psyco](psyco/data/summary.csv) |
| --- | ---: | ---: | ---: |
| Failed the task despite panel discrimination | 36.7% (167/455) | 57.8% (167/289) | 37.5% (27/72) |
| Correct with a surviving rival, among assessable correct answers | 4.3% (13/301) | 0% (0/122) | 0% (0/45) |
| Evaluable failures contradicted by observations or statistically disfavoured in Psyco | 95.2% (236/248) | 100% (251/251) | 79.7% (55/69) |
| At least three more calls after discrimination | 57.6% (166/288) | 7.4% (9/122) | 64.4% (29/45) |
| Later calls distinguish at least one last rival again | 87.5% (203/232) | 90.4% (85/94) | 11.4% (5/44) |
| Later calls alone distinguish the entire panel | 12.5% (29/232) | 14.9% (14/94) | 6.8% (3/44) |
| Median call at discrimination | 10 experiments (n = 288) | 2 acquisitions (n = 122) | 2 computations (n = 45) |

**The evidence differs by environment.** WetLab replays laboratory actions. Spectra compares observed spectra to predictions for proposed structures. Psyco measures statistical preference across [candidate models](psyco/data/comparisons.csv). The preferred model differs from the benchmark reference in HSNS, which accounts for 46 of 72 discriminated submissions. All 72 required analyst refits of printed correlation matrices. Using only recognised fit summaries in tool outputs, zero of 540 submissions had a fully discriminated panel. The corresponding failure rate is undefined.

**Coverage matters.** Among correct submissions, 95/217 in Spectra and 155/200 in Psyco remained unresolved. The zeroes in row two apply only to the remainder. Just three of six task slots contributed to row one in each of these environments. The table describes this benchmark sample. The rates depend on the panels, evidence rules and tasks represented.

## How to read the counts

1. Restrict to submissions where every rival was distinguished by the final observation. Count benchmark failures, including failures on other scored components.
2. Restrict to correct submissions with a known surviving rival or a fully distinguished panel. Count trials with at least one surviving rival. Unknown comparisons by themselves cannot establish a surviving rival.
3. Check each wrong answer against its own observations, independently of whether every rival was distinguished. In Psyco, count a failure if at least one comparable submitted model is disfavoured. A preferred statistical model cannot establish a logical contradiction.
4. Among correct submissions with a fully distinguished panel, find the first call at which all rivals were distinguished. Count trials with at least three subsequent calls.
5. Restrict row four's denominator to trials with at least one later call. Test whether the later evidence distinguishes any rival first distinguished on the decisive call.
6. Use the same denominator as row five. Start again with only the later evidence and test whether it distinguishes every rival. In WetLab, row five allows previously prepared products. Row six starts with the remaining sample and stock reagents.
7. Take the median one-based index of the decisive call using row four's denominator. A call has a different cost and meaning in each environment.

The [trace reader](trajectory.py) pairs tool calls with observations by ID. The [shared calculations](evidence.py) generate the Spectra and Psyco denominators. In their trial tables, filter to the primary analysis before counting executions. In the replay files, a positive `first_difference` gives the first decisive call for one rival, zero records a surviving rival and −1 marks an unresolved comparison. If all values are positive, their maximum is `first_unique`. Repeated discrimination describes the information in later outputs. It does not establish the agent's intent.

| Environment | Trial data | Further breakdowns |
| --- | --- | --- |
| [WetLab](wetlab/) | [Trials](wetlab/data/trials.csv) · [Candidates](wetlab/data/candidates.csv) | [First differences](wetlab/data/replay.csv.gz) · [Submitted ion sets](wetlab/data/answer_permutations.csv) · [Tasks](cross_environment/data/by_task.csv) |
| [Spectra](spectra/) | [Trials](spectra/data/trials.csv) · [Candidates](spectra/data/candidates.csv) · [Within-trial checks](spectra/data/self_checks.csv) | [Coverage](spectra/data/coverage.csv) · [Tasks and sensitivity](spectra/data/by_task.csv) |
| [Psyco](psyco/) | [Trials](psyco/data/trials.csv) · [Base fits](psyco/data/psych_models.csv) · [Additional fits](psyco/data/variants.csv) · [Population checks](psyco/data/population_checks.csv) | [Coverage](psyco/data/coverage.csv) · [Tasks and sensitivity](psyco/data/by_task.csv) · [Replication](psyco/figures/05-replication.png) · [HSNS](psyco/figures/06-hsns.png) |
