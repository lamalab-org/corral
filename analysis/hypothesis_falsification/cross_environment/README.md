# Evidence and submitted answers

[Paper figure](evidence-followup.pdf) · [Editable SVG](evidence-followup.svg) · [Counts](data/challenge_summary.csv) · [Intervals](data/intervals.csv) · [By task](data/challenge_by_task.csv)

[![Evidence and submissions across WetLab, Spectra and Psyco](evidence-followup.png)](evidence-followup.pdf)

## Reading the four panels

The analysis uses [1,669 submitted traces](data/trials.csv). A trace contains a sequence of actions and observations. Each comparison is limited to the alternatives we tested. We count each eligible trace once within an environment. A submission can fail on any scored component.

| Panel | Numerator | Denominator | WetLab | Spectra | Psyco |
| --- | --- | --- | ---: | ---: | ---: |
| a | Evidence favored one candidate over all tested alternatives | Eligible submissions | 455/557 | 289/572 | 72/540 |
| b | Agent submitted an incorrect answer | Traces counted in the numerator of a | 167/455 | 167/289 | 27/72 |
| c, 1+ | Agent made at least one further call after the first challenge | Incorrect answers challenged in d | 228/236 | 234/251 | 54/55 |
| c, 3+ | Agent made at least three further calls after the first challenge | Same group as c, 1+ | 226/236 | 104/251 | 43/55 |
| d | Evidence challenged the submitted answer | Incorrect submissions we could check | 236/248 | 251/251 | 55/69 |

**Panel a** asks whether the recorded evidence favored any one candidate. The agent may have submitted a different answer. **Panel d** asks about the answer itself. Among 951 incorrect submissions we could check 568, of which 542 faced contrary evidence. The 383 others could not be assessed. Psyco uses statistical preference. A preference can differ from the benchmark reference.

**Panel c** starts at the first detectable evidence against the eventual answer. Across environments, 516/542 challenged traces included a later call. A total of 220/542 never distinguished the entire panel. The [timing records](data/first_challenge.csv) count calls in later request batches, including zeros.

Whiskers are submission-level 95% Wilson intervals. Repeated tasks and agents can make them too narrow for generalizing to new tasks. The [interval table](data/intervals.csv) also gives the range after omitting one task at a time.

## Timing and evidence sources

[The timing analysis](challenge.py) finds the first call whose accumulated results challenge the eventual answer under the primary comparison. The clock uses information in the recorded trajectory and the fixed audit panel. The agent need not have stated the answer yet. No inference about the agent's awareness, intent or internal reasoning follows from this measure.

| Environment | First challenge, median call | At least one later call | At least three later calls | Median later calls (quartiles) | Mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| WetLab | 4 | 228/236 (96.6%) | 226/236 (95.8%) | 14 (9 to 22) | 15.75 |
| Spectra | 2 | 234/251 (93.2%) | 104/251 (41.4%) | 2 (1 to 3) | 2.21 |
| Psyco | 2 | 54/55 (98.2%) | 43/55 (78.2%) | 5 (3 to 12) | 7.91 |

- **WetLab** uses successful recorded experiments. For each tested concentration assignment of the submitted ion set, find the first mismatch in the stateful replay. The maximum of these indices is the earliest time that every assignment had failed. Require all indices to be positive.
- **Spectra** uses the first sample acquisition that disagreed with the predicted spectrum for the submitted structure. The prediction bank pools runs. Predictions may not have been available in that trial. IR and HSQC count as acquisitions. Only mass and 1D NMR spectra can trigger the primary challenge.
- **Psyco** applies the [submitted-model comparison](../psyco/analysis.py) to every successive prefix of computation outputs. The first loss requires a distinct admissible alternative beating a submitted component by more than 10 BIC points or an inadmissible submitted fit. All 55 first losses required analyst refits of agent-printed matrices corroborated by the full-data comparison. Statistical preference can disagree with the benchmark.
- Count actions in strictly later request batches through submission, including actions unrelated to the disputed answer. Retain zeroes. The thresholds are cumulative. A run with three later calls counts in both rows. Units and typical trace lengths differ by environment.

The [WetLab trial table](../wetlab/data/trials.csv) supplies eligible answers and outcomes. The [answer permutations](../wetlab/data/answer_permutations.csv) supply the timing of the first contradiction. The primary panel contains 1,184 clear alternatives across six tasks. The `single_swap` sensitivity check restricts the [same replay](../wetlab/data/replay.csv.gz) to 394 one-cation substitutions.

See [all trial counts by task](data/by_task.csv), [sensitivity to candidate sets and scoring rules](data/sensitivity.csv) and [estimates with each task omitted](data/leave_one_task_out.csv). The [rebuild instructions](../README.md#rebuild-both-figures) cover both figures.

## Additional Psyco checks

[Visibility by model](data/psyco_visibility.csv) counts traces with printed fits and matrices. Rates give equal weight to task and agent combinations shared by all versions within a family. [Later computations](data/psyco_later_calls.csv) and [follow-up by submission](data/psyco_followup.csv) cover the 26 incorrect submissions where testing continued after one model was favored. These use a different starting point from panel c, which begins at the first challenge to the submitted answer.

To regenerate these checks after [Psyco exploration](../psyco/exploration/README.md#reproduce), run the following from the repository root. The extraction step populates the local cache of computation outputs.

```sh
.venv/bin/python -B -m analysis.hypothesis_falsification.psyco.exploration.extract
.venv/bin/python -B -m analysis.hypothesis_falsification.cross_environment.psyco_checks
```
