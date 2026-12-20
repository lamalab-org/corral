# Human and Mini agreement by environment

| Environment | Node F1 | Edge F1 | Per-trace check agreement | Average |
|---|---:|---:|---:|---:|
| AFM | 95.54% | 77.08% | 89.68% | 87.43% |
| CORRAL MD | 72.39% | 73.08% | 99.12% | 81.53% |
| Inference optimization | — | — | — | — |
| Psychometrics | 87.88% | 69.74% | 92.86% | 83.49% |
| Resistor network | 82.62% | 63.56% | 87.14% | 77.77% |
| Retrosynthesis | 90.67% | 83.02% | 86.90% | 86.86% |
| Spectra elucidation | 92.36% | 62.59% | 95.71% | 83.55% |
| Stargazer | 89.25% | 60.05% | 96.43% | 81.91% |
| Wetlab | 91.12% | 65.57% | 96.83% | 84.51% |
| **Overall** | **87.73%** | **69.34%** | **93.08%** | **83.38%** |

The comparison covers 77 human draft graphs, including the Stargazer
supplement, and 1,009 shared check ratings across 73 traces.
Inference optimization has no human graph and contributes no score.

**Average** gives the three measures equal weight. **Overall** gives each of
the 8 scored environments equal weight. All averages use unrounded scores.

We match within each trace before pooling counts by environment. For nodes
and edges, F1 is twice the number of matches divided by the combined human
and Mini counts. Quotes and character offsets play no role.

- **Nodes** count a type once per message, even if it appears several times.
- **Edges** count a relation once per source and destination message pair.
  Endpoint node types do not enter the edge score. Direction matters except
  for `tests` and `competes_with`. Within-message links are included.
- **Per-trace check agreement** is the percentage of identical decisions across
  all 14 shared checks. Each `absent`/`absent` or `present`/`present` pair
  earns one match. Each disagreement earns zero. We exclude 69 missing
  ratings. The human-only `scientific_support` field has no Mini counterpart.

Pooling all rated checks directly gives 941 matches out of 1,009
(93.26%), including 908 shared absences
and 33 shared presences. This pooled rate weights individual
ratings equally. The overall row weights environments equally.

[Download the table](agreement.csv) · [Counts by check](check_counts.csv) · [Human exports](../human/) · [Mini graphs](../mini.jsonl) · [Data sources and scope](../README.md)

Run `python reports/human_annotation/analysis/compute_agreement.py` from the
repository root to regenerate this page and both CSVs using Python 3.10 or later.
