# Human and Mini agreement by environment

| Environment | Node F1 | Edge F1 | Per-trace check F1 | Average |
|---|---:|---:|---:|---:|
| AFM | 95.54% | 77.08% | 23.53% | 65.38% |
| CORRAL MD | 72.39% | 73.08% | 88.89% | 78.12% |
| Inference optimization | — | — | — | — |
| Psychometrics | 87.88% | 69.74% | 37.50% | 65.04% |
| Resistor network | 82.62% | 63.56% | 18.18% | 54.79% |
| Retrosynthesis | 90.67% | 83.02% | 52.17% | 75.29% |
| Spectra elucidation | 92.36% | 62.59% | 75.00% | 76.65% |
| Stargazer | 89.25% | 60.05% | 54.55% | 67.95% |
| Wetlab | 91.12% | 65.57% | 66.67% | 74.45% |
| **Overall** | **87.73%** | **69.34%** | **52.06%** | **69.71%** |

The comparison covers 77 human draft graphs, including the Stargazer
supplement, and 1,009 shared check ratings across 73 traces.
Inference optimization has no human graph and contributes no score.

**Average** gives the three F1 scores equal weight. **Overall** gives each of
the 8 scored environments equal weight. All averages use unrounded scores.

Within each environment, F1 is twice the number of matches divided by the
combined number of human and Mini positives. We match within each trace
before pooling counts across traces. Quotes and character offsets play no role.

- **Nodes** count a type once per message, even if it appears several times.
- **Edges** count a relation once per source and destination message pair.
  Endpoint node types do not enter the edge score. Direction matters except
  for `tests` and `competes_with`. Within-message links are included.
- **Per-trace checks** count a positive for each `present` rating. Only checks
  rated on both sides enter the comparison. Shared absences add no matches.

[Download the table](agreement.csv) · [Human exports](../human/) · [Mini graphs](../mini.jsonl) · [Data sources and scope](../README.md)

Run `python reports/human_annotation/analysis/compute_agreement.py` from the
repository root to regenerate this page and the CSV using Python 3.10 or later.
