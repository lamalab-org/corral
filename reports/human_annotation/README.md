# Human review of CORRAL Mini graphs

See [message-level agreement by environment](analysis/README.md) for node F1,
edge F1, exact per-trace check agreement and their overall average. The
[analysis script](analysis/compute_agreement.py) counts each node type once per
message and each relation once per message pair. Checks give equal credit to
shared `present` and shared `absent` ratings.

## Earlier comparison with individual node matching

Across **67 human drafts** from seven environments, structural agreement with
the reviewed Mini annotations is **80.86% node F1** and **47.15% edge F1**.
These scores ignore the selected text and its offsets. They measure whether
the two annotations place the same types of nodes and links in the same parts
of a trace. Two different claims of the same type in one message can match.

| Mini comparison | Human | Mini | Matched | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Nodes | 1,034 | 1,328 | 955 | 71.91% | 92.36% | 80.86% |
| Edges | 1,043 | 1,956 | 707 | 36.15% | 67.79% | 47.15% |
| Edges with both endpoints matched | 952 | 1,028 | 707 | 68.77% | 74.26% | 71.41% |
| Positive trace checks | 65 | 58 | 30 | 51.72% | 46.15% | 48.78% |

## Where the graphs differ

Of 1,249 Mini edges with no human match, 928 touch an unmatched node.
Among those, 850 touch an unmatched hypothesis or judgment. The other
321 Mini edges connect matched nodes but lack the same link in the human graph.
There are also 245 human links between matched nodes missing from Mini.

Agreement is high for links from tests to observed results (`observes`,
95.61% F1). The largest discrepancy is in `informs` with 582 human links,
1,309 Mini links and 324 matches (34.27% F1). For example, in
`spectra-elucidation-09`, both graphs contain eight tests and eight evidence
nodes. The human draft has 9 hypotheses, 12 judgments and 26 `informs` links.
Mini has 30 hypotheses, 40 judgments and 237 such links.

| Environment | Traces | Node F1 | Edge F1 | Edge F1 on matched nodes |
|---|---:|---:|---:|---:|
| AFM | 10 | 95.29% | 75.31% | 82.13% |
| CORRAL MD | 10 | 72.39% | 73.87% | 92.13% |
| Psychometrics | 10 | 78.92% | 50.76% | 83.23% |
| Resistor network | 10 | 78.80% | 49.33% | 71.66% |
| Retrosynthesis | 7 | 57.63% | 50.57% | 86.27% |
| Spectra elucidation | 10 | 73.20% | 29.27% | 58.55% |
| Wetlab | 10 | 87.82% | 47.18% | 69.02% |

**Separate Stargazer supplement.** Ten additional human drafts align to the
[archived Mini supplement](https://huggingface.co/datasets/MrtinoRG/corral-annotations/tree/4b1b5240ddc8d09e7cb0fc28659067126583abb7/corral-mini/20261219-reviewed-v2/supplement_20261218_reviewed_annotations).
Node F1 is 77.75% (166 matches) and edge F1 is 46.09% (118 matches).
This supplement falls outside the 4,313-trace release used for the table.

## How to interpret agreement

- **Sampling.** All saved reviews have status `in_progress`. Several studies
  favored short traces. The results describe this sample, and unmatched
  items may reflect incomplete human work or different annotation granularity.
  The three empty Retrosynthesis records are preserved and excluded. No
  Inference Optimization graph had human labels.
- **Nodes.** Match one-to-one within a trace by source message index and
  node type. Count each explicit node, including neutral nodes, once. Ignore
  node IDs across graphs, quotes, character spans and the wording of node
  descriptions. Derived neutral result metadata creates no extra nodes.
- **Edges.** Require the same relation and the same two matched endpoints.
  Follow the human review convention of treating `tests` and `competes_with`
  as symmetric. All other relations are directed. A reciprocal `tests` pair
  in `resistor-network-10` counts once. The full score includes every
  distinct edge. The `edges_paired` diagnostic conditions on both endpoints
  having matches under the very same alignment.
- **Repeated nodes.** Thirty Mini traces contain ties. Among maximum-cardinality
  node pairings, a binary optimization selects the one that matches the most
  edges across the entire trace, then favors saved order. This gives an
  optimistic structural score. Pairing tied nodes in saved order alone
  (`edges_order`) gives 44.21% edge F1, with 663 matches. Node counts are
  identical. The assignment affects edge counts on 11 traces.
- **Averaging.** The tables pool counts. Precision divides matches by the Mini
  count, recall by the human count, and F1 is twice the matches divided by the
  sum of both counts. With equal weight per trace, mean node F1 is 80.27%
  across 67 traces and mean edge F1 is 57.04% across 66. Both graphs in
  `psychometrics-01` have zero edges, so its edge F1 is undefined.
- **Trace checks.** Compare only recorded ratings for the 14 shared checks.
  `scientific_support` is human-only. Across 869 rated cells on 63 Mini traces,
  806 agree (92.75%), including 776 shared absences. Positive agreements use
  only `present`. The [earlier Wetlab ratings](human/earlier/wetlab-02.json)
  fill the missing checks for the same `wetlab-02` trial. Its later graph
  counts once. No missing rating is treated as an absence.

## Files and reproduction

[Human JSON](human/) contains the original per-environment review exports,
including their evidence. [Mini graphs](mini.jsonl) contains one compact
record per matched trace with graph structure, check statuses and source IDs.
The [Mini release](https://huggingface.co/datasets/MrtinoRG/corral-annotations/tree/9c79d526ead4b82a4858790a3b6fb0cbf0279086/corral-mini/20261213-reviewed/indicators)
publishes indicators. For the 67 matched traces, the underlying reviewed graphs
were verified against the review archive and the displayed source messages.
Trace IDs, input fingerprints, source graph hashes, all 18 recomputed pattern
counts and all 14 check statuses matched the release. For Stargazer the
original trial IDs and report contents were verified, then message indices
were mapped across startup messages and extra tool instructions.

Run the following from the repository root with NumPy and SciPy installed.
The calculation was tested with Python 3.13, NumPy 2.3.1 and SciPy 1.16.0.
The second command uses pytest.

```sh
python reports/human_annotation/agreement.py
python -m pytest -q reports/human_annotation/test_agreement.py
```

[Agreement by environment and label](agreement.csv) and
[per-trace counts](by_trace.csv) are generated entirely from the included
files. For a single graph label, the trace count includes traces where either
side used that label. For checks it includes only rated traces. Undefined
percentages are blank. The node codes are H for hypothesis, T for test, E for
evidence, J for judgment, C for commitment, N for neutral and F for final answer.
