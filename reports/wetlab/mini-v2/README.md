# Wetlab mini v2 reports

The epistemic agent with Claude Opus 5.5 passed 28 of 30 trials. It ran
three tasks per level with five trials per task, using the tool-calling
backbone, medium reasoning, a 50-iteration limit and ten parallel trials.

| Level | Passed | Pass@5 | Pass^5 | Report |
|---|---:|---:|---:|---|
| 2 | 15/15 | 1.0000 | 1.0000 | [Level 2 report](level_2/epistemic__claude-opus-5-5/report.json.gz) |
| 3 | 13/15 | 0.9998 | 0.5518 | [Level 3 report](level_3/epistemic__claude-opus-5-5/report.json.gz) |

Both level reports preserve the original execution IDs, conversations, motif
reviews, tool calls and scores from one Docker run. Motif annotation used a
0.5 cutoff and trimmed tool outputs to 6,000 characters. KnowLine-31B-Gen1
made decisions on GPU 0 and Gemma-4-31B-it supplied explanations on GPU 5.

[Run index](runs.csv) · [Trial index](trials.csv)
