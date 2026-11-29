# Stargazer corral-mini v2

Tasks: the corral-mini v2 Stargazer picks for the v4 Level 1 bank (#523):
Level 1 `seed300025_diff1`, `seed611761_diff5`, `seed630238_diff4`; Level 2
`seed122_diff10`, `seed176_diff9`, `seed1_diff8`. The other agents' runs are in
#523; after both are merged, rebuild the index with
`python reports/build_index.py reports/stargazer/mini-v2`.

[Run index](runs.csv) · [Trial index with Langfuse links](trials.csv)

## AI Scientist (claude-opus-4-7)

`ai-scientist__claude-opus-4-7` in each level folder (k = 5, 30 trials).

| Level | Passes (of 15) | Per task |
|---|---:|---|
| 1 | 11 | `seed300025_diff1` 4 · `seed611761_diff5` 2 · `seed630238_diff4` 5 |
| 2 | 0 | 0 · 0 · 0 |

11 of 30 trials pass. 3 Level 1 trials ran out of the 100-call budget; the
others ended normally. No trial had a refused reply.

Settings as in the other corral-mini v2 AI Scientist runs: `--max-iterations 100`
(the AI Scientist's LLM-call budget), agent kwargs `{"config_profile": "default",
"config": {"max_tool_calls": 256, "max_actions_per_node": 256,
"max_search_nodes": 8, "max_validation_nodes": 8, "use_structured_output":
false}, "reasoning_effort": "medium"}`, surrender off, Docker sandbox (2 CPUs,
6 GB, 4096 PIDs; guardrails on, evaluation notice off). Code: the same local
refusal-retry branch (`main` 375ba7750 + refusal retry, 1a4e88792) with
`tasks/stargazer/` taken from `main` 9269652a4 (#513, the v4 bank; #513 changed
nothing else), local commit 3275867dd. Image
`corral-stargazer:ai-scientist-3275867dd` (pinned stargazer recipe, no extras).
Run 2026-11-28/29. Single-trial runs merged with `scripts/merge_trial_reports.py`.
