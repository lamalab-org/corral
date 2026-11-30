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

## Denario (claude-opus-4-7)

`denario__claude-opus-4-7` in each level folder (k = 5, 30 trials). The reports
are `report.json.xz`, as for the other Denario reports.

| Level | Passes (of 15) | Per task | Hit the 100-request limit |
|---|---:|---|---:|
| 1 | 11 | `seed300025_diff1` 5 · `seed611761_diff5` 4 · `seed630238_diff4` 2 | 4 |
| 2 | 0 | 0 · 0 · 0 | 2 |

11 of 30 trials pass; 6 ended at the model-request limit. Two Level 2 trials
ended when CMBagent gave up after repeated failed attempts: one with the
"CMBagent ended without a 'researcher_response_formatter' message" error, and one
where CMBagent's own cleanup then failed (`FileNotFoundError` on
`experiment_generation_output/planning/data/`). The failed attempts in that trial
were the agent's own code (a wrong keyword argument to a Stargazer helper,
`import astropy`); both count as failures.

Settings as in the other corral-mini v2 Denario runs: `--agent denario --model
anthropic/claude-opus-4-7`, agent kwargs `{"reasoning_effort": "medium"}`,
`--max-iterations 100` (Denario's model-request budget, including planning and
review), surrender off, Docker sandbox (2 CPUs, 6 GB, 4096 PIDs; guardrails on,
evaluation notice off), worker-response limit 256 MiB. Code: `main` 2bd3114b5
(#482 merged, with #518 and #519), the code of the Denario reruns. Run
2026-11-28/29. Single-trial runs merged with `scripts/merge_trial_reports.py`.

**Image without astropy.** The image is the pinned stargazer recipe with
`CORRAL_EXTRAS=denario`, minus astropy (`corral-stargazer:denario-2bd3114b5-noastropy`).
The Denario extra pulls in astropy, which no other agent's stargazer image has.
REPL workers have no `HOME`, so `import astropy` failed with "Could not determine
home directory" and left the REPL unusable; the first smoke trial gave up on that
and was set aside. Removing astropy gives Denario the same Python packages as the
other agents (where `import astropy` fails with `ModuleNotFoundError`); Denario
and CMBagent do not need it. None of the 30 trials hit the `HOME` error.
Two trials (L1 `seed630238_diff4` k4, L2 `seed122_diff10` k4) tried `pip install astropy`,
which fails because the sandbox cannot reach PyPI; the infrastructure scan lists them as
`environment_crash` (review). Both continued and failed on their answers.
