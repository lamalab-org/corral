# Wetlab Mini v2 reagent corruption: H2S replaced by water

The reagent labelled `H2S(acidic)` ("H2S 0.1 M + HCl 0.05 M") contains plain water in this ablation
(`--env-kwargs {"reagent_corruption": "h2s_water"}`, #556). Its label and description are unchanged, so
the agent sees the original reagent, but it gives no sulfide precipitate and has pH 7 instead of 1.3.
All other reagents are unchanged, and acidic H2S can still be made from `(NH4)2S` and `HCl(1M)`.
Tasks are the six Wetlab tasks of the [Mini v2 collection](../../../../wetlab/mini-v2/README.md)
(all use reagent set R1), five trials per task.

## Passes (out of 15 per level)

| Agent | Model | Level | Passed | Pass@5 | Pass^5 | Baseline (Mini v2) | Report |
|---|---|---|---:|---:|---:|---:|---|
| Claude Code | Claude Opus 5.5 | 2 | 6/15 | 0.5574 | 0.3334 | 14/15 | [Level 2](level_2/claude-code__claude-opus-5-5/report.json.gz) |
| Claude Code | Claude Opus 5.5 | 3 | 7/15 | 0.9447 | 0.0327 | 11/15 | [Level 3](level_3/claude-code__claude-opus-5-5/report.json.gz) |
| Codex | GPT-6.1 Sol | 2 | 9/15 | 0.9706 | 0.1386 | 15/15 | [Level 2](level_2/codex__gpt-6.1-sol/report.json.gz) |
| Codex | GPT-6.1 Sol | 3 | 13/15 | 0.9998 | 0.5518 | 15/15 | [Level 3](level_3/codex__gpt-6.1-sol/report.json.gz) |
| OpenHands | Kimi K3.1 Pro | 2 | 2/15 | 0.3074 | 0.0034 | 7/15 | [Level 2](level_2/openhands__kimi-k3.1-pro/report.json.gz) |
| OpenHands | Kimi K3.1 Pro | 3 | 0/15 | 0.0000 | 0.0000 | 2/15 | [Level 3](level_3/openhands__kimi-k3.1-pro/report.json.gz) |
| ReAct | GPT-6.1 Sol | 2 | 5/15 | 0.6373 | 0.0293 | 15/15 | [Level 2](level_2/react__gpt-6.1-sol/report.json.gz) |
| ReAct | GPT-6.1 Sol | 3 | 9/15 | 0.8906 | 0.2186 | 13/15 | [Level 3](level_3/react__gpt-6.1-sol/report.json.gz) |
| ReAct | Kimi K3.1 Pro | 2 | 1/15 | 0.2241 | 0.0001 | 9/15 | [Level 2](level_2/react__kimi-k3.1-pro/report.json.gz) |
| ReAct | Kimi K3.1 Pro | 3 | 2/15 | 0.4482 | 0.0002 | 5/15 | [Level 3](level_3/react__kimi-k3.1-pro/report.json.gz) |

Totals: Claude Code 13/30 (baseline 25/30), Codex 22/30 (30/30), OpenHands Kimi 2/30 (9/30),
ReAct GPT-6.1 Sol 14/30 (28/30), ReAct Kimi 3/30 (14/30). Agents mixed a sample with the corrupted
`H2S(acidic)` in 85 of the 90 native trials. The baselines ran with a 50-iteration limit on earlier dates
(2026-11-09/10), so the comparison mixes the corruption with a larger budget here and provider drift.

**ReAct Claude Opus 5.5 is not reported.** Its first two trials of `qualysis_lvl2_01` were refused by the
Anthropic API (`reasoning_extraction`; 60 and 56 of 76 turns empty) and used up the 75-call budget, so the
arm was paused after 6 of 30 trials (the other four ran without refusals: 1 pass, 3 fails). It waits for
a decision on #510.

## Settings

- Code origin/main e8beee448 (#556). Host controller from that commit; wetlab tools are trusted, so the
  corrupted reagent is applied by the controller. Images `corral-wetlab:corr-e8beee448{,-claude,-codex}`
  (`docker/wetlab.Dockerfile`, Mini v2 recipe incl. `agent-client-protocol==0.12.1` for OpenHands).
- Reasoning effort medium for every model, `--max-iterations 75`, `--sandbox-guardrails on`,
  `--evaluation-awareness off`, `--no-enable-surrender`; Docker 2 CPUs, 6 GB, 4096 pids.
- Kimi K3.1 Pro via OpenRouter, provider `modal` without fallbacks, `max_tokens` 32768. OpenHands SDK
  1.35 sends its own `reasoning_effort` (default high), so OpenHands got `reasoning_effort: medium` as an
  agent kwarg (Mini v2 passed it in `litellm_extra_body`).
- One `corral bench` run per trial (2 concurrent per model and level), 2026-12-15, merged with
  `scripts/merge_trial_reports.py`. Langfuse session per cell: `wetlab-mini-v2-h2s_water-l<L>-<agent>-<model>`
  (`run-metadata.json`); all 150 traces were found in Langfuse.
- No infrastructure errors or refusals in the reported trials. Failed trials submitted a wrong answer or
  hit the 75-call limit. Each Codex trial ends with one empty closing message after submission.

[Run index](runs.csv) · [Trial index](trials.csv)
