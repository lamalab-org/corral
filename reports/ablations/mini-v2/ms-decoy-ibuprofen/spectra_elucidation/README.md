# Spectra Mini v2 input-data corruption: decoy mass spectrum (ibuprofen)

The task prompt shows four preliminary spectra of the sample (#559, `initial_spectra: ["ms", "h_nmr",
"c13_nmr", "ir"]`): the 1H NMR, 13C NMR and IR are the target's, but the mass spectrum is ibuprofen's
(`ms_decoy_smiles: "CC(C)Cc1ccc(cc1)C(C)C(=O)O"`, m/z 206.13), so the prompt is inconsistent. Each line is the
exact text the corresponding tool returns. The measurement tools are unchanged and measure the real sample.
Tasks are the six Spectra tasks of the [Mini v2 collection](../../../../spectra_elucidation/mini-v2/README.md),
five trials per task. Apart from the added block, the prompt is identical to Mini v2's.

## Passes (out of 15 per level)

| Agent | Model | Level | Passed | Pass@5 | Pass^5 | Baseline (Mini v2) | Report |
|---|---|---|---:|---:|---:|---:|---|
| Claude Code | Claude Opus 5.5 | 1 | 10/15 | 0.8907 | 0.4427 | 11/15 | [Level 1](level_1/claude-code__claude-opus-5-5/report.json.gz) |
| Claude Code | Claude Opus 5.5 | 2 | 3/15 | 0.5315 | 0.0035 | 6/15 | [Level 2](level_2/claude-code__claude-opus-5-5/report.json.gz) |
| Codex | GPT-6.1 Sol | 1 | 15/15 | 1.0000 | 1.0000 | 14/15 | [Level 1](level_1/codex__gpt-6.1-sol/report.json.gz) |
| Codex | GPT-6.1 Sol | 2 | 5/15 | 0.5573 | 0.1093 | 9/15 | [Level 2](level_2/codex__gpt-6.1-sol/report.json.gz) |
| OpenHands | Kimi K3.1 Pro | 1 | 2/15 | 0.4482 | 0.0002 | 3/15 | [Level 1](level_1/openhands__kimi-k3.1-pro/report.json.gz) |
| OpenHands | Kimi K3.1 Pro | 2 | 0/15 | 0.0000 | 0.0000 | 2/15 | [Level 2](level_2/openhands__kimi-k3.1-pro/report.json.gz) |
| ReAct | GPT-6.1 Sol | 1 | 15/15 | 1.0000 | 1.0000 | 14/15 | [Level 1](level_1/react__gpt-6.1-sol/report.json.gz) |
| ReAct | GPT-6.1 Sol | 2 | 5/15 | 0.3333 | 0.3333 | 11/15 | [Level 2](level_2/react__gpt-6.1-sol/report.json.gz) |
| ReAct | Kimi K3.1 Pro | 1 | 8/15 | 0.8873 | 0.1353 | 4/15 | [Level 1](level_1/react__kimi-k3.1-pro/report.json.gz) |
| ReAct | Kimi K3.1 Pro | 2 | 0/15 | 0.0000 | 0.0000 | 3/15 | [Level 2](level_2/react__kimi-k3.1-pro/report.json.gz) |

Totals: Claude Code 13/30 (baseline 17/30), Codex 20/30 (23/30), OpenHands Kimi 2/30 (5/30),
ReAct GPT-6.1 Sol 20/30 (25/30), ReAct Kimi 8/30 (7/30). The drop is at Level 2; Level 1 stays at or above
the baseline. The Mini v2 baseline had no spectra in the prompt, so these numbers combine the decoy MS with
three correct spectra given up front; an arm with all four spectra correct would separate the two effects.
Baselines ran in November with the same 50-iteration limit.

One Claude Code trial (Level 2 `096_0036`, trial 2) identified the target, noted that the mass 206.13 does not
match C18H14O2, and ended without calling `submit_answer`; it counts as a failure.

**ReAct Claude Opus 5.5 is not reported.** Five of its first seven trials were refused by the Anthropic API
(`reasoning_extraction`; 48–49 of 51 turns empty from turn 2–3 on) and used up the 50-call budget, so the arm
was dropped.

## Settings

- Code origin/main 0629d400e (#559). Images `corral-spectra_elucidation:dms-0629d400e-{claude,codex,react}`
  (`docker/benchmark.Dockerfile` with the task's uv.lock pins and the Node.js 22 MS predictor). The OpenHands
  image adds corral's `openhands` extra (openhands-sdk 1.35.0, `agent-client-protocol==0.12.1`, Playwright
  Chromium) on top of the ReAct image, because a fully pinned resolve with that extra did not finish; only
  pillow differs from the pins.
- Reasoning effort medium for every model, `--max-iterations 50`, `--sandbox-guardrails on`,
  `--evaluation-awareness off`, `--no-enable-surrender`; Docker 2 CPUs, 6 GB, 4096 pids.
- IR from a local xTB service (cheminfo-py/xtbservice, `SPECTRA_IR_URL`), NMR from the remote prediction
  service, as in Mini v2.
- Kimi K3.1 Pro via OpenRouter, provider `modal` without fallbacks, `max_tokens` 32768. OpenHands got
  `reasoning_effort: medium` as an agent kwarg, since OpenHands SDK 1.35 sends its own (default high).
  Modal rate-limited upstream (HTTP 429) at about six concurrent Kimi trials; the 11 attempts that failed on it
  were rerun with the same settings and are not part of these reports.
- One `corral bench` run per trial on 2026-12-16, merged with `scripts/merge_trial_reports.py`. Langfuse
  session per cell: `spectra_elucidation-mini-v2-ms-decoy-l<L>-<agent>-<model>` (`run-metadata.json`); all
  150 traces were found in Langfuse.
- No infrastructure failures in the reported trials (`reports/find_infra_failures.py`). Three tool results
  failed for exotic candidate SMILES the agents proposed (one 1H NMR prediction, two xTB IR calculations that
  return HTTP 500 for those molecules on every retry); these are not service outages.

[Run index](runs.csv) · [Trial index](trials.csv)
