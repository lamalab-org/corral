# Epistemic annotation figure data

Figure 3, Figure S4 and the environment table use the current Mini release. All 20 model and scaffold combinations cover the same 54 tasks across nine environments, with five attempts per task. The crossed model comparisons use the 18 ReAct and native coding combinations. AI Scientist and Denario use Claude Opus 4.7. The environment table pools all 600 traces per environment. Panel 3e covers the six Inference-Time Optimization tasks.

See the [figure build instructions](../../README.md) for the pinned datasets and selection rules. The plots read the releases directly. The two CSVs are inspection copies. `scientist_indicators.csv` contains the 540 AI Scientist and Denario attempts. `retrosynthesis_indicators.csv` contains the 540 ReAct and native coding attempts on Retrosynthetic Planning.

```sh
src=figures/epistemic-annotation/five-panel-source-data
python "$src/refresh_indicators.py"
python "$src/draw.py" --formats svg pdf
python "$src/draw_prevalence.py"
python "$src/table_prevalence.py"
```

## Historical audit

The earlier December 30 review covered 60 Kimi K2 attempts on Retrosynthetic Planning and 30 Denario attempts on AFM. The file `december30_audit.csv` preserves those original checks for reference. It does not override the released annotations.

Structural counts use Corral's December 27 scorer through the first submission. The 14 full-trace checks come from the checks table. The release provides free-text Gemma explanations. The original refresh checked double-quoted passages against the recorded messages, including explicit message references when recognized. Five positive ratings failed the quotation check and one explanation said “absent”. The earlier indicators marked these six ratings uncertain and retained the trials in the denominator. The audit identifies each affected check. This check does not establish semantic agreement or replace annotation review.
