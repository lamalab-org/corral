#set document(title: "How scaffold choice affects performance on CORRAL mini-v2")
#let ink = rgb("#182e40")
#let accent = rgb("#176576")
#set page(paper: "a4", margin: (x: 18mm, y: 18mm),
 header: context [#text(size: 8pt, fill: accent, weight: "bold")[CORRAL  /  MINI-V2] #h(1fr) #text(size: 8pt)[RESEARCH DRAFT    /    #counter(page).display("01")]],
 footer: [#line(length: 100%, stroke: 0.45pt + accent) #text(size: 8pt,fill:accent)[CORRAL mini-v2   /   Matched scaffold comparisons #h(1fr) Pass\@1 · 4,860 primary attempts]])
#set text(font: "Libertinus Serif", size: 11pt, fill: ink)
#set par(leading: 0.55em,spacing: 0.72em)
#let head(s) = block(above: 11pt, below: 5pt,text(font:"Helvetica Neue",size:12pt,weight:"bold",fill:accent,s))
#let cap(body) = block(above: 4pt,below: 8pt,text(size:9.5pt,fill:accent,body))
#text(size: 23pt,weight:"bold")[How scaffold choice affects performance on CORRAL mini-v2]
#v(3pt)
#block(fill:rgb("#edf5f5"),inset:10pt,width:100%)[
Across nine models, switching from ReAct to the coding scaffold paired with each family raised average Pass\@1 by *1.52 percentage points*. The largest gain was for Claude Code with Claude (+6.42 points). OpenHands with Kimi scored 2.47 points below ReAct. The overall estimate was sensitive to the environments included.
]
#head("Study design")
We compared three generations each of Claude, Kimi and OpenAI models across nine environments, each with two levels. For every model and environment–level combination (a setting), we matched ReAct and the family’s coding scaffold on the same three tasks. Each task had five attempts. We verified task identities and success counts against the archived reports.

We computed Pass\@1 as the fraction of all attempts that succeeded, retaining errors in the denominator. We averaged the 162 paired differences with equal weight. To assess sensitivity to the benchmark mix, we resampled nine environments with replacement 30,000 times, preserving all models and both levels together. The 95% percentile intervals are exploratory and conditional on the models and tasks observed.
#head("Results")
#set table(stroke:none,inset:(x:6pt,y:4pt),fill:(_,y)=>if y==0 {rgb("#dcebed")} else if calc.even(y){rgb("#f3f6f7")})
#table(columns:(1fr,auto,auto,auto,auto),align:(left,right,right,right,right),
[*Family / coding scaffold*],[*ReAct*],[*Coding*],[*Gap (pp)*],[*95% interval (pp)*],
[Claude / Claude Code],[39.51%],[45.93%],[+6.42],[+1.36 to +11.36],
[Kimi / OpenHands],[19.88%],[17.41%],[−2.47],[−5.93 to +1.48],
[OpenAI / Codex],[42.22%],[42.84%],[+0.62],[−5.31 to +6.42],
[*All models*],[*33.87%*],[*35.39%*],[*+1.52*],[*−1.44 to +4.81*])
#v(5pt)
#image("overview.png",width:100%)
#cap[*Figure 1.* Left, mean paired differences in percentage points (pp). Positive values favor the coding scaffold, labeled Native. Right, a balanced three-factor analysis of variance partitions the 324 Pass\@1 scores. Model identity includes family and generation.]
#head("Research agents on a shared subset")
For Opus 4.7, four scaffolds covered both levels in eight environments. We excluded AFM because Denario lacked results there. Across 240 attempts per scaffold, Claude Code scored 35.00%, ReAct 27.92%, AI Scientist 24.17% and Denario 17.92%. Denario recorded errors on 43.75% of attempts, so its score provides limited evidence about performance when execution succeeds.
#pagebreak()
#head("Where the average hides differences")
#image("settings.png",width:100%)
#cap[*Figure 2.* Each cell compares two scores based on 15 attempts each. A single additional success moves the gap by 6.67 points. Rows follow generation order within each family. Lower and higher refer to the two available levels within each environment.]
In inference optimization, the mean gap across generations and levels was zero. Claude gained 11.1 points, OpenAI lost 11.1 and Kimi was unchanged. In psychometrics, all three families gained. Removing psychometrics reduced the overall gap from +1.52 to +0.28 points. Across all nine leave-one-environment-out checks, the gap ranged from +0.28 to +2.22 points.

The coding scaffold gained 2.88 points at lower levels and 0.16 at higher levels. The paired difference of 2.72 points had a 95% interval of −1.65 to +7.41. These data offer limited evidence that the advantage changes systematically with level.
#head("How much variation involves the scaffold?")
Model, setting and their interaction accounted for 94.50% of observed score variance. The common scaffold effect accounted for 0.05%. Including all scaffold interactions raised the share to *5.50%*, of which 4.31 percentage points came from the three-way interaction.

With only one score per cell, the three-way term absorbs trial noise. Assuming independent attempts, we estimated the sampling variance of each score from within-task repeats. We subtracted the mean sampling variance times each term’s degrees of freedom divided by 324, then recalculated the shares. The scaffold share fell to *3.54%*. Correlated failures could affect this estimate.
#head("Discussion")
Claude Code gained across all three Claude generations, while OpenHands trailed ReAct across all three Kimi generations. The difference between these family averages was 8.89 points (95% interval 2.59 to 15.56). Each family used a different coding scaffold, so we cannot separate scaffold identity from model compatibility. Coding runs also recorded 4.65 points more errors overall, making reliability part of the comparison.

A follow-up should run the same portable coding scaffold and ReAct on every model with matched tools and budgets, randomize run order, and evaluate scaffold selection on held-out environments.
