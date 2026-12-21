#set document(title: "How scientific agents change across generations")
#let ink=rgb("#17354b")
#let sea=rgb("#087568")
#set page(paper:"a4",margin:(x:17mm,y:18mm),
header:context [#text(size:8pt,fill:sea,weight:"bold")[CORRAL   /   MINI-V2   +   AGENT TRACES] #h(1fr) #text(size:8pt)[RESEARCH DRAFT     /     #counter(page).display("01")]],
footer:[#line(length:100%,stroke:0.45pt+sea) #text(size:8pt,fill:sea)[CORRAL   /   Agent behavior across generations #h(1fr) 9 models   ·   54 tasks   ·   4,860 trials]])
#set text(font:"Libertinus Serif",size:11pt,fill:ink)
#set par(leading:.51em,spacing:.64em)
#let head(s)=block(above:9pt,below:4pt,text(font:"Helvetica Neue",size:12pt,weight:"bold",fill:sea,s))
#let title(s)=block(below:7pt,text(size:21pt,weight:"bold",s))
#let fig(name,n,body,w:100%)=block(above:8pt,below:7pt)[
#align(center,image(name+".png",width:w))
#v(-2pt)
#text(size:9.5pt,fill:sea)[*Fig. #n* #h(4pt) #body]]
#let note(body)=block(fill:rgb("#edf5f4"),inset:9pt,width:100%,body)
#set table(stroke:none,inset:(x:7pt,y:4pt),fill:(_,y)=>if y==0 {rgb("#dcebed")} else if calc.even(y){rgb("#f3f6f7")})
#title[How scientific agents change across generations]
#note[Across three model families, single-attempt success rose from *16.4% to 54.8%* while the median number of tool calls fell from *25 to 13*. Most of the gain came from tasks on which earlier models repeatedly failed. Later models also spent more of their final actions running code.]
We compared three successive releases per family (G1 to G3) using ReAct and each family’s coding scaffold. Each model ran five attempts on three tasks at each of two levels in nine environments. We matched task IDs and verified success counts against all 324 run reports. Each generation contains 1,620 attempts.
#table(columns:(1fr,auto,auto,auto,auto),align:(left,right,right,right,right),
[*Generation*],[*Pass\@1*],[*Pass\@5*],[*Pass⁵*],[*Median calls*],
[G1 · earliest],[16.4%],[27.5%],[7.2%],[25],
[G2 · middle],[32.7%],[46.5%],[20.6%],[20],
[G3 · latest],[54.8%],[69.0%],[40.0%],[13])
#fig("capability",1,[Each line follows one family and scaffold. Larger markers indicate later releases. The axes show the benchmark’s estimates of at least one success (Pass\@5) and five successes (Pass⁵) in five attempts.],w:94%)
#head[Where did the additional successes come from?]
Pass\@5 rose from 27.5% to 69.0%, and Pass⁵ rose from 7.2% to 40.0%. The gap widened by 8.6 percentage points (pp), but the 95% environment bootstrap interval ranged from −2.5 to +19.5 pp. Both metrics improved. Whether capability grew faster than consistency depends on the environment mix.
#fig("transitions",2,[Matched counts across 324 task, family and scaffold combinations per panel. Rows give earlier wins and columns give later wins. Darker cells contain more combinations on a logarithmic color scale. These are raw counts from five attempts per release.],w:94%)
Of 222 combinations with zero G1 wins, 141 had at least one G3 win and 68 reached five. Six combinations moved in the opposite direction from some success to none. Five attempts leave substantial uncertainty about each underlying success rate.

To reduce the bias from selecting baseline failures, we identified combinations with four G1 misses and compared the withheld fifth result with the G3 mean. Averaging over all five ways to hold out a trial, those combinations contributed *31.5 of the 38.3 pp gain* (82%). This describes where observed progress occurred. A four-miss history can include tasks already solvable at low probability.
#pagebreak()
#title[More successes with fewer recorded actions]
#fig("calendar",3,[Points use the repository’s release dates and pool the two scaffolds for each model. The lines connect observed releases. Token counts reflect provider reporting conventions.])
Mean tool calls fell from 28.0 to 20.0 per trial (change −8.0, 95% interval −11.6 to −4.1). Five of six family–scaffold pairs used fewer calls in G3 than G1. Codex was the exception, moving from 19.9 to 20.5. Across the benchmark, total tool calls per recorded success fell from 170 to 37, including the cost of failed attempts.
#fig("phases",4,[Each trial contributes equal weight to ten bins of ordered tool calls. We omit submit and finish calls and exclude 25 trials with no remaining calls. Other includes file edits, workflow actions and unclassified tools.])
#head[The end of the trajectory changed most for code use]
Shell and code calls accounted for 25.0% of the final tenth in G1 and 42.4% in G3. The first tenth rose from 26.2% to 34.6%. Matching on task, family, scaffold and outcome across G1 and G3 still gave a *16.3 pp increase* in the final tenth (300 matched groups, interval +7.2 to +26.9 pp). Mean scientific tool calls fell from 9.3 to 5.0. Shell and code calls barely changed in absolute terms, from 6.8 to 7.3.
#fig("outcomes",5,[Shell and code share over normalized progress. Green indicates successful trials, orange indicates failures. Solid lines show coding scaffolds and dashed lines show ReAct.],w:93%)
Within 316 groups with both outcomes for the same model, scaffold and task, successful trials used 7.2 fewer calls on average when weighting environments equally. Excluding one failed 1,329-call trace reduced this difference to 5.0. Stopping after success can shorten a run. These comparisons cannot establish that imposing a tighter budget would help.
#pagebreak()
#title[What happens after a setback?]
#fig("feedback",6,[Left, mutually exclusive trial endings. Center, successes among coding trials with a logged tool error. Right, each point is a new best public circuit fit. Values above one mean smaller errors. Orange points mark worse held-out fits.])
#head[Fewer runs hit limits, but most failures followed a submission]
The number of attempts ending at a recorded budget or iteration limit fell from 336 in G1 to 157 in G3. Failures after a completed submission fell from 968 to 571. They still accounted for 78% of G3 failures (571 of 733). These operational categories cannot identify the scientific reason a submission failed.

Among 246 coding trials with a failed tool call or tool error message, 216 recorded another call and 91 ultimately passed. The conditional pass rate rose from 5/47 to 55/110. The tools, errors and agents in these groups changed across releases. ReAct logged no structured tool errors under this definition, so its recovery rate is unknown.
#head[Do better public fits predict better unseen measurements?]
We examined 90 G3 ReAct trials on six resistor-network tasks. We could reconstruct a candidate circuit in 82 traces. In 58, a later candidate strictly improved the best public fit. We selected the best public fit within each recorded message and evaluated each improvement against held-out readings.

Of 129 improvements, *103 improved held-out fit and 26 worsened it*. At least one reversal occurred in 22 of 58 eligible traces. Equal weighting of traces gives an 18.4% reversal rate, compared with 20.2% when each update receives equal weight.
#fig("circuits",7,[Left, trials with a recoverable candidate and trials meeting public or both error tolerances at each checkpoint. Right, a selected reversal in level 1, task 5, trial k2. The horizontal axis counts improvements after the first candidate.])
The illustrated candidate first improved public error from 7,873 to 1,839 times tolerance while held-out error rose by 13%. The final public fit reached 0.91 times tolerance, yet unseen error remained at 2.28 times tolerance. Across all traces, 48 met both thresholds by the end, compared with 19 at 90% progress. Late disclosure of a candidate can produce this pattern even if the agent found it earlier.
#note[*Interpretation.* We can observe which printed candidate best matched the supplied readings. We cannot tell whether the agent considered other candidates internally or recognized the reversal. A stronger experiment would record every candidate before revealing new measurements, then test how often agents revise proposals when fresh evidence contradicts them.]
#pagebreak()
#title[Does variety improve the odds of success?]
We compared the mix of tools used across repeated attempts, then asked whether alternating scaffolds could help when only five attempts are available. These analyses separate variation in observable actions from the practical value of trying another scaffold.
#fig("diversity",8,[Left, mean pairwise distance between attempts. Center, distance between families on the same ReAct tasks. Right, the change in observed five-attempt coverage relative to five coding attempts. Distance is half the sum of absolute differences in tool-category shares, ranging from zero to one.])
The five trials used more similar tool mixes when all five passed (mean distance 0.080) than when all five failed (0.147). Task difficulty can explain part of this association. Under ReAct, mean distance between families declined from 0.197 to 0.134, but the interval for the change included zero (−0.189 to +0.046). Similar tool use alone tells us little about the reasoning behind an action.
#head[Scaffold overlap and selection]
Across 486 model–task pairs, both scaffolds succeeded at least once on 214, only coding succeeded on 47, only ReAct on 30, and neither on 195. We compared policies by holding out one environment at a time and selecting the better scaffold on the remaining eight.
#table(columns:(1fr,auto,auto),align:(left,right,right),
[*Selection rule*],[*Pass\@1*],[*Difference vs coding*],
[Always ReAct],[33.87%],[−1.52 pp],
[Always coding],[35.39%],[—],
[Choose by family on other environments],[34.94%],[−0.45 pp],
[Choose by model on other environments],[35.39%],[0.00 pp],
[Choose after four pilots per scaffold on the task],[37.12%],[+1.73 pp],
[Choose using all five outcomes in hindsight],[41.03%],[+5.64 pp])
The hindsight result uses the same trials for selection and scoring. When we instead selected using four trials per scaffold and scored the remaining attempt, the gain shrank to 1.73 pp. This requires eight labeled pilots per task. The two rules trained on other environments showed no average improvement over always using the coding scaffold.
#head[Five attempts in total]
We enumerated all ways to sample five attempts without replacement from the two sets of five, holding the scaffold split fixed. Four coding attempts and one ReAct attempt gave the highest pooled coverage (54.13% versus 53.70% for coding alone, difference +0.43 pp, interval −0.26 to +1.11). This exploratory comparison uses raw trial coverage, which differs from the benchmark’s Pass\@5 estimator.
#note[*Discussion.* Gains across releases were large even where a scaffold choice learned on other environments added little. The late shift toward code deserves a controlled test. Randomize access to code execution during the final portion of a fixed budget and score intermediate candidates at common checkpoints. Cross the same portable scaffold with all families to separate agent design from model compatibility.]
#text(size:9.5pt)[*Uncertainty.* Intervals use 30,000 paired resamples of the nine environments. They describe sensitivity to the environment mix, conditional on observed releases and tasks. All subgroup analyses are exploratory. Each family uses a different coding scaffold (Claude Code, OpenHands or Codex).]
