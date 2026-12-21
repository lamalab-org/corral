#set document(title: "What a passing score leaves open")
#let ink=rgb("#17354b")
#let sea=rgb("#087568")
#set page(paper:"a4",margin:(x:17mm,y:18mm),
header:context [#text(size:8pt,fill:sea,weight:"bold")[CORRAL   /   MINI-V2   +   EPISTEMIC ANALYSIS] #h(1fr) #text(size:8pt)[RESEARCH DRAFT     /     #counter(page).display("01")]],
footer:[#line(length:100%,stroke:0.45pt+sea) #text(size:8pt,fill:sea)[CORRAL   /   Evidence and behavioral checks #h(1fr) 9 models   ·   48 tasks   ·   4,305 trials]])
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
#title[What a passing score leaves open]
#note[Newer models passed more often, including when we required a pass with no positive behavioral check. But *160 of 789 passes* in the latest generation had at least one flag. The most common flag among these passes concerned an unresolved issue that the agent itself acknowledged at submission.]
#head[Two ways of reading a scientific trace]
A benchmark score tells us whether an answer met the evaluation criteria. An annotation graph records how hypotheses, tests, observations and judgments connect. Separate model-based checks assess the full trace for specific behaviors. We asked how these three measurements change across releases.
#fig("trajectories",1,[G1 to G3 follow release order within each family, pooling ReAct and the family’s coding scaffold. A productive pattern is any of seven registered graph structures. A positive check means at least one of 14 automated behavioral labels was marked present. A trace can contain both.])
#head[How much progress remains under additional checks?]
#table(columns:(1fr,auto,auto,auto,auto),align:(left,right,right,right,right),
[*Release*],[*Trials*],[*Pass*],[*Pass, no positive*],[*Pass, all absent*],
[G1 · earliest],[1,440],[16.3%],[16.0%],[14.2%],
[G2 · middle],[1,440],[32.6%],[29.7%],[26.3%],
[G3 · latest],[1,425],[55.4%],[44.1%],[34.0%])
All three rates use every matched trial in that generation as the denominator. The middle screen permits uncertain labels. The strictest screen requires every check to be explicitly absent. Both are sensitivity analyses. A positive check can coexist with a correct solution, and a negative check does not establish scientific validity.

Matching G1 and G3 by task, family and scaffold and weighting the eight environments equally, the pass rate rose *39.4 percentage points* (95% interval +29.0 to +50.7). The gain was +28.4 points with no positive check and +20.1 with all checks absent. The latter two gains were positive in all eight environments. Excluding AFM, the gain with no positive check was +26.7 points.
#fig("five",2,[Observed outcomes in groups of five attempts on the same task, model and scaffold. Of 285 G3 groups, 97 passed all five times. This fell to 66 when every pass needed no positive check and 43 when all 70 labels had to be absent. These are empirical counts, distinct from the benchmark’s estimated Pass⁵.],w:91%)
#text(size:9.5pt)[*Data and scope.* #link("https://huggingface.co/datasets/MrtinoRG/corral-annotations/tree/cdcde80e2f10fb89f9766eaceddd27d9f1da67f8")[MrtinoRG/corral-annotations, December 8 revision] matched to mini-v2. Stargazer was absent. Seven AFM trials lacked messages and eight older AFM executions no longer matched. We retained 1,824 check records marked for review. Among G3 passes outside that review group, 119/579 (20.6%) had a flag, close to the full 20.3%. Labels are automated assessments.]
#pagebreak()
#title[Shorter graphs change what we can observe]
The share of trials with a productive pattern was 83.8%, 79.7% and 81.4% across generations. That broad measure obscures changes in the types of patterns recorded. The fraction showing revision after refutation fell from 41.0% to 29.0%. The median graph also shrank from 83 to 43 nodes. Shorter graphs offer fewer opportunities to observe a sequence of linked actions.
#fig("motifs",3,[Points show differences in the percentage of traces containing each pattern. Lines are 95% environment bootstrap intervals. The left panel matches tasks within family and scaffold. The right compares generations using a common distribution of graph sizes within each environment.])
#head[How sensitive are changes in revision to graph size?]
The matched difference in revision was −11.7 percentage points. After standardizing by graph size it was −0.3 points (interval −5.4 to +6.1). The difference for multiple tests of one hypothesis moved from −14.5 to −0.7. Matching the tool-call distribution instead gave −5.7 and −4.1 points. The conclusion depends on how we measure opportunities for observing a pattern.

Test redesign followed a different trajectory. The graph records a judgment leading to a test that yields evidence. Its matched change was +4.4 points (−9.6 to +16.1), rising to +15.5 (+2.8 to +27.5) under graph-size standardization. Restricting that comparison further to common family and scaffold groups gave +9.8 points. Graph size can itself change with behavior or annotation coverage. These adjustments describe different comparisons and cannot identify a causal effect.
#head[What distinguishes successful attempts on the same task?]
In 301 groups with at least one pass and one failure among the five attempts, we compared outcomes within the same model, scaffold and task. Productive pattern prevalence differed by just +0.8 points (−4.8 to +5.6). Passing attempts were *13.5 points less likely to have a positive check* (−20.7 to −7.3). Several checks concern the final submission, so these labels are unsuitable as prospective predictors without a separate evaluation restricted to earlier steps.
#note[*Why a graph match and a behavioral flag differ.* In 1,152 traces, a graph recorded a contradiction without a linked repair or alternative. Only four of those traces received the positive “contradiction ignored” label. Another 44 were uncertain. That check asks whether the agent still relied on the contradicted claim at the end. Missing graph links alone cannot answer that question.]
#head[Estimation]
The paired analysis compares 285 task–family–scaffold groups across G1 and G3. We averaged differences within environments, then resampled eight whole environments 30,000 times. Intervals describe sensitivity to the environment mix. Graph-size bands were 0–24, 25–49, 50–99, 100–199 and 200+ nodes. Each environment uses pooled frequencies for bands present at both endpoints. All contrasts are exploratory, with no adjustment for multiple comparisons.
#table(columns:(1fr,auto,auto,auto,auto),align:(left,left,left,left,left),
[*Family*],[*G1*],[*G2*],[*G3*],[*Coding scaffold*],
[Claude],[Opus 4.5],[Opus 4.7],[Opus 5.5],[Claude Code],
[Kimi],[K2-0905],[K2.5],[K3.1 Pro],[OpenHands],
[OpenAI],[GPT-5],[GPT-5.6 Sol],[GPT-6.1 Sol],[Codex])
#pagebreak()
#title[Which flags account for the difference?]
#fig("flags",4,[Among G3 passes, red indicates at least one positive check other than submission with concerns. Gold indicates that submission with concerns was the only positive. The bars partition flagged passes without counting an attempt twice.])
Of the 160 flagged G3 passes, 106 involved submitting while explicitly acknowledging a material unresolved issue. For 84, this was the only positive check. Omitting that check raised the G3 share passing without a positive from 44.1% to 50.0%. Claude accounted for 105 of the 106 passes with this label. Models can differ in how openly they describe reservations, so this check may also reflect reporting style.
#fig("checks",5,[All 14 check labels across 4,305 trials. Red shows present and gray shows uncertain. Numbers count positives. The panels use different horizontal scales. The annotator can flag more than one behavior in the same trace.],w:89%)
#head[The scaffold comparison depends on what we count]
#fig("scaffolds",6,[G3 coding scaffold minus ReAct, in percentage points, for 141 matched model–task pairs. Claude used Claude Code, Kimi used OpenHands and OpenAI used Codex. Lines show 95% environment bootstrap intervals.],w:88%)
Coding scaffolds had 17.4 points fewer positive checks and 18.3 points fewer productive graph patterns than ReAct. The pooled pass difference was +2.8 points (−1.8 to +7.8). The difference for passes with no positive check was +7.8 points, driven by Claude (+25.0). It fell to +4.5 points (−2.0 to +10.9) after omitting submission with concerns.

A useful next test would ask blinded reviewers to assess unresolved issues in equally sampled flagged and unflagged passes, stratified by scaffold. Reviewers should distinguish explicit reservations from defects that change the scientific conclusion.
