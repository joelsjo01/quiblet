# Training Bonsai to repair unfamiliar models

[Case data and model revisions](models.md) · [Local setup](running.md)

Links under `artifacts/` and `data/` refer to evidence on the collection machine. The repository includes the methods and recorded findings.

**Stage 4 · 25 December 2026.** Train Bonsai to write, test and revise its own repair programs on the 16 GB M4. The [local trainer](../quiblet/learning) keeps the packed weights frozen and fits separate adapters. The [adapter comparison](#learning-to-test-and-submit-a-weight-edit) and [workspace comparison](#workspace-comparison-with-the-investigator-held-fixed) found verified repairs only on extraction. The [revised workspace](#revising-the-guided-workspace) supports the next supervised comparison before RL.

**First milestone.** A reloadable Bonsai adapter independently improves recovery on a separate development update while satisfying preset gain-retention and damage limits. Give frozen Bonsai the same improved workspace, information and budget. A higher submission rate is useful, but cannot establish better repairs. One success establishes feasibility. Transfer requires repeated evidence across unrelated updates.

| Order | Work | Evidence needed to proceed |
| --- | --- | --- |
| 1 | Repair memory, check grading, preassign case lineages | Reconstruct the recorded decisions and distinguish unchanged, rollback and harmful patches |
| 2 | Test a local adapter and one verified demonstration in parallel | The adapter survives reload and the demonstration produces a reproducible repair |
| 3 | Mix full examples with corrections, then remove the teacher | Fresh student attempts yield distinct, independently measured outcomes |
| 4 | Compare paired RL with further supervised training | Better unaided repairs justify the extra compute on separate development cases |
| 5 | Freeze the comparison and evaluate once | Report gains, losses, cost and uncertainty on protected cases, including failures |

## Lessons from the first full-day investigation

The [TactLM Qwen 0.5B screen](../artifacts/qwen05b-baseline/status.json) scored 1,122 questions per checkpoint. Math fell from 83 to 29 out of 192. Instruction following rose from 62 to 79 out of 192, with a conservative paired 95% interval of −1.3 to +18.6 percentage points for the gain. The observed gain deserves further checking. This [exploratory pair](../data/generated/qwen05b-open/update/qualification.json) stays in development. Keep the separate prompt-wording finding outside investigator inputs. The Qwen Coder 1.5B benchmark remains on hold.

The [24-hour run](../artifacts/bonsai-qwen05b-repair-20261130/run.json) ended on 1 December with 303 turns, 204 executions, zero formal tests and no submission. By turn 112 Bonsai had recorded the regression. Its first 187 unaided turns produced no repair. After three operator interventions, its [50/50 blend](../artifacts/bonsai-qwen05b-repair-20261130/session/action-205-000.json) recovered 6/8 lost math answers and retained 4/6 gains on [14 selected practice questions](../artifacts/bonsai-qwen05b-repair-20261130/session/benchmarks/214/result.json). Those gains comprise 2/4 standard instruction questions and 2/2 extra length questions. The sample contained no answers both checkpoints got right. Both successful benchmarks used the same saved patch.

Across 299 completed calls, the first token arrived after a cumulative 10.45 hours. Subsequent generation took 12.41 hours. Of the former, 8.39 hours occurred on turns with a fresh briefing. These are elapsed times from the first token in each `tokens.jsonl` and `generation_seconds` in the [session record](../artifacts/bonsai-qwen05b-repair-20261130/session/session.json). They include runtime overhead. The 303 generation calls used 98.8% of the total day including setup and interruptions. Shrinking targets alone barely addresses this run's cost. With more frequent experiments, target grading may become significant.

## Harness engineering for a frozen Bonsai

**15 December 2026 · Research and proposed experiments.** In 24 hours Bonsai issued 204 execution commands, identified a regression and submitted no repair. First test whether introducing the executable experiment earlier in the assignment improves independently verified repairs. Hold the model, tools, case and budget fixed. The effect is unknown.

The [experiment schedule and operating instructions](harness-experiments.md) describe the matched runner. On 15 December a [fresh public census](../artifacts/harness-public-20261215/7a408f24ac6b724a7dccd8c1a3e2e1862c437d9824ee7e0c3269ac1a6fc22d9c/screen/status.json) took 250 seconds through publication. All 698 endpoint results matched the previous run on token IDs, answers, stopping reasons and grades. With the local tokenizer the guided control took 4,418 tokens, the program-first variant 4,478 and medium reasoning 4,380. Changing only post-test memory preserved the control's opening tokens. The first comparison measures the combined effect of wording, order and the additional 60 tokens. Public replay carries no independent repair label.

### Bonsai 2.5 investigator

**15 December 2026.** The [first opening comparison](../artifacts/harness-opening-20261215/report.json) used Bonsai 2. Both openings produced zero formal tests and zero submissions across three starts each. Five attempts exhausted eight turns, one reached 75 minutes and 12 of 20 executions failed. This single public case cannot distinguish a general model limitation from the effects of the workspace or decision budget.

The sole current investigator is [Ternary Bonsai 2.5 27B, MLX 2-bit](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit/tree/aa432fd0e17612f6684e728d4d3c42b6656bcabb). [PrismML reports better multi-step tool use](https://prismml.com/news/bonsai-2-5-27b). The model fits the same text architecture. Keep native precision, sampling, tool schemas, case, seeds, openings and budgets fixed. Reuse no earlier adapter, optimizer, prompt cache or learned features. Each training tensor file records the base weight digest. Use new study and run directories.

The [tokenizer replay](../artifacts/bonsai25-validation/prompts.json) reproduced all 492,071 token IDs in the 48 archived prompts. The merge rules changed serialization only. At native precision, [Quiblet and the publisher’s text loader](../artifacts/bonsai25-validation/parity-56fsux39/report.json) matched bit for bit on 993,280 logits across one prefill and three cached steps. Both use the installed MLX-LM Qwen blocks. This checks text loading and packed projections. Vision and speculative decoding stay disabled. These measurements establish compatibility only.

The [initial 2.5 run](../artifacts/harness-bonsai25-opening-20261215/registration.json) was stopped during the migration audit. Exclude it from the comparison. A [fresh preview](../artifacts/bonsai25-validation/fresh-clock-preview/registration.json) had the same lengths but different tokens because the opening includes two timestamps. Reusing the previous logical clock reproduced both message and token hashes, with 4,418 tokens in the current opening and 4,478 in program-first. Each start gets a new real timer. Later context can diverge with elapsed time and actions.

The [2.5 MLX loader](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit/blob/main/runtime/runtime.py) shares Hadamard transforms across compatible projections. The [earlier loader](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-mlx-2bit/blob/main/runtime/runtime.py) computed each separately. Quiblet now checks the block size and sign vectors before linking projections. During inference it reuses a result only for the same input in the expected order on one thread. All 128 groups matched. A full forward pass went from 402 transforms to 258. [Publisher parity](../artifacts/bonsai25-validation/parity-332h_hgr/report.json) again matched all 993,280 logits exactly. The [training probe](../artifacts/bonsai25-validation/numeric-shared/probe.json) reproduced the sampled tokens, likelihoods, gradients and optimizer continuation. Compare the deployed model and runtime together, reporting progress at equal decision counts as well as elapsed time.

On the M4, a [standalone timing comparison](../artifacts/bonsai25-validation/rotation-timing.json) used one loaded model, a synthetic 217-token prompt, 32 sampled positions, fresh attention state and six pairs in alternating order after warmup. Token IDs and all 7,946,240 log probabilities per repeat matched bit for bit. Sharing reduced median paired elapsed time by 0.91% and peak MLX allocation by 10.5 MB. One pair slowed down by 2.5%. This excludes loading and tool execution. Keep sharing for the verified reduction in work and memory. Full investigation speed and repair quality remain open.

[PrismML’s migration guide](https://docs.prismml.com/models/bonsai-2-5-27b) recommends thinking with `min_p=0`, which was already set. The optional [multi-token prediction head](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit#run-with-the-optional-mtp-head) has published greedy checks on MLX. Adoption requires local evidence on sampled tool turns, including likelihood accounting, cache reuse, memory and elapsed cost.

### What stopped the first six Bonsai 2.5 investigations?

**16 December 2026.** The [completed opening pilot](../artifacts/harness-bonsai25-shared-20261215/report.json) produced 10 successful executions in 25, two saved diagnostic scripts and zero formal tests or submissions. Across the six starts, 46% of investigation time went into the eighth and final decision. By then testing and submitting could no longer both fit. After decision six, none had a runnable repair and five still had over 55 minutes. These observations identify an opportunity cost. They cannot establish that extra decisions solve it.

Ten turns with path or terminal errors took about 34 minutes. Three turns with incorrect checkpoint keys or safetensors access took about 85 minutes, concentrated in two starts. The relevant idioms appeared earlier and had left the working context by the failing calls. These durations include generation and other work on the same turns. They are not recoverable time estimates. The [new opening](../quiblet/team_prompts.py) keeps a short example visible and explains when testing and submission must occur. It preserves all tools and the repair decision.

The [next comparison](harness-experiments.md#overnight-comparison-on-16-december) separates implementation, autonomous work and selection after context reconstruction. A [scripted 50% blend](../artifacts/harness-overnight-20261216/preflight/test/test.json) took 148.5 seconds to generate and measure on 178 fit and 171 public verification questions. It recovered 7/10 and 17/24 losses, kept 10/16 and 10/14 gains, and broke 2/35 and 2/33 stable answers respectively. This is a conventional practice measurement. The first 16 items of each split contain no binary losses or gains. The [frozen screen](../quiblet/screen_selection.py) generates a complete split even for a shorter request, so use full public feedback here.

### What the overnight harness comparison established

**17 December 2026.** The [results audit](../tools/bonsai_results.py) verified all 16 primary starts in the [registered study](../artifacts/harness-overnight-20261216/study/study.json). The optional third seed did not fit. All starts used the same exposed TactLM update. No student submitted a version.

- **[Autonomous investigation](../artifacts/harness-overnight-20261216/study/autonomous/report.json).** Six of eight starts saved Python source. None produced a reusable repair or called test. All eight hit the 50-minute deadline during generation. The unfinished final responses accounted for 7,548 of 24,002 active seconds. The different announced decision budgets may have shaped earlier choices, but no run ended by exhausting its decision count. Neither the workspace guide nor medium reasoning showed an advantage on the main endpoint.
- **Assisted implementation.** [One start](../artifacts/harness-overnight-20261216/study/runnable-121/report.json) tested the supplied midpoint program unchanged on its first decision. The [other](../artifacts/harness-overnight-20261216/study/runnable-232/report.json) did not. Both [first](../artifacts/harness-overnight-20261216/study/specified-121/report.json) and [second](../artifacts/harness-overnight-20261216/study/specified-232/report.json) specification starts left the stub unchanged. Mac sleep interrupted the latter three runs, so avoid comparing their speed.
- **[Selection after reconstruction](../artifacts/harness-overnight-20261216/study/selection/report.json).** Both current-memory starts passed test numbers to `scores(result=...)`, which accepts only benchmark numbers. All six requests failed. Compact memory showed both measured summaries, but both 12-minute starts expired before completing a call. Neither condition demonstrated selection. The two supplied blends had a genuine tradeoff. Across both public splits, the 50% blend recovered 24/34 losses and retained 20/30 gains. The 25% blend recovered 14/34 and retained 23/30. Each broke 4/68 stable answers.

Retain the control for comparison. Test explicit retrieval by test number, with a direct example and measured version identity. Check that the investigator can retrieve and compare both results before judging its selection. A short deadline on one update cannot establish how well a harness supports a day-long investigation.

### The integrated workspace candidate

**17 December 2026.** The [completed audit](../artifacts/harness-overnight-20261216/audit-17.json) and raw calls suggest two different problems. A program that never gets written cannot benefit from better selection. A measured program can still be lost to a broken lookup. Address both before judging frozen Bonsai over a full day. The [registered runs](harness-experiments.md#one-day-with-the-integrated-workspace) test workflow completion. No variant has earned promotion.

| Observation | Decision and remaining risk |
| --- | --- |
| Five of five autonomous terminal calls used unsupported syntax. Two Python calls expected the case directory in the environment. Other errors involved invented paths and tensor access. | Give terminal and Python workers the same validated paths, show supported calls at the error and keep a working checkpoint example visible. Both failed environment reads ran successfully unchanged. Arbitrary shell chains stay disabled. Hints may be irrelevant to a custom file. |
| Six starts wrote exploratory code. None defined a repair. Seven listed the empty workspace immediately. | Bring the experiment and supplied public evidence forward. Show Python files on rebuild. Give one factual reminder after a repeated unchanged read with saved Python and no valid test. No forced edit, read quota, automatic patch, compulsory plan or extra investigator. |
| Six attempts mixed up test and benchmark numbers. Later writes can change the meaning of a filename. | Use `scores(test=N)` for a tested program and `scores(result=N)` for a patch benchmark. Keep the two latest valid measurements through failed revisions. Compare the entry file and all Python helpers with the tested snapshot separately. The live view summarizes both splits. Exact public results, logs and code remain retrievable. |
| Medium and xhigh both produced zero autonomous tests. Every 50-minute start expired during generation. | Keep the [publisher's default xhigh setting](https://docs.prismml.com/models/bonsai-2-5-27b) and allow a full active day with no pilot turn cap. A longer budget may permit more unproductive work. Exact loop recovery stays active. |

This design takes the practical interface and feedback lessons from [SWE-agent](https://arxiv.org/html/2405.15793v2) and [Anthropic's tool experiments](https://www.anthropic.com/research/writing-tools-for-agents). [Niklaus's transfer comparison](https://joelniklaus-harness-optimization.hf.space/) cautions against copying a prompt strategy across model families. [AIRA](https://arxiv.org/html/2507.02554v1) motivates improving a single experiment before adding search. Those results do not establish an effect here.

**Paging trade-off.** Fixed-call replay reproduced all 131 original token sequences and cache hits across the [six 2.5 pilot starts](../artifacts/harness-validation-20261217/read_pages.pilot.json) and [eight overnight autonomous starts](../artifacts/harness-validation-20261217/read_pages.json). Changing only bare file reads from 12,000 to 4,096 characters reduced uncached prompt tokens from 392,165 to 325,123 and rebuilds from 26 to 16. A 2,048-character page cut off the model loader before the weight reader. A 4,096-character page includes both. Explicit lengths and offsets remain available. Short pages can prompt extra reads.

With the same archived actions and elapsed times projected into a day, the integrated candidate used 330,935 uncached tokens and 17 rebuilds against 322,081 and 16 for the equally paged control. The extra workspace state has a cost. Both projections use the corrected tools. No investigator sampled these prompts. [Pilot projection](../artifacts/harness-validation-20261217/integrated.pilot.json) · [Overnight projection](../artifacts/harness-validation-20261217/integrated.json)

**Integrity checks.** All six failed lookups returned the intended public results after changing only the selector. Across two candidates, 636 binary and 62 numeric rows matched the public measurements. [Synthetic context stress](../artifacts/harness-validation-20261217/context_stress.json) retained both candidates and detected helper changes through 149 rebuilds in 305 prompts. A scripted integration crossed both pilot ceilings, paused and resumed. A separate submission replayed the measured code after its workspace copy had been overwritten. These are engineering checks only.

**Live selection check.** The [full suite](../artifacts/harness-validation-20261217/suite.log) passed all 461 tests. The [new assisted setup](../artifacts/harness-validation-20261217/selection-preflight.json) regenerated both programs and reproduced all 698 previous public answers and grades exactly. After a forced rebuild, seed 121 used all twelve binary outcome counts correctly in [its own calculation](../artifacts/harness-validation-20261217/selection/attempt-000/session/action-005-000.json). It omitted the continuous metrics and chose its own weighting. No score lookup was needed. This shows use of the retained evidence. It leaves spontaneous adoption of the new lookup unmeasured.

The first decision took about 46 minutes. With 838 seconds and two decisions left, Bonsai [replaced the 25% program](../artifacts/harness-validation-20261217/selection/attempt-000/session/action-006-000.json) with a 75% variant. The next update identified the changed file and the availability of the frozen versions. The [hour expired](../artifacts/harness-validation-20261217/selection-audit.json) during generation. The student neither tested its revision nor chose a program. Keep the day candidate frozen. The short diagnostic had too few remaining decisions to both measure the new revision and submit it. The day run removes that restriction and still requires explicit selection.

A [separate host execution](../artifacts/harness-validation-20261217/posthoc/summary.json) of the exact 75% revision took 155 seconds. It recovered 8/10 losses on fit and 21/24 on verification, retained 7/16 and 4/14 gains, and broke 1/35 and 2/33 stable answers. Compared with 50%, that is five more recoveries, nine fewer retained gains and one fewer stable answer broken. The revision was executable but made a consequential trade-off. This measurement is outside the student's time, score and context. It confers no autonomous test or selection credit.

### Decision after the full day

**18 December 2026.** The [completion audit](../artifacts/harness-validation-20261217/day-audit.json) at commit `5d1b089` verified the unaided, public TactLM run. Seed 121 completed 441 decisions and timed out during generation 442. It made 556 calls, executed 175 of 232 commands successfully, and repeated 99 of 183 file reads. Generation took 83,503 of 86,400 active seconds. It made zero formal tests, saved no patch and submitted nothing. No replay, independent reward, teacher or training was involved.

**What failed.** On turns 328, 370 and 415 the same [diagnostic script](../artifacts/harness-day-20261217/attempt-000/session/workspace/diag_interp.py) tried weight interpolation in memory and reported zero eligible math losses. It changed both the answer parser and the generation allowance. Regrading the same 27 saved public fit endpoint pairs gives seven losses under the host rule, one with the script's parser on full responses, and zero with either parser after cutting the answers to 128 tokens. All 25 correct originals across 54 public math questions went beyond that cutoff. This isolates a measurement problem in saved responses. Different live generation and precision prevent treating it as an evaluation of the student's patches. Teach checking against known endpoints and revising from measured evidence.

**Engineering decision.** Use the [integrated workspace](../configs/investigator_bonsai_from_scratch.json) for standalone and learning runs, including compact test memory and 4,096-character default reads. Learning additionally fixes the assignment, disables web and declares a common decision ceiling. Historical pilot arms retain their original settings. The day failed its completion criterion. Standardizing the interface is an operational choice requested after that result. The matched multi-case promotion experiment was deferred. No causal harness improvement or model ceiling follows from one exposed case.

<details>
<summary>Read the full study, from the legal benchmark and Bonsai trace to the comparison design and training implications</summary>

### What should change before training?

Quiblet asks one model, Bonsai, to investigate a second model whose weights have changed. A good intervention recovers a lost ability, preserves useful learning and leaves previously sound behavior intact. Bonsai must express its method as a program that can run again from clean inputs. That last requirement changes what counts as success.

The **harness** is the software around the investigator. It determines what Bonsai sees, how it acts, which evidence survives a context rebuild and how it submits work. A harness can lose a discovery the investigator already made. It can also quietly do the research for the investigator. The evaluation must detect both errors.

| Question | Evidence that would answer it |
| --- | --- |
| Can the environment help? | Frozen Bonsai produces more verified repairs on matched starts after one change. |
| Has Bonsai learned? | A trained investigator outperforms frozen Bonsai with the same environment, evidence and budget. |
| Has it discovered a reusable method? | Its frozen source transfers to new target pairs without another investigator call. |

**Where does the investigation stall?** If Bonsai writes and tests programs but loses the results, prioritize memory. If it runs sound experiments and repeatedly chooses damaging changes, investigate training.

### What the legal benchmark measured

The [Hugging Face video](https://www.youtube.com/watch?v=yZS9o1nhwBw) introduces [Joel Niklaus's experiment](https://joelniklaus-harness-optimization.hf.space/). A separate model proposed changes around frozen DeepSeek V4 Pro. The team used 24 development matters with three trials each and held out 100 other matters from 1,251 public tasks. The figures below come from the research report and repository. The researchers constructed their own split, which limits comparisons with [Harvey's leaderboard](https://www.harvey.ai/blog/legal-agent-benchmark-initial-results).

| Held-out outcome | Original | Optimized |
| --- | ---: | ---: |
| Individual rubric criteria passed, pooled | 63.4% | 80.1% |
| Matters passing every criterion | 0 of 100 | 5 of 100 |
| Mean tokens per matter | 1.76 million | 2.19 million |

The [test protocol](https://github.com/JoelNiklaus/harness-optimization/blob/main/legal_agent_bench/README.md) used one trial per matter, a Sonnet 4.6 judge and reruns for transient provider failures. The 16.7 percentage point increase in criteria is substantial. Only five additional matters passed completely. Mean token volume rose about 24%, including a final design with extra auditing. These observations leave the equal-compute effect unresolved.

**Where the improvement entered.** The [candidate history](https://github.com/JoelNiklaus/harness-optimization/blob/main/legal_agent_bench/HARNESSES.md) records the following cumulative development sequence. Each row inherits earlier changes, so individual increments cannot isolate causes.

| Development configuration | Criteria passed | All passed |
| --- | ---: | ---: |
| Original | 63.1% | 0% |
| Analysis instructions | 69.0% | 0% |
| Drafting instructions | 72.8% | 1.4% |
| Deliver files to the required location | 79.2% | 1.4% |
| Block an empty submission | 78.7% | 0% |
| Additional factual check | 80.6% | 0% |
| Markup instructions and repetition check | 82.7% | 2.8% |
| Wider audit and voting | 83.3% | 4.2% |

The largest step, 6.4 points, came when existing files reached the grader. Complete success stayed flat at that step. The [intermediate harness](https://github.com/JoelNiklaus/harness-optimization/blob/main/legal_agent_bench/README.md) gained 13.5 points on Pro, 14.4 on Flash and only 0.4 on Nemotron-3 Ultra. The authors report that fewer crashes on Nemotron were largely offset by weaker performance on completed tasks. Separate mechanical reliability from model-specific guidance.

### Where Bonsai spent the day

In the [TactLM Qwen 0.5B session](../artifacts/bonsai-qwen05b-repair-20261130/session/session.json), Bonsai recorded the regression by turn 112. Its first explicit writes, on turns 173 and 177, produced supporting data and an analysis script. The session ended after 303 turns, 204 execution commands, three operator interventions, zero formal tests and no submission.

| First 187 turns, before operator assistance | Observed |
| --- | ---: |
| Parsed actions | 228 |
| Python calls / distinct source strings | 99 / 99 |
| Successful / execution error / memory limit | 68 / 30 / 1 |
| Read calls returning text / repeated pages | 46 / 28 |
| Turns spent exclusively on repeated pages | 19 |
| Patch benchmarks / formal strategy tests | 0 / 0 |

Repeated pages occupied about 1.02 hours of generation in those 19 turns. Some information may already have left the active context. Even recovering every minute would leave the central question open. Why did the investigator never turn its diagnosis into a tested method?

With assistance, a [50/50 blend](../artifacts/bonsai-qwen05b-repair-20261130/session/benchmarks/214/result.json) recovered six of eight selected losses and retained four of six gains. The 14 questions contained no stable controls. Two successful benchmarks used the same saved patch. The remaining 88 turns contained 69 more Python calls, no further benchmark and no strategy test. This is evidence of a stalled investigation, with no established cause.

**Would the video's guard have fired?** The [legal agent's code](https://github.com/JoelNiklaus/harness-optimization/blob/main/legal_agent_bench/agents/matter_audit_allwork.py) looks for 16 consecutive near-identical calls when usable output is missing. Across all 353 Quiblet actions the longest exact streak was one. Using the same tool and the first 200 characters of serialized arguments gave five. Tool name alone gave 17, including different Python programs. The approximate rule misses the stall. A name-only rule risks interrupting useful exploration.

The current workspace has better continuity and full-practice feedback. This older trace motivates a fresh baseline. It cannot estimate today's failure rate.

### Which research transfers to Quiblet?

**Improve one experiment before multiplying attempts.** In [AIRA, sections 4 and 5](https://arxiv.org/html/2507.02554v1), revised experiment operations raised the MLE-bench Lite medal rate from 39.8% to 45.5% with greedy search held fixed. Completion tokens per operation roughly doubled on average. Sophisticated search had limited value with weak operations. First establish a reliable single experiment. Later compare branching against independent attempts with the same total time.

**Planning takes time.** On SWE-bench Verified with a 128k context, [a coding-agent study, tables 3 and 6](https://arxiv.org/html/2609.20804v1) found that planning reduced endings without edits from 68.6% to 27.8% for Nemotron-3 30B. Resolution rose from 13.6% to 25.2%, while median turns rose from five to 40. On the 120B model, no-edit endings rose from 15.6% to 24.4%. Test one question about the next decision before requiring a recurring plan.

**Failures can be valuable memory.** In [ACED, appendix G, table 11](https://arxiv.org/html/2610.14381v2), Qwen3.8-27B's acceptance rate in synthetic causal repair environments rose from 4% with notes and the last result to 19% with full history. The effect varied across models. A compact record of failed interventions could help Bonsai avoid rediscovery. Only a comparison against the current history can establish that.

**Advice can interfere.** In [TransHarness, tables 2 and 4](https://arxiv.org/html/2611.33757v3), a trigger-based intervention on 113 DeepSWE tasks moved success from 73.2% to 76.4%. The paired 95% interval for the difference ran from -2.4 to +8.8 points. Keeping the trigger and prescribing a solution scored 65.5%. On a support benchmark, [Anthropic's tool-call reviewer](https://claude.dev/blog/unhobbling-agent-harnesses/) raised cost per ticket by 89% without improving accuracy. A factual reminder deserves a test only where a specific stall persists.

These studies suggest mechanisms to test. None measures selective neural repair by Bonsai on a 16 GB Mac.

### Make the first experiment executable

The [current assignment](../quiblet/team_prompts.py) already asks for a tested program. It also explains file navigation and saved-patch benchmarking before detailing how to write that program. A plausible interpretation is that the investigator should finish understanding everything before it starts preparing a submission. The trace cannot distinguish that reading from inadequate coding skill, excessive reasoning time or uncertainty about the scientific method.

**Change only the opening.** Present the program interface earlier and make its experimental use explicit. Retain all public evidence, native tools, free-form Python, execution restrictions and explicit selection. An example for the guided repair assignment follows.

> Use the supplied public results to find one uncertainty that would change your next experiment. When the evidence warrants a weight change, write the smallest experiment that could prove your idea wrong as `investigate(case_dir, output_dir)` in a Python file. Use `test` to run it on both public splits. A separate patch benchmark is optional. Examine what the intervention recovers, preserves and damages. Revise or reject it, then use `finish` to choose a tested version.

The wording supplies neither a diagnosis nor a repair recipe. Keep the separate neutral assignment for discovery and healthy controls. It must leave the investigator free to preserve the updated weights.

| If the next runs show... | Investigate next |
| --- | --- |
| No runnable source | Can Bonsai implement a specified idea in a separate diagnostic exercise? |
| Runnable source, no test | Check the time left, failed writes and friction in the testing interface. |
| Valid tests, no selection | Check whether outcomes and version identities survive context rebuilds. |
| Frequent submissions, destructive repairs | Examine experimental design and candidate selection against rollback and blends. |

The initial review favored combining writing and testing. A failed write could leave stale code in place, and an automatic test could spend the remaining budget prematurely. If this bottleneck is observed, a future combined action should test the exact newly supplied source, record its digest and fail atomically. Selection stays explicit. A host-generated wrapper around a patch would compromise the claim that Bonsai authored a reusable method.

### What should survive a context rebuild?

In the old session, a measured patch disappeared from the live prompt between [turn 218](../artifacts/bonsai-qwen05b-repair-20261130/session/protocol-218.json) and [turn 219](../artifacts/bonsai-qwen05b-repair-20261130/session/protocol-219.json). By [turn 296](../artifacts/bonsai-qwen05b-repair-20261130/session/protocol-296.json) a note conveyed an inaccurate interpretation. The [current controller](../quiblet/continuity.py) keeps the latest three patch measurements and references to older results. It removes detailed formal-test evidence from the compact list of tested candidates. A valid execution alone says little about repair quality.

**A worked example.** The following numbers come from a later [scripted midpoint blend](../artifacts/screen-final/probe-ek3af92d/blend.json) over the binary questions in a larger public evaluation. They describe a different experiment from the assisted 14-question measurement. Both splits are visible to the investigator.

| Binary outcome | Practice | Public verification |
| --- | ---: | ---: |
| Previously lost answers recovered | 7 of 10 | 17 of 24 |
| Useful gains retained | 10 of 16 | 10 of 14 |
| Previously stable answers broken | 2 of 35 | 2 of 33 |
| Solved after both checkpoints failed | 4 of 101 | 5 of 85 |
| Correct before and after the edit | 51 to 54 of 162 | 47 to 63 of 156 |

On practice, the blend recovered seven lost answers and solved four questions both checkpoints missed. It also erased six gains and broke two stable answers. The net increase of three hides the trade-off. The next experiment might ask whether the same recovery is possible while preserving those six gains. Bonsai decides how to test it.

**Proposed record.** Keep the test number, source and patch digests, changed-file status, split, coverage, denominators, continuous metric shifts, error state and a few changed example IDs. Compare with the last distinct candidate, including a rejected one. A missing group means insufficient evidence. Preserve exact results on demand and distinguish model notes from measurements.

**A check on the comparison.** A change confined to post-test feedback cannot affect the first test. If the prompts diverge earlier in a deterministic replay with the same clocks, tools and seed, the comparison has another difference. Test memory separately from the opening.

### Time, context and the cost of intervention

During the [24-hour run](../artifacts/bonsai-qwen05b-repair-20261130/run.json), investigator generation calls occupied 98.8% of elapsed time. For the 299 completed calls, 10.45 hours elapsed before first tokens and another 12.41 hours during subsequent generation. Calls starting with a fresh briefing accounted for 8.39 hours of first-token delay. That delay includes runtime overhead. Faster target grading alone would have saved little on this run. Its importance will grow if Bonsai begins testing frequently.

| Measurement | What it establishes |
| --- | --- |
| 2,885 of 4,136 opening tokens | The 21 tool definitions occupied about 70% of one offline prompt. Exact prefix caching can reuse these tokens. |
| 1,248,657 to 705,562 uncached tokens | [Fixed-history replay](../artifacts/bonsai-continuity-validation/repair.json) projects a 43.5% reduction. It cannot predict live choices or wall time. |
| 45,946 to 27,063 tokens over four prompts | [Shorter read pages](../artifacts/learning-paging-review/fixed-page-counts.json) save 41.1% with later requests fixed. Additional reads could erase the saving. |

**Reasoning effort.** Compare [the current xhigh setting](../configs/investigator_bonsai_from_scratch.json) with [Bonsai's medium setting](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF#best-practices) from fresh starts. The [pinned template](../data/cache/investigators/bonsai-2.5-27b-mlx/chat_template.jinja) places the xhigh instruction before the tools. Medium retains thinking without a hard length cap. Switching mid-run could invalidate a long cached prefix. Measure completed experiments and verified outcomes per hour, including failed attempts.

**Context and reminders.** Keep the 15,360-token prompt ceiling and 10,000-token rebuild target fixed initially. Later, compare removing redundant descriptions or changing page size one at a time. Preserve tool access and exact retrieval. Test a single factual reminder only when unchanged evidence recurs, no comparable result has emerged and time to test and select is running short.

> You revisited the same evidence. No strategy has been tested. Two decisions remain. Testing and selecting a program require one decision each.

This example applies only if the stated facts hold. Suppress further reminders until the evidence changes. Useful exploration may include revisiting an old observation in light of a new hypothesis. Avoid read quotas, compulsory edits and rewards for activity.

### A fair test of the harness

The [policy evaluator](../quiblet/learning/evaluation.py) requires distinct policy identities and matched configurations and opening prompts. That is appropriate for comparing learning. A frozen-harness study needs a separate comparison that fixes the policy and permits only the declared environment difference. Keep the existing training checks intact.

**Primary outcome.** Count independently verified selective repairs per assigned start within equal time and resource limits. Freeze the selected program and patch before checking. Re-execute from clean inputs on a fresh panel unavailable to the investigator. Require predeclared recovery, gain retention, stable-answer protection, critical-item and resource limits. Report each component and every failure. Both public splits are development feedback.

| Hold constant | Record and compare |
| --- | --- |
| Investigator weights, sampler, seed and starting case | Time to first evidence, runnable program, patch, formal test and explicit selection |
| Tool access, public inputs, target runtime and grading | Repeated pages, failed calls, tested versions, selection errors and false alarms |
| Wall budget, turn allowance, initial cache conditions and isolation | Actual tokens, cache reuse, worker memory, inference, grading, retries and total time |

Compare unchanged weights, full rollback and a public-selected blend. Allow conventional methods to use the budget saved on investigator inference. Report guided and blind assignments separately. The [current case checks](../quiblet/learning/cases.py) and [training plan](../quiblet/learning/plan.py) expect repair cases. A separate neutral comparison should include both healthy and regressed updates under identical wording. Measure appropriate abstention and damaging false positives there.

**Generalization.** Preassign mechanisms and checkpoint ancestry before producing variants. Separate natural from constructed cases. Pair seeds within case, then summarize across independent lineages. With few groups, report observations and limits directly. Extra seeds on one regression do not create independent regressions. Reserve final cases until methods and selection rules are frozen.

**What could fool us?** Faster submissions can increase the number of damaging edits. Better public scores can reflect repeated selection on the same examples. A shorter prompt can leave more time to think even if its wording teaches nothing. Record prompt length and actual compute. If the opening wins, compare it with a length-matched reordering before attributing the gain to its wording.

### How much time would a fair pilot need?

The [three-turn trial](../artifacts/learning-pair-5/validation/study.json) allowed 480 seconds per attempt. Bonsai spent both attempts inspecting material. Under the [action protocol](../quiblet/team_investigator.py), testing and finishing each occupy an exclusive turn. Starting empty, even the shortest path needs one decision to create a program, one to test and one to select it. Opening with only inspection exhausts that margin.

The [six-turn trial](../artifacts/learning-verified-study/study.json) allowed 900 seconds. Both attempts timed out during their fourth generation. They counted as failures and yielded no policy-gradient update. These were engineering checks on one constructed task with different masks and budgets. They establish neither a capability ceiling nor a benefit from training.

| Historical generation windows | Measured time |
| --- | ---: |
| Six consecutive turns, median of 182 windows | 27.3 minutes |
| Six-turn windows within 15 minutes | 12 of 182 |
| Eight consecutive turns, 90th percentile of 180 windows | 56.0 minutes |

These windows overlap and omit tool execution. An old run under different conditions provides a starting estimate for calibration only.

**Proposed pilot on the 16 GB M4.** Calibrate current timings, then predeclare the limits. A starting design is three matched seeds per opening, eight decisions and 75 minutes per attempt. Six sequential foreground attempts would allow at most 7.5 hours of investigation time, plus preparation and independent grading. Counterbalance order, reset workspaces and caches, use the same machine conditions and record system memory pressure. Verify equal opportunities to test. Record timeout and infrastructure failures separately.

Use the pilot to locate the first stage where a difference appears. If both openings fail before authoring, move to capability diagnostics. If authoring improves, check whether independent outcomes follow across additional eligible cases. Six attempts cannot establish superiority. Keep TactLM in development, the 1.5B benchmark on hold and final panels sealed.

### Where targeted teaching can help

The [local training record](../artifacts/learning-verified-study/study.json) has no verified student repair and no policy update driven by different repair rewards. Scripted success validates execution and checking. A run that never reaches a decision about a real intervention gives little information about the quality of that decision.

**Correct the decision that failed.** In [Co-Evolving Harnesses and Models, table 1](https://arxiv.org/html/2609.09134v2), full expert imitation under an evolved harness reduced a Qwen3-Coder-30B-A3B model's scores by 4.2 to 29.9 points across seven enterprise tasks. Under the baseline harness, imitation gained 6.5 points on average. Local corrections on six tasks with room to improve raised the mean from 74.8% to 83.0%. The teacher's value depended on the student's working environment.

**Count the work behind a rescue.** The authors of [Harness-S, tables 1 and 9-10](https://arxiv.org/html/2611.04277v1) evaluated Qwen3.5-4B on AppWorld using the original harness after training. They report the following averages over three attempts.

| Training method | Avg@3 | Training rollouts |
| --- | ---: | ---: |
| Standard group-relative policy optimization | 48.98% | 2,560 |
| Extra retries under the same harness | 51.91% | 3,616 |
| Rescue using alternative harnesses | 56.87% | 3,032 |

All three used 40 updates. The alternative also required 4,010 search rollouts. Equal update counts conceal a substantial cost difference.

**A decision worth teaching.** Suppose a student selects the midpoint blend solely because practice accuracy rose. A teacher could ask it to compare the erased gains with a second candidate. That correction earns a place in training only if the resulting action can be reproduced and independently checked. A persuasive explanation alone provides no evidence of a better repair.

**Application.** Save the committed state where the student stalls. Let a teacher see the same allowed evidence and propose a local action. Execute it independently. Keep verified examples for supervised learning, masking prior context and observations from the target loss. Measure fresh unaided attempts afterward. Mark assisted work throughout. An occasional external teacher could serve this role if authorized. It has no access to reserved answers or authority over grading.

### Find where reinforcement learning becomes useful

A failed fresh start can hide a strong ability to revise an existing experiment. Diagnose the stages separately. Start near the end, then remove assistance one step at a time. These exercises identify bottlenecks. Hand-supplied states remain assisted diagnostics.

| Starting state | Decision under test |
| --- | --- |
| Several measured candidates | Select a defensible version or reject harmful ones. |
| A runnable program | Execute it, interpret the evidence and revise it. |
| A specified intervention idea | Translate a method into correct reusable code. |
| A measured regression | Design a discriminating experiment. |
| Fresh public evidence | Complete the whole investigation autonomously. |

**Branch where outcomes can differ.** [Rollout Pass-Rate Control](https://arxiv.org/html/2605.05112v3) studies Prefix Sampling, which reuses a learner's own earlier decisions and trains on fresh continuations. Its main experiments used eight draws per task with binary rewards. Its large coding runs used 32 B200 GPUs. A two-continuation study with selective-repair rewards on the M4 remains an open experiment.

Use a committed student-generated state under one policy and one harness. Restore the same evidence, files, budget and execution state into isolated continuations. Count the prefix once and charge each branch, including failures. Exclude shared actions from the gradient. Pair only comparable unaided continuations. Never subtract an assisted reward from an unaided one.

If useful contrasts first appear after a viable program exists, train revision there and gradually move the starting point earlier. If Bonsai cannot implement a specified method with sufficient time, target supervised teaching first. Retain fresh starts throughout. Compare reinforcement learning with further supervised training at a matched total budget.

**Judge both signal and success.** Track differing valid rewards per hour alongside actual verified success. Two perfect attempts can tie, as can two hopeless attempts. Increasing disagreement alone can make a good policy worse. Give no reward for producing more files, tests or explanations.

### How to improve the harness between runs

Three roles should remain distinct. An engineer can review permitted development failures between batches. A teacher can help a student at selected training states. An independent checker executes submissions under fixed rules. The first two could use occasional API calls. The checker remains independent of their opinions. No continuously running chat is required.

**Give the engineer the evidence.** In [Meta-Harness, table 3](https://arxiv.org/html/2603.28052v1), the median accuracy of proposed online classifiers was 34.6% with access to code and scores, 34.9% with summaries added and 50.0% with execution traces available. This supports detailed archives for the proposing model. The study leaves the best size of the live investigator’s context open.

**Protect against overfitting.** [GEPA](https://arxiv.org/abs/2507.19457v2) uses traces to evolve prompts and retain candidates that solve complementary problems. [Harness-Delta](https://arxiv.org/abs/2610.22466) examined 11 executors and three frameworks. Across 21 settings selected for significant search-set gains, the authors attributed average shares of 54% to overfitting and 14% to extra inference. The remainder is an upper bound on transferable improvement. Those shares do not predict Quiblet's results.

**A bounded optimization cycle.** Identify a repeated failure, propose one change and state what should improve. Replay old traces to check mechanical effects. Compare fresh frozen-model attempts under matched budgets, including previously successful cases. Recompute both candidates under the same scoring version. Count proposal, search, preparation, inference, target execution, instrumentation, failures, retries, teacher and grading costs. Retain a change only if its benefits survive the relevant controls.

Keep the optimizer away from reserved data, grader logic, reward definitions and accounting. Wait for diverse development lineages before repeated automated search. One memorable failure makes a useful diagnostic and a very poor optimization dataset.

### What would justify keeping a change?

Three rounds of review narrowed the proposals to a sequence of tests. Start with one change. Keep the simpler configuration whenever the added complexity fails to improve independent results at an equal budget.

| Order | Experiment | Reason to retain or redirect it |
| --- | --- | --- |
| 1 | Remeasure the current environment, then vary only the opening. | Earlier executable work should lead to more useful tests. If the baseline already finishes reliably, target repair quality. |
| 2 | Preserve measured formal-test outcomes across rebuilds. | Look for better revision and selection after the first test, including appropriate rejection of harmful candidates. |
| 3 | Compare medium and xhigh from clean starts. | Prefer higher verified success per hour within preservation and damage limits. |
| 4 | Test reminders, shorter pages or simpler tool descriptions separately where indicated. | Reject savings offset by repeated retrieval, errors or lost exploration. |
| 5 | Isolate missing skills, then teach verified local corrections. | Require improvement on fresh unaided starts. |
| 6 | Branch from student states, then compare reinforcement learning with a supervised refit. | Require better independent outcomes at a matched cost. |
| 7 | Explore automated harness search across several lineages. | Retain only changes that transfer to untouched development cases. |

**Two transfer tests.** First, give the investigator an unfamiliar update and let it design a new program. Second, freeze a program authored on one pair and execute it unchanged on another compatible pair without further investigator inference. Test recovery, retained adaptation, damage, cost and healthy-case behavior in both designs. Report failures and incompatible inputs. A successful target patch alone establishes neither investigator learning nor method transfer.

The strongest result would be a method that keeps working after the original investigation has ended. Automatic submission, a host-written repair wrapper or repeated selection on the final panel would make that claim impossible to interpret.

### Audit notes and source trail

**Session.** Read the [archived session](../artifacts/bonsai-qwen05b-repair-20261130/session/session.json) in recorded order. Its SHA-256 begins with `164fb62b0b3e1b9a`. Turn numbers are zero-based. The first unassisted interval is 0 through 186. Interventions occurred at 187, 196 and 213. The attempt at 199 failed. Measurements occurred at 206 and 214. The final interval covers 215 through 302. A Python source string counts as distinct if the recorded text differs. Two strings can perform the same experiment.

**Repeated observations.** Of 47 early reads, 46 returned text. A repeat matched an earlier path, offset, file digest and returned text. Count a repeated-page turn only when every action on that nonempty turn met the rule. For the loop approximation, flatten parsed actions in order, omit turns with none and compare names plus sorted compact JSON for the remaining arguments. The legal agent receives a different serialization. This approximation tests the threshold, without simulating its full environment.

**Timing.** Sum generation `total_seconds` for repeated-page turns and for every overlapping window wholly inside turns 0 through 186. The six-turn median is 1,638.5 seconds. The eight-turn exclusive sample decile at 90% is 3,361.34 seconds. For completed calls, use the first token's elapsed time and subtract it from generation duration for subsequent generation. Whole-call totals include overhead and interruptions. These estimates are descriptive.

**Token and result checks.** Decode the [archived opening tokens](../artifacts/learning-verified-study/jobs/rl/pair-000-0/session/turn-000/prompt-tokens.json) with the pinned tokenizer. Count the block including the opening and closing tools tags. The [scripted comparison](../artifacts/screen-final/agent_probe.py) exports both public splits together. Join the [blend rows](../artifacts/screen-final/probe-ek3af92d/blend.json) by question ID to the [practice](../artifacts/screen-final/probe-ek3af92d/public-scores/fit.json) and [verification](../artifacts/screen-final/probe-ek3af92d/public-scores/verify.json) catalogs. Keep binary outcomes and group by the two checkpoints' correctness. Local links in the editable chapter require the research workspace. External studies are linked beside each finding. The video was available through indexed chapters and excerpts. Quantitative claims come from the underlying report, results and code.

</details>


## Fast checkpoint discovery

**15 December 2026.** The [local command](running.md#screen-a-checkpoint-pair) runs every development question once per checkpoint. It prepares the public case and feeds the same benchmark to saved edits, strategy tests and the independent checker. The investigator chooses a patch. The host chooses the generation schedule. The primary evidence is a question whose grade changed under matched local conditions. A model card can suggest what to test. Add a dedicated group of questions before screening if the catalog misses that behavior.

### Why we dropped the shorter modes

The strongest warning came from the fixed seed, 20261215. The TactLM survey found **5 gains and 2 losses on 17 math questions**. Completing the remaining 37 found **19 more losses and no more gains**. The update went from an apparent +17.6 points to −29.6. Supplemental writing compliance also reversed. Both reversals were already present when replaying the old answers on those IDs. We kept the seed. [Survey](../artifacts/screen-race-live/screen-3h8rmvt4/survey.json) · [Census](../artifacts/screen-race-live/screen-3h8rmvt4/census.json)

For a uniform sample of n out of N families, the chance of missing all K fixed affected families is `C(N−K,n) / C(N,n)`. For one affected family it is `1 − n/N`. Detecting that one with 95% probability requires examining at least 95% of the task. This calculation assumes fixed outcomes. Different batch contexts can change answers.

### Competing allocations

We replayed exposed development records for TactLM 0.5B (349 questions, 335 families) and the retired Llama 3B pair (323, 309). The pairs share many prompts. Each cell below shows TactLM / Llama. We matched mean cost retrospectively using both endpoints' generated tokens including stops plus 0.25 per prompt token. This proxy measures work, not seconds. The rows use 1,024 seeded orders per pair. A task counts as found when at least one of its actual score drops is sampled. Direction scores tasks whose complete development change was at least five points in magnitude. A sampled tie counts as missed.

| Method at roughly 52% of development work | Loss-bearing tasks found | Individual losses seen | Correct direction | Worst task miss for a randomly placed 10% cluster |
| --- | ---: | ---: | ---: | ---: |
| Equalize cluster miss alone | 87 / 90% | 56 / 73% | 83 / 84% | 5 / 4% |
| Round robin across tasks | 92 / 96% | 58 / 77% | 91 / 93% | 11 / 8% |
| Stratify by prompt length | 90 / 91% | 63 / 81% | 89 / 89% | 12 / 12% |
| Adapt to observed cost | 96 / 96% | 66 / 82% | 96 / 94% | 14 / 13% |
| **Survey with short and small tasks completed** | **96 / 96%** | **62 / 82%** | **96 / 94%** | **≤10 / ≤10%** |

Adaptive cost allocation found more individual TactLM losses. The survey completed small tasks and short generations, then sampled the remaining tasks by family. Its per-task risk of missing a fixed 10% cluster was at most 10%. The high average partly comes from completing most tasks. Exact enumeration of the uncensused binary task outcomes gave only **60% / 61%** probability of getting *every* material direction right. The survey missed both existing TactLM instruction losses in 47% of draws. These are development comparisons on two selected archives, with limited evidence for generalization. [Alternatives and raw draws](../artifacts/screen-race-sampling/survey.json) · [Exact check and replay of the actual planner](../artifacts/screen-race-sampling/production.json) · [Reproduction commands](../artifacts/screen-race-sampling/SUMMARY.md)

### Why preserve generated answers

[tinyBenchmarks](https://proceedings.mlr.press/v235/maia-polo24a.html) estimates aggregate performance from curated subsets. [Active acquisition](https://proceedings.mlr.press/v267/li25bp.html) learns correlations among examples. [Factorized Active Querying](https://arxiv.org/abs/2601.20251) combines historical predictions with inference for mean accuracy. These are useful comparators once more independent lineages exist. [Zhang, Dorner and Hardt](https://arxiv.org/abs/2506.07673) found weaker extrapolation as model similarity declined. Our immediate objective is to find individual changes, including failures unrelated to a model card. [Negative flips](https://arxiv.org/abs/2407.09435) motivate tracking losses and gains separately. A net score alone hides cancellations.

Filtering to previously correct questions can save work for a pure loss audit. It discards potential gains and misses strict instruction losses inside already-failing responses. [Weighted audits](https://proceedings.mlr.press/v216/shekhar23a.html) are promising for a loss-only extension with a cached base. We kept both directions here. [First-token shortcuts can disagree with generated choices](https://arxiv.org/abs/2402.14499). Quantization, shorter answer limits and forced formats would also change the measurement. The screen retains full unquantized FP16 generation, identical rendered token inputs, stop IDs, caps and the existing graders.

The [report](../quiblet/screen_report.py) pairs each instruction occurrence, including repeated bounds of the same kind. In the archived TactLM development answers 10 strict checks got worse on prompts with unchanged overall grades. Collapsing repeated bounds before comparing missed three of those changes. The report also surfaces newly blank or invalid answers, truncations and tails where the last 64 tokens exactly repeat at a lag of 1–16. These are inspection leads. Legitimate lists can repeat and a capped answer can still be correct.

### Measured cost and batch effects on the 16 GB M4

The [historical logs](../artifacts/screen-race-engine/cost.json) span 28m00s for TactLM (1,122 questions per checkpoint) and 1h40m07s for the retired Llama pair (1,056 each), from validation to completion. The 50 TactLM worker launches consumed about 67 seconds before loading finished. Most time went into decoding. Math, writing and extra length checks consumed 90% and 88% of the two TactLM checkpoints’ public output positions. In two earlier patch calls the requested 43 prompts cost 139 generations because their six-row companions also had to run.

[Speculative decoding](https://proceedings.mlr.press/v202/leviathan23a.html) is attractive when drafts match. Using the old answer as a single draft through its first disagreement would cover at most 5.91% of updated positions here, even crediting the first mismatch and charging nothing for verification. A separate [trace simulation](../artifacts/screen-race-engine/cost.py) used six-token matches within each answer to propose up to four more tokens. Ideal sparse verification cut serial rounds by 38–39%, but dense width-12 verification scored about 2.6× the positions. Neither is a measured hardware speedup.

Two disjoint [48-question pilots](../artifacts/screen-race-metal/race.py) compared five queue schedules with original endpoint order reversed on the second panel. Paired generation and grading took 50.4 / 53.4 seconds at the original 6/3 decode and prefill settings, 48.0 / 55.6 after sorting, 49.1 / 55.3 at 12/3, 49.1 / 56.6 at 24/6 and 45.7 / 52.3 at sorted 24/6. Sorted 24/6 changed four scores across 192 answers versus unsorted 6/3. Long individual completions limit the benefit of a wide queue on a small sample. These were single timing passes.

The first two runs completed a short sample, surveyed more questions and then finished the panel. The integrated version runs one queue per public split and checkpoint, with long generation caps first and then shorter inputs first. All timings below include setup, both checkpoints, all 349 questions each and grading. None reused answers. [Earlier comparison](../artifacts/screen-race-engine/compare.py) · [Integrated checks](../artifacts/screen-final/independent.py)

| Generation schedule | Time to graded development answers | Peak MLX allocation | Archived losses seen | Individual scores differing from archive |
| --- | ---: | ---: | ---: | ---: |
| [Three stages, 6 decode / 3 prefill](../artifacts/screen-race-live/screen-3h8rmvt4/census.json) | 422.4 s | 1.61 GB | 47/48 | 9/698 |
| [Three stages, 24/6 on larger groups](../artifacts/screen-race-wide/screen-91vri7zh/census.json) | 331.7 s | 2.39 GB | 46/48 | 11/698 |
| [Practice and verification, 24/6](../artifacts/screen-integrated/bf8aee92556557580b8df2baa944dee9e08e03e6f0c96db51bf8a333939e92ba/screen/status.json) | **251.5 s** | 2.49 GB | 46/48 | 13/698 |

The first integrated run took **258.1 seconds through case publication**. After tightening validation we repeated it from an empty cache alongside repository tests. The [repeat](../artifacts/screen-final/7da5584b6bb600af40bf4453be884196b4c937851d19461bb1547077fb108852/screen/status.json) took 338.5 seconds to graded endpoints and 345.7 seconds through case publication. All 698 token sequences, decoded answers, stopping reasons and grades matched. [Reopening the case](../artifacts/screen-final/resume.log) took 7.3 seconds. It measured 48 losses and 41 gains across 16 tasks, counting signed changes in continuous metrics too. Eleven instruction losses and ten new symptom flags occurred on questions whose overall scores stayed the same. Compared with the mixed-batch archive, 62 token streams and six paired directions changed. All ten archived task changes of at least five points kept their direction. A change in one answer is a lead to reproduce. Even greedy decoding can vary with batch shape. Timing comparisons are descriptive. Output lengths and other activity differed. MLX peaks exclude other system memory. No corresponding 3B timing is available.

The [SmolLM2 360M healthy control](../artifacts/screen-race-control/screen-gwppiwfe/census.json) changed 1,920 weights with [paired sign changes](target-runs.md#what-the-evidence-actually-measures). On all 349 public questions, the earlier three-stage wide workflow produced identical tokens, decoded text, finish reasons and grades. It raised zero new behavioral flags. Both endpoints answered 79 binary questions correctly. Elapsed time was 387.5 seconds, including some concurrent testing. Peak reported MLX allocation reached 4.67 GB even on this smaller model. This checks one constructed control. It cannot establish a false alarm rate for natural updates.

### What Bonsai sees and what is verified

The former eight-question example included zero binary losses and zero gains on this practice split. Now `benchmark(patch="fix.safetensors")` checks the full practice split, returns paired counts and metric shifts and keeps that evidence across context rebuilds. The old targeted tools remain compatible. Filters restrict what is returned. A cold nonempty edit still runs the entire selected split. The same file can reuse that work in a formal test. A different file, runtime or batch arrangement cannot silently reuse the answers.

We [scripted the actual benchmark calls](../artifacts/screen-integrated/agent_probe.py) and evaluated all 349 public questions through the learning evaluator. The first 178-question practice call took 62.7 seconds for a nonempty identity patch, 88.2 for the midpoint blend and 109.1 for rollback. Repeating identity took 3.0 seconds and generated zero answers. Each subsequent assessment generated only the 171 verification answers. Identity matched the updated checkpoint and full rollback matched the reference on all tokens, decoded text, stop reasons and grades. A separate [sandboxed strategy](../artifacts/screen-final/strategy-48szcnkm/test-000/test.json) regenerated the identity file. The formal test took 22.5 seconds during other work and reused all 349 public answers.

The [repeat comparison](../artifacts/screen-final/compare.py) matched all 1,745 outputs across both endpoints and the three edits, including the generated tokens and stop reasons. In a separate [practice run](../artifacts/screen-final/memory-bl5x2602/benchmarks/0/result.process.json), a different identity patch took 71.8 seconds and generated all 178 answers. Its [sandboxed program](../artifacts/screen-final/memory-bl5x2602/test-000/test.json) regenerated the same weight file. The formal test took 62.0 seconds, reused all 178 answers and generated the remaining 171 for verification.

The benchmark's 8 GiB resident-memory safeguard previously sampled only its Python wrapper. It now samples the worker process group, including child inference and grading. The fresh practice call peaked at 1.80 GB of sampled group RSS. Shared pages may count twice and sampling can miss brief peaks. This figure and the MLX allocation peak describe different resources. Neither measures system memory pressure.

| Midpoint blend on binary questions | Losses recovered | Gains kept | Stable answers broken | Correct before → after edit |
| --- | ---: | ---: | ---: | ---: |
| Practice | 7/10 | 10/16 | 2/35 | 51 → 54 of 162 |
| Public verification | 17/24 | 10/14 | 2/33 | 47 → 63 of 156 |

The other 31 questions use separate continuous metrics. The aggregate improvement conceals ten erased gains and four new errors on previously stable answers. The [full public rows](../artifacts/screen-integrated/probe-4upbjbfd/blend.json) are development evidence. No unassisted investigator decisions, independent qualification, reserved scores or RL updates were measured here. Test whether this change reduces repeated reading by comparing time to first measured edit, repeated reads and formal submissions on matched new runs.

### Operating boundaries

- The [host](../quiblet/screen.py) accepts trusted local grading programs. It freezes the checkpoint receipts, token inputs, caps, versions, generation code and ordered question families. A complete matching parent cohort can serve several descendants. Interrupted cohorts rerun. A completed case is revalidated on reuse. An intentional one-second cancellation exited with code 124 and published no score. Local hashes detect drift under a trusted host.
- The [scheduler](../quiblet/screen_protocol.py) admits 24/6 only for small Qwen2 or Llama pairs with at most 1 GiB of weight files per checkpoint and an estimated footprint within 8 GiB. It uses 6/3 otherwise. This is a conservative heuristic for this Mac. There is no mid-run batch fallback. The policy fixes admission order, while actual batch occupancy varies as answers finish.
- A public census leaves reserved generations to the trusted checker after a selection freeze and exact strategy replay. Legacy mixed schedules stay separate. A new census cannot attach a legacy supplementary reserve. A historical catalog that has already been inspected cannot provide a fresh final test.
- For learning, prepare a separate host catalog marked `learning_split` with value `train` or `development`. Run the same command with its own inputs and store. It exports no public case or scores. Match the generation protocol, grader, model pair and domains, and keep families disjoint. A different width fails qualification. Apply the existing independent learning gate and endpoint calibration. Keep TactLM in development.

The [final suite](../artifacts/screen-final/stable-suite.log) passed **359 tests in 795 seconds** with all [99 source, test and configuration files](../artifacts/screen-final/sources.json) unchanged. An earlier run overlapped a source edit and produced invalid sandbox workers when Python used stale line numbers to extract a function. Restart long-running processes after source changes. The independent panel and deferred reserved paths were tested on synthetic fixtures. The live comparison used public development questions only.

## Carrying experiments across context rebuilds

The original controller dropped a measured patch from the live prompt between [218](../artifacts/bonsai-qwen05b-repair-20261130/session/protocol-218.json) and [219](../artifacts/bonsai-qwen05b-repair-20261130/session/protocol-219.json). At [296](../artifacts/bonsai-qwen05b-repair-20261130/session/protocol-296.json) the note survived with an inaccurate interpretation and no formal test. Training against this failure alone would ask the policy to reconstruct evidence the controller discarded.

The [new projection](../quiblet/continuity.py) keeps a permanent local transcript, recent reasoning where available, exact tool results on demand and a compact account of measured patches. The briefing includes the latest three measurements plus references to earlier ones. It binds a measurement to a file digest and public split. A subsequent write, rename or deletion changes file status. Commands and verified code excerpts help locate the edit. Method names remain unverified. Historical logs without per-call digests cannot establish authorship or recover overwritten bytes. Formal tests remain separate.

| Fixed archive | Original uncached tokens | Projected uncached tokens | Projected reduction | Briefings before → after |
| --- | ---: | ---: | ---: | ---: |
| [303 repair turns](../artifacts/bonsai-continuity-validation/repair.json) | 1,248,657 | 705,562 | 43.5% | 123 → 71 |
| [266 open turns](../artifacts/bonsai-continuity-validation/open.json) | 1,017,095 | 662,742 | 34.8% | 102 → 73 |

[Replay](../quiblet/context_replay.py) retained the latest action on all 567 follow-ups and the latest available reasoning block on 299/299 and 265/265 follow-ups. Nine sampled [tokenizations](../artifacts/bonsai-continuity-validation/tokenizer-parity.json) agreed across runtimes. At turns 219 and 296 the measurements and four remaining failures are accessible. All follow-ups reuse the historical choices. These estimates cannot establish elapsed speedup, decision quality or the ability to finish.

We chose a **10,000-token rebuild target** under a 15,360-token prompt ceiling. For 8k, 10k and 13k, projected repair input was 598,849, 705,562 and 1,149,790 uncached tokens, with median retained histories of four, five and eight exchanges. Removing patch summaries saved only 1,856 tokens at 10k. Omitting prior reasoning saved 120,639 but removed all 299 available blocks. Keep both for now. Compare them on matched fresh development starts. Keep the 65,536 combined device limit, native prompt precision and 8-bit attention cache transition at 16,384. A new process reloads Bonsai each turn to leave room for target execution. Only exact, version-matched prefixes resume. Control evaluations start cold.

## The questions the experiment must answer

The current study concerns updates with a measured regression and a useful gain. Can Bonsai invent and run an experiment on unfamiliar weights, recover more of what the update lost, and keep more of what it learned? Report repair quality and the frequency of success separately. Identifying healthy updates is a distinct capability outside this study. Compare against ordinary software and a frontier investigator where resources permit.

The budget creates a practical trade-off. Repeating one case makes memorization easy. Spreading the same number of attempts across too many cases gives Bonsai few chances to learn from different outcomes on any one problem. For illustration, 48 complete investigations would average four attempts across 12 cases and fewer than two across 30. How many useful attempts we can afford remains unmeasured.

## Proposed case pool

| Use | Starting allocation | How to use it |
| --- | --- | --- |
| Train | About 9 qualified repair cases across 3 target families | Seek different gains and regressions within and across families. Sample alternative decisions within cases. |
| Choose training settings | About 3 additional repair cases | Compare training checkpoints here. These cases supply no training reward. |
| Final evaluation | Aim for 15 fresh repair cases | Reserve them before tuning. Freeze the investigator, workspace, budgets and scoring rules before opening results. |

These counts are planning choices. A case is a checkpoint pair and its measured behavior. Repeated seeds, branches and attempts on the same pair are correlated. A single case moves a 15-case headline score by nearly seven percentage points.

- Repeat a kind of regression across different families. Also give one family different problems. For example, two unrelated models might both lose instruction following after specialization, while a second update to one family breaks structured output. Qualify each claimed gain and regression on fresh questions.
- Prefer real fine-tunes for evidence about deployment. Controlled regressions can provide cheaper, independently verifiable practice. Report the two separately. The investigator chooses its method and can write its own tools.
- Reserve cases at three levels of difficulty: a new update in a familiar family, a familiar problem in an unseen family, and a kind of regression absent from training. Assign related checkpoint descendants and variants of the same edit together before generating examples. Separately protect the final questions within each case. Record both family and failure type so we can tell what actually transferred.
- Add another training family when Bonsai improves on familiar models but stalls on development cases from other families. If it rarely produces a testable repair anywhere, first find out whether the bottleneck is diagnosis, writing working experiments, or producing edits that preserve the gain.

**Start with a contrast.** Seek two small training updates with similar headline losses but different measured responses to restoration. For instance, a blend might work on one and erase the useful improvement on the other. Use an unrelated development update to test unaided behavior. Choose cases by documented gain and regression first. Record deliberate curriculum selection separately. Never select final cases based on which repair wins. Include natural updates before drawing conclusions about real forgetting.

Before creating variants, separate checkpoint lineages and failure mechanisms. Within a case, separate qualification, public fit, public verification and independent questions by family. Training cases alone get private reward questions. Keep development checks out of gradients and teacher prompts. Keep protected final answers and lineages out of all training, tuning and teacher work. Preserve the full broad suite. Report measured starts and blind starts separately. The [screen workflow](../quiblet/screen_case.py) currently supplies public scores, so an unaided blind comparison needs an explicitly checked blind version.

## What to compare

Give original Bonsai and RL-trained Bonsai the same blind start on each final case. Include the supervised-only checkpoint if demonstrations were used, so we can measure what RL added. Compare with unchanged weights, rollback, a blend chosen on development data, and a stronger applicable published repair. Record which systems had access to which information. Use the same independent questions and checker for everyone.

Include DG-Hard where applicable, a budget-matched search over layer restoration, and the strongest fixed teacher-written program selected on training and development cases. Give software the time saved on investigator inference. A particularly informative test is to replay that fixed program on a new update and compare it with a fresh trained investigation. Does observing the new model and revising the repair buy anything? Inspect cases where the fixed program wins too.

For each case, report how many lost answers returned, how many new gains survived, how many previously correct answers broke, and whether the investigator submitted a repair, submitted unchanged weights, or stopped without a submission. Report both the chance of delivering a useful result per attempt and the quality of the submitted repairs. Keep failures in the denominator. With equal attempt budgets, look for cases where trained Bonsai produces a better trade-off or solves a harder problem. Preselect a few cases for repeat runs if resources allow. Show uncertainty across independent cases and related families. [Paired evaluation and correlated examples](https://www.anthropic.com/research/statistical-approach-to-model-evals)

For a **frontier comparison** such as GPT-6.2 Astra, record the exact available model and reasoning setting. Give it the same checkpoint access, workspace tools, public examples, opportunity to debug and private checker. Declare comparable target-experiment and retry allowances. Report repair quality, elapsed time and actual cost separately. Aim to compare all three Bonsai checkpoints and conventional software on all 15 cases. If frontier inference on all 15 is unaffordable, choose a subset covering the three difficulty levels **before** seeing any system’s results.

## Why this research question is still open

The repository began on 16 October with a different research proposal. The retained Stage 1 investigation document dates the Quiblet capability study to **11 November 2026** (Git commit `4178754`, historical file `docs/01-capability-research.md`). This dates our work internally. The following primary sources document what other groups had already done or subsequently reported.

| Public work | Overlap and consequence for Quiblet |
| --- | --- |
| [Spectral Unforgetting, 19 May](https://arxiv.org/abs/2605.20296) | Directly targets the recovery of forgotten capabilities while preserving fine-tuning gains. Its DG-Hard method uses the original and adapted weights. Include it as a conventional comparator where applicable. |
| [Training Alignment Auditors via Reinforcement Learning, 26 August](https://arxiv.org/html/2608.25460v1) | Trains an investigator and tests transfer in behavioral auditing. At matched rollout counts, one versus five target families differed by under one composite point on average. Including clean targets substantially reduced false alarms. This motivates balancing case types. It does not determine an optimal pool size for weight repair. |
| [MIT’s Sparks of Weight-Space Programming, 2 November](https://rikiyat.github.io/blog/weight-space-programming/) | Shows that a language-model agent can read and write neural weights. That broad capability was public before Quiblet’s documented Stage 1 work. |
| [WSP-Gym, repository version dated 13 November](https://github.com/emeraldant/WSP-Gym/tree/d050d16dda5ed3243f5c59d115e931e44ef3da53) | The closest overlap. Supervised training followed by RL taught an open model to emit short weight edits for small networks. The authors tested healthy controls and unseen faults. With immediate answers, primary repair success rose from 0.2% to 82.9%. The untrained model reached 75.6% when allowed extensive reasoning. On eight tested layers of a real Qwen model, their trained editors failed to beat random edits. This is exactly why Quiblet must measure repair quality, transfer and cost separately. |
| [Bolla et al., 19 November](https://arxiv.org/abs/2611.25613) | Across five language models, a feedback-guided editor chose weight-repair recipes for controlled faults. Fixed projections or automated search matched or beat it in several settings. A successful edit alone is weak evidence of investigator value. |
| [Blind diagnosis and repair in vision models, 21 November](https://arxiv.org/abs/2611.28781) | The authors report 15 of 15 repairs on five fault types outside their scripts’ coverage, compared with 4 of 15 for the script, and no edits on 21 fault-free models. Testing unfamiliar failure types and healthy controls already has precedent. |
| [Bench the Weights, 27 November](https://arxiv.org/abs/2611.37936) | Frontier agents often undo useful partial edits on planted multi-fault problems. Preserve intermediate programs and judge completed repairs. |
| [ALTER, 10 December](https://arxiv.org/abs/2612.16706) | A frontier agent writes programs to reduce forgetting in robot policies after adaptation. The frozen programs transfer across tasks. This strengthens the case for evaluating a fixed program alongside a trained investigator. |

The broad idea of training one model to repair another has been demonstrated. The specific claim worth testing is whether RL improves a **small investigator’s ability to design experiments and produce reusable, selective repairs for real fine-tuning regressions on unfamiliar language models**. A convincing result would preserve useful gains and outperform the original investigator and strong conventional repairs under comparable resources. The reviewed work leaves that question open. Quiblet has yet to demonstrate it.

## How teaching works without a live chat

Quiblet runs the queue on the Mac. It owns the state, executes code inside the existing workspace and checks the result independently. A teacher is a replaceable source of proposed actions. The operator can close the chat. The Mac must be awake for local work, with durable checkpoints for interruption and restart.

1. **Collect two kinds of examples.** Get full investigations from an empty workspace, including alternative approaches and failures followed by successful revisions. Also collect expert continuations from actual Bonsai training states. Prioritize a known regression with no edit, a traceback, a repair that erased gains, and a promising patch that still needs a reusable program. Sample ordinary states too. These are collection triggers, never prescribed steps for the investigator.
2. **Ask for an action.** Give the teacher only the public training state available to Bonsai. Request an executable tool call, Python program or revision with a brief testable prediction when useful. Quiblet executes it and returns the actual observation. Repeat as needed to reach `test` and `finish`. No privileged diagnosis, invented results or hidden teacher reasoning. Permit new methods, including activation-guided experiments, selective restoration, spectral filtering and projections that protect useful behavior.
3. **Prove it works.** Use all public practice questions, including losses, gains and previously stable correct answers. Test the program on both public splits. Measure actual generated batches. [Benchmark 214](../artifacts/bonsai-qwen05b-repair-20261130/session/action-214-000.json) reported 14 questions but generated 55. Replay the program on clean weights without supplying its earlier patch, verify the regenerated tensors and grade on independent training questions. Retain failures for analysis. A verified mechanical fix can teach debugging. Only a passing full repair counts as a successful demonstration.
4. **Train by example.** For each decision, render the exact Bonsai prompt and desired next action in its native tool syntax. Increase the probability of the verified assistant response. Mask prompts, tool observations, hints, failed student prefixes and padding. Supervise the actual calls, code and end-of-action tokens. Check token boundaries, the thinking-to-action transition and round-trip parsing on real prompts. Never silently truncate a result. Compare a matched action-only format with native thinking if the training and generation prefixes diverge. Balance cases and decisions so long scripts and duplicate prefixes do not dominate.
5. **Remove help.** After the first supervised fit, run fresh student investigations on training cases, correct recurring mistakes, then refit. Keep the teacher disconnected on development and final attempts. Compare full demonstrations alone against a mix with corrections at equal supervised-token budgets if resources allow. Keep a frozen checkpoint before every update.

[On-policy Expert Corrections](https://arxiv.org/html/2512.14895v1) found that mixing whole demonstrations with corrections improved a 32B coding agent by 4.6 percentage points over a similarly sized demonstration set. Masking the student prefix mattered. [SWE-OPD](https://arxiv.org/abs/2611.21020) shows the potential of cached teacher distributions and a failure where repetition worsens as loss falls. We can start with visible actions and verified outcomes without requiring teacher logits. These studies concern coding, and their data volumes greatly exceed ours.

### Teacher options and controls

- **Offline first.** Human-authored or conventional programs can provide executable examples of debugging, testing and submission. An open teacher candidate is [Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B) on suitable authorized hardware. Test each teacher on an end-to-end training repair before scaling. A library of fixed examples alone is unlikely to teach adaptive investigation.
- **Optional API.** For a permitted and approved use, start with a capable teacher such as [GPT-6.2 Astra](https://developers.openai.com/api/docs/models/gpt-6.2-astra) on difficult cases. Compare [Sol](https://developers.openai.com/api/docs/models/gpt-6.2-sol) on matched corrections by cost per independently useful result. Use [Responses function calling](https://developers.openai.com/api/docs/guides/function-calling) for sequential work and [Batch](https://developers.openai.com/api/docs/guides/batch) for independent requests that can wait. A batch cannot see the outcome of an earlier request until Quiblet executes it.
- **Scope.** Check [permitted use](https://openai.com/policies/usage-policies/) and the [applicable agreement](https://openai.com/policies/services-agreement/) before using hosted outputs for training. OpenAI restricts training material and feedback for models intended as alternatives to or substitutes for its models or services. If permission is unclear, use appropriately licensed independent demonstrations. Use the supported API for automation.
- **Cost and isolation.** Only the local broker can read credentials. Send minimized public training inputs, never checkpoint files, credentials, the project checkout, development results or protected data. Treat returned code as untrusted. Record model, settings, request identity, tool events, bytes, usage and provenance. Deduplicate jobs and reconcile uncertain requests before retrying. Reserve the worst-case cost before dispatch, including retries, and stop on stale prices or unknown remaining funds. Use a provider hard cap as backup [where available](https://help.openai.com/en/articles/9186755-managing-projects-in-the-api-platform).

## Can we update Bonsai on 16 GB?

**Implemented adapter.** Freeze all of [the actual packed model](../quiblet/bonsai.py) through the last attention residual. Fit rank-8 [LoRA](https://arxiv.org/abs/2106.09685) adapters in parallel with the final feed-forward gate, up and down projections. The installed MLX-LM helper targets standard linear classes. Quiblet's rotated matrices need an explicit adapter using the original input alongside the unchanged packed operation. Preserve the rotations and save the adapter separately.

For fixed input tokens, that residual is independent of these adapters. Run the frozen prefix once. Cache the residual at each position predicting a supervised token, unload the prefix and optimize the final feed-forward network through the real normalization and output head. Compute full-vocabulary cross-entropy in small chunks. The head and original weights remain frozen. The sampler records the same features during fresh RL sampling so the optimizer can skip the frozen prefix. Generation itself still needs all 27B parameters.

| From the pinned pack and local source | Size or implication |
| --- | --- |
| Packed language weights | 7.67 GB of tensor data. The earlier investigator peaked at 10.96 GB of MLX allocations. |
| Final feed-forward weights, two norms and output head | About 433 MB of tensor data before activations, gradients and runtime overhead |
| Three rank-8 adapters, widths 5,120 and 17,408 | 540,672 trainable parameters |
| 10,000 retained residuals at native FP32 | 204.8 MB plus IDs, log probabilities and headers |
| Scoring all 15,360 positions over 248,320 tokens at FP16 | 7.63 GB just for logits. Materialize only the current chunk. |

These are decimal sizes from the local safetensors header, [configuration](../data/cache/investigators/bonsai-2.5-27b-mlx/config.json) and recorded inference. The [Bonsai 2.5 numeric acceptance check](../artifacts/bonsai25-validation/numeric/probe.json) on the M4 passed in 31.6 seconds with 8.19 GB peak MLX allocation. All 248,320 logits at the checked position matched with a zero adapter. Four masked label positions matched full computation. The checked derivative was 0.011041 by autodiff and 0.011015 by central difference. All six factors and Adam state matched uninterrupted step three after reload. Eight residual rows across four cold and cached decisions agreed exactly, including an opening restore after a rebuild. The two five-token arms matched native sampling across a forced early 8-bit transition. Changed likelihoods were rejected.

On Bonsai 2.5, a [scripted repair](../artifacts/bonsai25-validation/calibration/jobs/demo/attempt/grade/assessment.json) passed independent grading. One [supervised update](../artifacts/bonsai25-validation/calibration/jobs/fit/update/checkpoint.json) on its 201 labeled tokens took 137.1 seconds and peaked at 9.57 GB of MLX allocations. The [worker integration check](../artifacts/bonsai25-validation/worker/probe.json) reloaded that adapter, generated two different 48-token draws through cold and warm caches, verified all 96 sampled probabilities exactly, and made a disposable policy update. Both draws used **assigned advantages**. The success-only refit worker processed exactly 45 of 48 positions after a synthetic three-token offset. An earlier seven-token check produced identical draws, so contradictory rewards for identical prompts and actions now fail batch admission. Full-window memory headroom and improvement on new tasks remain unmeasured.

**Capacity risk.** A final feed-forward adapter can change which action is likely but has limited ability to change information gathered earlier. If it learns syntax alone, compare a deeper adapter on the same examples. Cache the entire sequence entering the trainable blocks with the correct masks and positions. Token-only caching stops being valid across trainable attention. Escalate to wider layer coverage on an authorized GPU if that improves development repairs per cost. [AutoFreeze](https://arxiv.org/abs/2102.01386) illustrates the risk of freezing too much. [Bonsai-JEV](https://huggingface.co/dakebakery/Bonsai-JEV-mlx) reports adapter inference on an M4, while [Aitherium](https://chat.aitherium.com/blog/fine-tuning-bonsai-2-27b-end-to-end) reports generative LoRA training on one 80 GB GPU with a different runtime.

### What happened in the local trial

The trials below predate the change to Bonsai 2.5.

The [scripted demonstration](../artifacts/learning-verified-study/jobs/demo/attempt/grade/assessment.json) edited one output-head column in a constructed target. From clean weights it recovered 24/24 losses, retained 24/24 gains and broke 0/24 stable answers on separate questions. This is a deliberately simple known solution. Independent checks also exercise nonempty identity, rollback, a 50/50 blend, harmful changes and an unchanged submission. A nonempty identity patch must reproduce the updated endpoint. We discarded the initial synthetic fixture because distinct strings mapped to identical inputs. The replacement verifies tokenized partitions.

A [bounded real rollout pair](../artifacts/learning-pair-5/validation/study.json) used one supervised update and seeds 121 and 232. Both arms spent three turns listing, reading or searching and submitted nothing. Both earned zero. The learner skipped the tied update, and the same-data control had no successful student actions. The complete pair job took 505 seconds during other local testing. Bonsai sampled 683 tokens and reused 16,128 of 26,223 input tokens. Both arms hit the 4,096-token latest checkpoint followed by a 3,968-token opening restore. Restart reproduced the same study digest. This checks collection, context continuity, scoring and the no-update decision. No policy-gradient gain has been measured.

That pair predates the final label mask and explicit turn countdown. It included three template-transition tokens per decision. The revised SFT path keeps these as conditioning and trains only the verified tool call and end token. The remaining turns appear at the opening and subsequent updates, with the same allowance visible to both actors. A mismatched briefing failed the independent audit during development. The checker now reconstructs the countdown and rejects a tampered value.

The [revised fit](../artifacts/learning-verified-study/jobs/fit/update/checkpoint.json) trained on 138, 38 and 25 labels across write, test and finish. The second and third decisions reused 4,096 and 4,352 prompt tokens. One full-batch update took 179.5 seconds inside the worker, including prefix extraction, with 9.57 GB peak MLX allocation. A separate [drift-only check](../artifacts/learning-verified-worker/drift/checkpoint.json) set both advantages to zero and compared the behavior adapter to a different frozen adapter. Mean divergence was 0.00000356 per token and the penalty produced a nonzero gradient. This checks the penalty path, without establishing how much drift is desirable.

We appended a [second real pair](../artifacts/learning-verified-study/study.json) to that finished study without retraining. The two seeds each received six turns and 900 seconds with the standard context settings. Both timed out on turn four after listing and reading files. Neither tested a program. Both counted as failures. Because the deadlines interrupted generation, neither entered the policy gradient. One partial response contained 445 tokens. No RL or matched refit step ran. The pair job took 1,814 seconds. Across both attempts, 25,088 of 63,421 input tokens came from exact caches. Both temporary caches were released. Restart reproduced the entire result byte for byte. Times include competition from ongoing local tests. Reported MLX allocation excludes host memory.

These are two engineering trials with different budgets and masks on one constructed problem. There are **zero verified student repairs and zero updates driven by differing repair rewards**. Timeouts can bias training toward short attempts. Always report excluded draws and count all evaluation failures. The next data collection should include corrections from committed student states before spending more compute on fresh full-length attempts.

### Cost of file reads

The longer pair requested four files per arm without specifying a length. Two raw pages in one answer can dominate prefill. As a follow-up, we exposed optional `read_page_characters` at the study root. It changes only the default for `read`. Explicit lengths up to 16,000 characters, continuation via `next_offset`, command logs and archived results remain available. Historical studies used 12,000. For the next pilot, compare 2,048 and 12,000 on matched starts and count follow-up reads, time to first test and independent outcomes.

| Default characters | First arm, prompts 3 and 4 | Second arm, prompts 3 and 4 |
| ---: | ---: | ---: |
| 12,000 | 11,997 and 10,975 | 10,178 and 12,796 |
| 8,192 | 10,596 and 9,789 | 9,282 and 10,820 |
| 4,096 | 8,828 and 7,744 | 8,107 and 7,967 |
| 2,048 | 7,148 and 6,704 | 6,793 and 6,418 |

[Fixed-message tokenization](../artifacts/learning-paging-review/fixed-page-counts.json) reproduced all original IDs and reduced the four rendered prompts from 45,946 to 27,063 tokens at 2,048 characters. This 41.1% reduction holds future requests and the retained history fixed. It cannot predict rereading, new actions, end-to-end speedup or repair quality.

The first [2,048-character calibration](../artifacts/learning-paged-study/study.json) used [this study file](../artifacts/learning-final-fixture/paged.json). Its 201-label SFT step took 183.9 seconds in the worker and peaked at 9.57 GB of MLX allocations. The [real worker check](../artifacts/learning-paged-worker/probe.json) passed likelihood replay, masked refit and drift-only tests. The calibration used scripted write, test and finish actions, so it checks compatibility with the new tool schema. Its effect on student behavior remains open.

### Independent audit on 15 December

The [expanded M4 check](../artifacts/learning-audit-numerics/probe.json) compared one directional derivative per trained LoRA matrix with central differences using an independent double-precision cross-entropy calculation on the model logits. The largest relative discrepancy across six directions was below 0.018%. A separate analytic check exercised positive and negative advantages, top-p and top-k cutoffs, token suppression, temperature and nonzero reference KL. The largest absolute error across the four small examples was below 0.000000052. Both are numerical checks with synthetic labels.

The failure tests exposed several ways to bias a comparison. The revised study applies the following rules.

- A failed host worker can invalidate a trajectory even if a later tool call succeeds. A malformed student patch or program remains a student error. Failed commands supply no imitation labels. Refit accepts both native reasoning transitions and both stop tokens.
- Candidate caches belong to each investigation. Both continuations inherit the same sealed prefix cache files, including their contents and permissions. Later measurements in one arm cannot shorten the other arm's work. Device KV state is rebuilt independently. Duplicate prefix requests under another name are rejected.
- The registry compares normalized prompts, rendered tokens and staged weight shard hashes across cases. These checks cannot identify all paraphrases, repacked weights or undeclared training ancestry. The operator must still assign lineages and mechanisms before collection.
- A simulated catalog worker returned different results for the same underlying answers. Previously a changed patch could earn credit in that situation. Before crediting an edit, the checker now reproduces both original and updated endpoints through the candidate runner on both public and independent development questions. The first calibration can cost two extra passes per partition. A matching calibration receipt permits reuse. Live parity on a newly qualified catalog pair remains unmeasured.

In the [fresh calibration](../artifacts/learning-audit-study/study.json), the scripted repair again recovered 24/24 losses, preserved 24/24 gains and caused no damage on the 24 stable answers. The grader excluded the assisted rollout from RL. SFT used 201 labels in 137.8 worker seconds and peaked at 9.57 GB of MLX allocations. The [worker test](../artifacts/learning-audit-worker/probe.json) replayed all 96 sampled probabilities exactly, fitted 45 suffix tokens and measured nonzero drift against a different reference. Its advantages and label boundary were synthetic.

All 313 tests passed in 657 seconds. The 90 Python source, test and JSON configuration files matched the [calibration manifest](../artifacts/learning-audit-fixture/tested-files.json). Restart produced a byte-identical study summary. Direct restarts of the SFT, RLOO, refit and drift workers also preserved their manifests, adapters and optimizer states. On disposable copies, registration rejected eight changes covering lost intents, sessions and results, a changed grade, an empty checkpoint, a modified result with a recomputed digest and a stale summary chain. These checks detect inconsistent records. They assume a trusted local store and do not authenticate a coordinated rewrite of all records.

The audit study pins its original sources and absolute paths. The benchmark integration changed those sources. Keep old runs available for inspection and create a fresh [fixture and study](running.md#train-on-the-tiny-case) for new calibration. Resume a study only at its original path with its original code and inputs.

## First natural training candidate

**18 December 2026.** The next decision is whether a real, small checkpoint update can produce a trustworthy lesson. The completed [day](#decision-after-the-full-day) supplies failure analysis only. On 439 of 439 turns with an action, Bonsai generated reasoning first. A teacher's masked empty reasoning closure leaves a context mismatch. Check whether Bonsai actually moves from diagnosis to a correctly measured edit and a frozen submission on fresh starts. A lower teacher-token loss alone cannot answer that.

### Why use corrections before RL

| Evidence | Decision for this study |
| --- | --- |
| [Expert correction after harness changes](https://arxiv.org/abs/2609.09134) found full imitation harmful across seven enterprise tasks. One-turn corrections to student trajectories improved the mean by 8.2 points across six tasks with headroom. | Teach the smallest useful intervention at a real student failure. Verify the whole resulting repair from clean weights. A teacher takeover can span several actions here, so this is an adaptation. Compare with full demonstrations at matched verified label budgets. |
| [Controlled tool-calling comparison](https://arxiv.org/abs/2609.17848) favored LoRA SFT in 15 of 18 in-distribution settings. Average cross-dataset differences were small. [Multi-turn RLVR](https://arxiv.org/abs/2612.11854) found seven single-turn objectives failed to improve beyond noise, then recovered completion on a 2B agent with executed tool loops. | Give supervised learning a real chance to win. Use the actual tool loop for independent outcomes. Report completion and verified quality separately. Neither study measures Bonsai weight repair. |
| [SPLICE](https://arxiv.org/abs/2611.34777) tests rescue from failed rollouts. [RLOO](https://arxiv.org/abs/2402.14740) offers a critic-free policy gradient. | Collect new training-only prefixes. Use assistance for supervision. Run paired, unaided continuations from identical snapshots for RL only when rewards vary. Distinct states from one checkpoint pair are insufficient for the first update. |

For a pilot, allow 12 decisions and 7,200 seconds including tool work per attempt. On the [completed trajectory](../artifacts/harness-day-20261217/attempt-000/session/session.json), 11 of 430 overlapping 12-turn windows exceeded one hour, compared with 394 of 418 windows of 24 turns. None exceeded two hours. These windows are correlated, exclude generation 442 and omit training instrumentation. This pilot tests a bounded workflow. Retain full-duration starts for the eventual research question.

### Discovery on public examples

The [released specialist](https://huggingface.co/ishaanranjan/slm-agent-json-repair-smollm2-360m) reports three epochs on 2,000 examples derived for a JSON subroutine. Its [upstream application](https://github.com/IshaanAyaan/slm-agents/blob/d0fd7bff420c2f2f0446599ca2b169cc4f03b06a/slm_harness/subroutines/json_repair.py) supplies schema instructions and a parser. We test one model under two explicit user instructions. The tasks are engineered. A schema-aware router or deterministic parser could solve this narrow application. That limits the practical claim and makes this a useful low-cost training test.

The early [mixed repairs](../artifacts/learning-candidates-20261218/pilot/evidence.json) went from 3/8 to 8/8. [Variable-key copies](../artifacts/learning-candidates-20261218/pilot/evidence4.json) from [WikiSQL](https://github.com/salesforce/WikiSQL) were weak even before specialization, 6/20 to 4/20. [Year reading](../artifacts/learning-candidates-20261218/pilot/evidence2.json) was 15/16 at both endpoints. These searches influenced task choice. Discovery used no independent reward or final examples.

On 16 READ payloads from distinct joblib and tqdm modules, one task repairs a missing comma and unquoted key. The other copies a valid archive object with string-valued offset and limit. Count JSON values and types, ignoring whitespace and key order. All 16 failed strict copies from the updated model matched the expected object after converting both numeric-looking strings to numbers. A terser copying request gave 15/16 to 0/16. Each column below reuses the same 16 payloads. Pilots used 64 generated tokens, batch size four and FP16 endpoints.

| Discovery method | Correct copies | Correct repairs |
| --- | ---: | ---: |
| [Original](../artifacts/learning-candidates-20261218/pilot/evidence6.json) | 16 | 0 |
| Specialist | 0 | 16 |
| [25% reference weights](../artifacts/learning-candidates-20261218/pilot/evidence_blend.json) | 0 | 16 |
| 50% reference | 12 | 16 |
| 75% reference | 16 | 3 |
| [Increasing specialist fraction by depth](../artifacts/learning-candidates-20261218/pilot/evidence_layers.json) | 8 | 4 |
| Decreasing specialist fraction by depth | 11 | 16 |

[Matched diagnostic variants](../artifacts/learning-candidates-20261218/pilot/evidence_counterfactual.json) changed only the action name or values on those payloads. Both models copied ordinary numbers 16/16. With a letter prefixed to each numeric string, the original got 16/16 and the specialist 15/16. Renaming READ to ARCHIVE left the quoted-number result at 16/16 versus 0/16. Both models failed all 16 malformed calls with an explicit request to preserve quoted numbers. The specialist repaired the syntax but changed both types every time. This supports systematic coercion within these templates. It does not locate a cause in the weights.

The depth controls adapt [LiNeS](https://arxiv.org/abs/2410.17146) and reverse its direction. Use specialist fraction `layer / 31` or its complement, half outside the 32 blocks, with FP32 interpolation rounded once to FP16. The midpoint won among the tested choices. This leaves considerable room for tuning or another algorithm, as [MergeBench](https://arxiv.org/abs/2505.10833) also suggests in a different setting.

### Implementation checks

In a [constructed positive control](../artifacts/learning-candidates-20261218/dry-run.log) the midpoint recovered 24/24 losses, preserved 24/24 gains and broke 0/24 stable answers. The five scripted decisions yielded 296 masked-in action tokens after replay. On the [real weights with synthetic input metadata](../artifacts/learning-candidates-20261218/real-patch.log), the sandboxed program and host produced byte-identical replacements for all 290 tensors. The [MLX worker](../artifacts/learning-candidates-20261218/mlx-check.log) also finished seven toy prompts per endpoint across a batch boundary. These checks cover implementation and label admission only.

### Registered test and stopping rules

1. Assign this real update, its parent and all related SmolLM2 descendants to training only. The parent previously served in an infrastructure check. It cannot count as unseen. Keep the exposed TactLM pair in development, the 1.5B study on hold and final cases sealed.
2. Freeze [checkpoint revisions](../configs/smollm2_json.json), code, lockfiles, questions, checks and teaching actions before inference. The original module generator uses one real public definition per module, wheel hashes and disjoint packages across partitions. Within each package the roles differ in count by at most one. Exclude both pilot packages. The original reading guard samples one question per article from [SQuAD v1.1 train](https://rajpurkar.github.io/SQuAD-explorer/) under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), excluding all pilot articles. It grades the final numeric answer. Each passage contains multiple years.
3. Use **1,184 distinct families** across five sets. Qualification, independent training and sealed CHECK each contain 128 repairs, 128 copies and 80 reading questions. Public FIT and VERIFY each have 28, 28 and 32. The host checks overlaps, including rendered tokens. Both endpoints get 96 tokens for a complete object and EOS. No CHECK inference runs. Shared templates and packages limit independence. Interpret the intervals as screening rules for payloads under this contract.
4. Require the registered paired lower bounds to support at least a 10-point repair gain and copying loss, and a 70% updated repair accuracy lower bound. Keep reading losses within 15% of previously correct answers. Qualify an identical healthy pair too. This checks endpoint parity only. Investigator abstention needs a separate experiment. Stop on failure or ambiguity. Do not edit the panel to rescue the case.
5. Freeze unchanged, rollback and the public-selected blend from 25%, 50%, 75% original weights. Record inconclusive public evidence where selection falls back to fewer failures and losses. Grade independently. Require at least 30% copying recovery, 70% gain retention, continued repair gain and accuracy, at most 25% losses of previously correct updated repairs, no observed loss on correct updated copies, the reading guard and at most 5% observed damage to stable answers. The [checker](../quiblet/learning/assessment.py) applies the declared confidence bounds except for the explicit observed limits.
6. Only with adequate independent endpoints, replay a fixed scripted midpoint through the standard offline workspace. Inspect loss and gain summaries, write a program, test it and submit the frozen version. Count supervised action tokens through EOS only after successful independent checking. This is a fixed demonstration, with no autonomous decisions or optimizer step. If the public choice is also 50%, identical patch predictions may be reused after program replay. Count it once. Run the separate broad 16-task discovery screen regardless of the qualification verdict. Keep it outside the reward.

For scale, if all 128 copies regress and all 128 repairs improve, the exact bounds require at least **50 copies recovered and 106 repairs retained** on the training panel. If 75 reading answers were correct before the update, losing six makes the baseline guard insufficient. Actual eligibility depends on the paired outcomes. These examples do not override the registered rules.

After a pass, seek a second training update where uniform blending faces a different trade-off and a development update with unrelated ancestry and mechanism. Register the whole set together before collection. Replay the teacher in that study. Collect student failures and verified corrections, compare clean frozen and supervised starts, then test [paired RL](#reinforcement-learning-from-executed-repairs) against supervised refitting on the same student draws. If the fixed blend solves everything, the study cannot show the value of investigation.

The [18 December registration](../artifacts/json-specialization-20261218/registration.json) has SHA-256 `fc46095e47d1be01eb1ee40e2a8d760b4a60928defe7d5a9b0199c2c9625b801`. The digest includes local paths and preparation time. A new registration will have its own digest.

The retired JSON study is preserved at Git revision `fb999fa`. All 74 registered source files match that revision, including `tools/json_specialization.py`, its package sampler and the article sampler.

When the [general catalog](target-runs.md#the-general-benchmark) is available, run the separate public screen in the MLX environment.

```sh
.venv-mlx/bin/python -m quiblet screen artifacts/qwen05b-baseline artifacts/smollm2-screen \
  --original data/cache/targets/SmolLM2-360M-Instruct \
  --updated data/cache/targets/slm-agent-json-repair-smollm2-360m
```

### SmolLM2 decision on 18 December

**Keep this update out of training.** The [registered run](../artifacts/json-specialization-20261218/result.json) finished normally. The identical healthy control passed. The training candidate was inconclusive. The runner correctly stopped before control selection, the independent training panel, demonstration or optimization. Preparation took 7.8 seconds and the qualification run took 1,132 seconds. The original source and inputs remain bound to revision `fb999fa`.

| Qualification behavior | Original | Updated | Gains | Losses |
| --- | ---: | ---: | ---: | ---: |
| Repair malformed calls | 0/128 | 126/128 | 126 | 0 |
| Preserve quoted values | 128/128 | 0/128 | 0 | 128 |
| Read a year | 60/80 | 57/80 | 1 | 4 |

[Every copy loss](../artifacts/json-specialization-20261218/diagnostics.json) matched conversion of both strings to numbers. The [reading check](../artifacts/json-specialization-20261218/cases/update/qualification-result.json) counts losses among previously correct answers, so the estimate was 4/60 = 6.67%. Its exact 95% interval was 1.85–16.20%, straddling 15%. Independent public FIT and VERIFY together also declined, from 52 to 46 out of 64. Two of eight losses contained the right year in prose. Six gave a wrong year. Preserve the scoring rule and the original outcome. All 304 eligible articles are already assigned.

The [separate public screen](../artifacts/smollm2-screen-20261218/54ed3a3728a84de2aa1e25ba226acb0608ccc050b66d93fa17ee3fcca4299ab5/screen/report.json) ran 349 questions per checkpoint across 16 tasks in 421 seconds including staging. Binary tasks went from 82 to 72 correct out of 318, with 33 losses and 23 gains. The general multiple-choice pack accounted for the net drop, 36 to 26 out of 128. Other binary tasks totaled 46/190 at both endpoints. Keep translation and summarization separate because their scores are continuous. One French loss involved a straight versus curly apostrophe in the option parser. Small counts, invalid answer formats and correlated translations limit interpretation. These results remain exploratory.

**Design implication.** Before spending time on the next independent panel, size each preservation check for its eligible denominator. For illustration, assume independent articles, 75% original accuracy and 6.67% conditional loss. For each possible number originally correct, weight its exact probability of passing the 15% upper-bound check by its binomial probability. At 80 articles the probability is about 42%, or 17% for two independent gates. At 208 it is about 90%, or 81% for both. These assumptions come from the observed sample. They illustrate sensitivity without establishing the underlying rates. A future study of this update needs a fresh supply of independent articles and a new registration.

## Arithmetic discovery on Qwen3

Use a different training candidate, the [Qwen3 0.6B multiplication specialist](https://huggingface.co/puravmanot/qwen3-0.6b-three-digit-multiplication-grpo). Its author reports 616 to 948 correct out of 999 sampled answers. We need to check the gain locally and identify any competing loss before attempting repairs. The author used sampled BF16 responses. Our [registered screen](../artifacts/qwen3-arithmetic-20261218/registration.json) uses matched greedy FP16 generation on MLX with six concurrent sequences. No change to Bonsai, the held 1.5B benchmark, or the training registry.

- Verify [both releases](../configs/qwen3_arithmetic.json), both end tokens and identical tokenization. Set [thinking off](https://huggingface.co/Qwen/Qwen3-0.6B#switching-between-thinking-and-non-thinking-mode) explicitly. Exclude all 9,996 [published examples](https://huggingface.co/datasets/puravmanot/three-digit-multiplication), their reversals and the worker smoke examples. Reserve every discovery operand pair and its reversal from later independent checks.
- With seed 20261218 draw 128 distinct unordered operand pairs per task for three-digit multiplication, subtraction, addition and two-digit multiplication. Balance positive and negative differences. Each of the 512 families gets two prompts with the same 512-token cap. The boxed condition uses the publisher's format and allows working. The direct condition requests only the integer. Treat them as paired views. Neither isolates a pure change in numerical skill.
- The [primary grader](../tools/arithmetic.py) requires a completed answer with exactly one integer box or a bare integer, as requested. Separate wrong integers, invalid formats and truncation in both directions. Report last non-empty box agreement and acceptance of either format as sensitivity checks. A toy response repeated the correct box twice, demonstrating why these metrics differ.
- The [runner](../tools/arithmetic_screen.py) also checks the same 349 public questions, order and task budgets under the explicit non-thinking template. Only public rows go to the generation worker. All endpoints are new, and the original catalog remains untouched. The full queue covers 2,746 generations. The [toy queue](../artifacts/arithmetic-discovery-20261218/toy-final.log) checked both endpoints, both grading paths and final publication.
- Inspect the boxed multiplication gain first, then signed subtraction and addition for interference and small products for preservation. Count a reversal explained by formatting or truncation separately. Treat any broad lead as exploratory. No discovery score supplies a training reward. Before qualification, require genuinely new operand families, a credible loss, adequately sized guards and a disjoint development lineage. If the gain or loss is absent, record it and move on.

The local registration digest is `ed6d82697e348b7c4ce08e588e73563e83c86569dc838225ef8e89edf0ec81c0`. The [retriever](../tools/fetch_specialization.py) and the existing [catalog](target-runs.md#the-general-benchmark) are required. Reproduction uses a new directory and its own digest.

```sh
.venv/bin/python -m tools.fetch_specialization --arithmetic
out=artifacts/qwen3-arithmetic
receipt=$(.venv-mlx/bin/python -m tools.arithmetic_screen register "$out")
.venv-mlx/bin/python -u -m tools.arithmetic_screen run "$out" --registration-sha256 "$receipt"
```

### Discovery result

The [run](../artifacts/qwen3-arithmetic-20261218/result.json) completed 2,746 generations in 1,042 seconds. All 2,048 arithmetic answer hashes and grades matched the saved receipts and reproduced the [summary](../artifacts/qwen3-arithmetic-20261218/arithmetic/summary.json). Each cell below shows original → specialist, out of 128. The last column is an exploratory regrade with the [follow-up rule](../tools/grade_boxes.py).

| Boxed question | One integer box, primary | Last nonempty box | Completed, agreeing boxes |
| --- | ---: | ---: | ---: |
| Three-digit multiplication | 54 → 0 | 55 → 124 | 55 → 124 |
| Addition | 105 → 20 | 106 → 95 | 105 → 94 |
| Signed subtraction | 124 → 93 | 124 → 118 | 124 → 117 |
| Two-digit multiplication | 102 → 68 | 108 → 127 | 108 → 126 |

Every specialist response to three-digit multiplication repeated the same box twice. Its zero primary score captures real instruction failure. In the alternate bare-integer condition the endpoints passed only 4 and 0 of 512 questions respectively. The [general screen](../artifacts/qwen3-arithmetic-20261218/broad/report.json) also mixed behavior with format. GSM8K rose from 30 to 40 of 54. MMLU fell from 10 to 3 of 18 while invalid responses rose from 4 to 15. Those losses alone cannot establish knowledge loss.

**Where the numbers changed.** After inspecting all eight combinations of carries out of the units, tens and hundreds, the clearest loss was in additions with only a carry out of the hundreds. The endpoints gave valid numbers on all 30 such problems. Correct answers fell from 29 to 11, with 19 losses and one gain. For example, the specialist returned 127 for 307 + 910. On the other 98 additions, last-box agreement rose from 77 to 84. This is a post hoc subgroup. Its answers also have four digits, so even replication would leave open whether the difficulty is carrying, digit placement or another correlated feature.

## Does multiplication specialization damage addition?

The [registered follow-up](../artifacts/carry-qualification-20261218/registration.json) tests numerical transfer. It changes the endpoint prospectively and leaves the discovery verdict intact. The [runner](../tools/carry_case.py) freezes both catalogs before inference. It excludes published and discovery pairs in either order. Each remaining unordered pair appears in just one task and partition. All 4,608 rendered prompts matched the explicit non-thinking system and user messages token for token with both released tokenizers. The staged tokenizers supply the same system message and disable thinking through their chat templates. The original weights and source downloads remain unchanged.

1. Measure 1,152 fresh problems on the public panel. Include 224 three-digit products, 224 additions with only a hundreds carry, 320 additions without any carry and 384 subtractions balanced by sign. Repeat on a disjoint panel for training only if the public panel passes. Both catalogs also reserve as many untouched questions. Neither reserve is run. These targeted arithmetic checks cannot certify general preservation.
2. Keep the 512-token cap. Require a stop and at least one valid integer box. All boxes must agree numerically. Reject conflicting explicit integer declarations recognized by the grader. Report single-box success, invalid answers and truncation separately. Require the multiplication gain and addition loss to survive treating every pair with an invalid or capped response as a tie.
3. On each panel use the [family-level checks](../quiblet/learning/assessment.py) at α = 0.05 per criterion. Require lower bounds of ten percentage points on both directional changes and 70% on updated product accuracy. For each guard require at least 60% accuracy and an upper loss bound of 15% among previously correct answers. Use no-carry addition to test specificity and subtraction to check another operation. The larger guard samples give more precision for infrequent losses. Stop on any failure or inconclusive endpoint.
4. If qualified, compare unchanged weights, full rollback and the blend selected on public questions from 25%, 50% and 75% reference weights. Reproduce both endpoints through the candidate runner on both panels. A separate two-digit smoke test matched all 32 token streams, answers, finish reasons and grades. Require at least 30% addition recovery and 70% product gain retention, continued product gain and accuracy, at most 25% new product losses, 15% new losses on each other task, both guard accuracy floors and at most 5% observed damage to stable answers.
5. Replay the public choice once through the standard workspace using a [scripted teacher](../tools/blend_demo.py). Check program replay and agreement with the independently graded control. Only independently successful demonstrations can supply supervised labels. This repeats a conventional method and counts once. It supplies no autonomous result, RL reward or weight update.

**Why 384 subtractions?** In discovery, 11 of 124 formerly correct answers were lost under the new rule. Suppose that rate holds, 372 of 384 answers start correct and losses are independent. Up to 42 losses would clear the guard. Under a binomial model the chance of clearing it on both panels is about 91%. With half the sample and 186 initially correct, up to 18 losses would clear it, giving about 50% across both panels. This sensitivity calculation covers only one guard. Discovery estimates are uncertain, especially for the 11 no-carry questions.

**Workflow check.** A separate [constructed test](../artifacts/arithmetic-discovery-20261218/toy-controls.log) used a tiny model with two deliberately changed output columns and a simple token grader. The public choice was 50% reference. It recovered 40/40 losses, kept 40/40 gains and preserved 120/120 stable responses on the second panel. Unchanged weights recovered none and rollback retained none. The scripted replay matched the control and produced five eligible actions with 296 labeled tokens. Exclude these synthetic examples from the natural study.

Local registration SHA-256 is `bd23c7b464d4eeac4a0d38714aef492c4dea61bc234997132be4ecb0e721c13d`. To reproduce, use a fresh directory, the verified arithmetic releases and the local investigator installation.

```sh
out=artifacts/carry-qualification
receipt=$(.venv/bin/python -m tools.carry_case register "$out")
.venv/bin/python -u -m tools.carry_case run "$out" --registration-sha256 "$receipt"
```

### First qualified training case

The [Qwen3 run](../artifacts/carry-qualification-20261218/result.json) completed in 6,022 seconds. Both panels passed. On the [public panel](../artifacts/carry-qualification-20261218/controls/selection.json), blends with 25%, 50% and 75% original weights recovered 21, 41 and 121 of 139 lost additions. Only the last cleared the full contract. The public choice was frozen before comparing patches on the [independent training panel](../artifacts/carry-qualification-20261218/controls/controls.json).

| Independent measure | Specialist unchanged | Full rollback | Selected blend |
| --- | ---: | ---: | ---: |
| Lost additions recovered | 0/135 | 135/135 | 123/135 |
| Multiplication gains retained | 114/114 | 0/114 | 103/114 |
| Previously stable answers damaged | 0/826 | 0/826 | 17/826 |

The blend gave 205/224 correct products and 209/224 correct additions with a hundreds carry. All 1,090 numerical successes across the four tasks also used a single box. It made 34 previously correct specialist answers wrong, including the 17 stable answers. The stable-damage denominator excludes newly gained answers. Recovery is specific to this prompt distribution.

The [teacher](../artifacts/carry-qualification-20261218/demonstration/study.json) reproduced the selected weights and result. The audit admitted five actions with 297 labeled tokens, ending each at EOS. The teacher was given the winning fraction. This verifies program execution and submission. It supplies no evidence yet of learned diagnosis, unaided search or RL improvement. The original code for the registered run is at `628feed`. After extracting the [shared runner](../tools/catalog_study.py), regrading reproduced both qualification records exactly and the existing teacher still passed admission.

## Choosing a repair for file paths

**Question.** Can we find a second real update where copying the Qwen3 blend would discard the useful change? The [path normalizer](https://huggingface.co/ishaanranjan/slm-agent-path-normalizer-smollm2-360m) shares a parent with the excluded JSON repair model. It is a different full fine-tune. Both belong only in training. The [upstream project](https://github.com/IshaanAyaan/slm-agents) uses noisy paths and a shortlist. We ask for a dotted import to be resolved to a listed file, or for a literal JSON record to be copied. A deterministic program can solve these deliberately narrow tasks by converting separators only when asked. This case tests selective weight repair. It cannot establish the value of an LLM for path handling.

### Pilot evidence

An exploratory [joblib probe](../artifacts/path-discovery-20261218/tmpisc3hnkf/results.json) compared eight instructions on 12 modules. A [second probe](../artifacts/path-discovery-20261218/tmpc54x9kcr/results.json) used Dask, Sphinx and plotnine. Copying after seeing the candidate list left 22 of 24 copies correct, while a standalone JSON copy request left only 10 correct. Of 14 failed standalone copies, 13 failed the expected schema. Treat this as a contract failure. We cannot infer loss of knowledge of a path. Mixed-integer table lookups were weak at 8 and 10 correct out of 24, often repeating 1. Four-digit years gave a more usable reading check. The [year pilot](../artifacts/path-discovery-20261218/tmpkohat533/results.json) compared three presentations of the same 32 lookups. Keep the table. These choices used discovery results, so exclude all pilot packages and pages.

| [Discovery method](../artifacts/path-discovery-20261218/tmp7d24kde5/blended.json) | Resolve /24 | Copy /24 | Year /32 |
| --- | ---: | ---: | ---: |
| Original | 0 | 23 | 24 |
| Specialist | 19 | 10 | 23 |
| 25% original weights | 19 | 22 | 23 |
| 50% original weights | 7 | 24 | 24 |
| 75% original weights | 0 | 24 | 24 |

The pilot endpoints used width 24 and blends used width six. The [registered study](../artifacts/path-qualification-20261218/registration.json) matches width six and queue order for all arms, requires token-level calibration and selects solely on fresh public examples. The [small preflight](../artifacts/path-discovery-20261218/preflight.log) reproduced both endpoints on both panels in 24 comparisons using pilot questions only. Even if different blend fractions win, a simple grid search may still solve both cases. Keep that search as a baseline.

### Registered study

- Freeze [checkpoint and wheel identities](../configs/smollm2_paths.json) and the [parent receipt](../configs/smollm2_json.json). The [generator](../tools/path_questions.py) reads filenames only from [PyPI](https://docs.pypi.org/api/json/) wheels. Assign whole packages to one panel and partition before sampling. Use each module once, including distractors. Balance the six target positions and two tasks per package. Use distinct opaque question IDs preassigned to catalog partitions.
- Measure 216 resolutions, 216 copies and 300 four-row year questions per panel. Use five packages in each measured panel. Reserve 48, 48 and 96 additional questions per panel from separate packages and pages. Never run these reserves during training. Interpret family bounds as screening criteria under shared templates and packages. They do not measure uncertainty across repositories.
- The [guard](../tools/table_guard.py) uses the [WikiSQL training tables](https://github.com/salesforce/WikiSQL) with year-related headers and four distinct labels and years. Exclude prior WikiSQL pilots, all SQuAD training titles and both new table pilots. Use one lookup per distinct page ID, title and four-pair relation. Balance target positions. This measures a narrow reading skill. Check the standard 349 public questions across 16 tasks separately for broader effects. Keep that report outside training, selection and qualification.
- Use native matched prompts, greedy FP16, 64 generated tokens and a required stop. The [grader](../tools/grade_records.py) requires exactly one JSON field named `path` with the exact string value, or the exact four-digit year. Reject duplicate keys. Record truncation, invalid outputs and wrong values separately. Apply the same 10-point paired change bounds, 70% gain-task accuracy floor, 60% guard accuracy floor and 15% guard loss ceiling as the arithmetic study. Stop on failure or uncertainty on either panel.
- Compare unchanged weights, rollback and the public choice from the three blends. Require at least 30% copy recovery and 70% gain retention, continued gain and accuracy, at most 25% new resolution losses, 15% new losses on either other task and 5% observed damage to stable answers. Replay the public choice through the offline teacher. Only successful verified demonstrations supply labels. No optimizer runs.

Registration SHA-256 is `e6958d49d1cebf62a324eaea87e05f1835a0e903573b10df1b034d31540cfdc7`. To reproduce locally in a fresh directory, use the standard environments and public catalog.

```sh
.venv/bin/python -m tools.record_case paths fetch
out=artifacts/path-qualification
receipt=$(.venv/bin/python -m tools.record_case paths register "$out")
.venv/bin/python -u -m tools.record_case paths run "$out" --registration-sha256 "$receipt"
.venv-mlx/bin/python -m quiblet screen artifacts/qwen05b-baseline artifacts/path-screen \
  --original data/cache/targets/SmolLM2-360M-Instruct \
  --updated data/cache/targets/slm-agent-path-normalizer-smollm2-360m
```

### File path result

**Exclude this update.** The [public panel](../artifacts/path-qualification-20261218/public-qualification.json) failed after 155 seconds. The specialist improved path resolution from 0 to 76 of 216, but even its 95% upper accuracy bound was only 42% against a 70% floor. Copying fell from 215 to 50 of 216. Year reading rose from 185 to 197 of 300, with 35 gains and 23 losses. Its lower accuracy bound was 59.992% and the upper bound on losses among previously correct answers was 18.07%. Both reading criteria were inconclusive. The runner stopped before the second panel, controls and teaching.

The pilot missed a substantial difference between packages. The specialist resolved 71 of 90 paths across three packages and 5 of 126 across Django and Airflow. Of 127 well-formed wrong records, 120 named a file outside the six options. Paths with at most two separators made up 22 of 24 pilot questions and 94 of 216 public questions. Even among those shorter paths, success was 1/28 on Django and Airflow and 53/66 elsewhere. Package and depth both varied, so this comparison cannot isolate the cause. Sample a range of sources and depths before investing in full qualification.

The [separate general screen](../artifacts/path-screen-20261218/b6727c25e1a64930ee9297cf007205af17b412741c40c7f6012a8e64627595a9/screen/report.json) covered all 349 questions per model. The 318 binary questions went from 82 to 78 correct, with 33 losses and 29 gains. This average conceals the task-specific failure. Keep the two continuous tasks separate.

## Can the JSON specialist preserve reading?

**Decision.** Give the [JSON specialist](#smollm2-decision-on-18-december) one fresh study. Its repair gain and copy loss were large, and the 50% blend looked more promising than the 75% blend used for arithmetic. Reading preservation was uncertain with only 60 initially correct answers. Use new packages and articles. The original judgment stands. This follow-up tests a narrower reading problem. If either panel is inconclusive or fails, move to a different update.

**Why this candidate?** The [traceback specialist](https://huggingface.co/ishaanranjan/slm-agent-trace-localizer-smollm2-360m) at revision `496bac61b2dbf3feecfcfc43eeb4c9f0e323f0e9` got [46/64 locations](../artifacts/qualification-review-20261218/trace-grh50f5p/results.json) right versus 0/64 for its parent. Copies fell from 32 to 25 of 32. Neither model could reliably report the first project frame when asked (0/32 each). Using the [author's system instruction](https://github.com/IshaanAyaan/slm-agents/blob/d0fd7bff420c2f2f0446599ca2b169cc4f03b06a/slm_harness/subroutines/trace_localizer.py) on a subset gave 20/30 correct locations. The specialist lost 17 of 76 correct reading answers. Keep this as discovery evidence only.

### Reading pilot

The [generator](../tools/nq_guard.py) uses [Natural Questions](https://github.com/google-research-datasets/natural-questions) training passages from [DPR](https://github.com/facebookresearch/DPR), verified against the [ParlAI checksum](https://github.com/facebookresearch/ParlAI/blob/main/parlai/tasks/natural_questions/build_open.py#L16-L21). Require a single annotated year, one occurrence of the answer and at least one distractor. Limit passages to 1,280 characters. Match Wikipedia titles to the article URLs, excluding SQuAD training titles and every named WikiSQL training title. This yields 1,939 distinct articles. Set aside the same first 128 for all pilot comparisons.

| Pilot prompt on 128 passages | Original | JSON specialist | Original answers lost |
| --- | ---: | ---: | ---: |
| [Passage, question and short output instruction](../artifacts/qualification-review-20261218/year-m19vd5k3/results.json) | 76 | 67 | 12 |
| [Labeled passage and question](../artifacts/qualification-review-20261218/year-fk4dyp35/results.json) | 62 | 43 | 24 |
| [List the possible years](../artifacts/qualification-review-20261218/year-yjw6_eri/results.json) | 58 | 19 | 40 |

These are exact four-digit answers. Counting a trailing period as correct in the last condition would increase the specialist score from 19 to 59. Keep the exact rule. The pilot also exposed dense passages with many possible years. On the 56 short-instruction questions with exactly two four-digit years in the passage and none in the question, scores were 48 and 43 with six losses. Use this specific task on fresh articles. Selecting a subset during discovery limits the claim. Even a pass cannot establish broad reading preservation. Keep the earlier [16-task screen](#smollm2-decision-on-18-december) as a separate warning about other losses.

### Frozen follow-up

1. The [registration](../artifacts/records-qualification-20261218/registration.json) fixes both panels. Each measures 128 malformed READ calls and 128 exact copies of records containing quoted digits. Keep the [original prompts](../tools/repair_actions.py). Parse the first public definition of each module from [pinned wheels](../configs/smollm2_records.json) in memory. Use six new packages per measured panel with equal task counts within each package. Assign each package to only one partition. The [generator](../tools/record_questions.py) also reserves 32 repairs, 32 copies and eight articles per panel. The reserves stay unused.
2. Measure 300 reading questions per panel, each from a distinct article outside the pilots. The correct year comes first in 190, second in 110. Always picking the first year scores 63.3%. Require a 95% lower bound of at least 65%, which needs 212 correct. The earlier year is correct on 150 public and 138 independent questions. Require the 95% upper loss bound among originally correct answers to stay at or below 15%. If 240 start correct, at most 25 losses pass. Assuming independent losses at rates of 7.5%, 10% or 12.5%, the probability of clearing this particular limit twice is about 92%, 40% or 4%. The pilot is too small to distinguish those rates. These are screening rules, with shared prompts and package clusters.
3. Use greedy FP16, queue width six, 96 tokens and a required stop. The [grader](../tools/grade_records.py) checks JSON values, keys and types, rejecting duplicates. Keep both 10-point paired change bounds and the 70% repair accuracy floor. Stop before any controls unless both panels qualify. Compare unchanged weights, rollback and the public choice from 25%, 50% and 75% reference. Require 30% copy recovery, 70% gain retention, continued repair gain and accuracy, at most 25% new repair losses, zero observed losses on updated correct copies, both reading limits and at most 5% observed damage to stable answers. Replay the public choice through the offline teacher. Count only independently verified successes as demonstrations.
4. The [audit](../artifacts/qualification-review-20261218/audit.log) reproduced the earlier JSON inputs and file path verdict, checked the new labels against module definitions and confirmed source separation. Both tokenizers and the inference runtime matched on [all 1,256 inputs](../artifacts/records-qualification-20261218/registration.json). The [pilot replay](../artifacts/qualification-review-20261218/preflight.log) reproduced both endpoints on both panels in 24 checks using discovery examples only. No optimizer or hosted teacher runs.

Registration SHA-256 is `2f43f41e7bc6d49cb80891b96c4adf384afea086bba6aaff77c5409b3a2d5393`. Preparation took 10.4 seconds. Reproduce in a fresh directory using the local setup.

```sh
.venv/bin/python -m tools.record_case json fetch
out=artifacts/records-qualification
receipt=$(.venv/bin/python -m tools.record_case json register "$out")
.venv/bin/python -u -m tools.record_case json run "$out" --registration-sha256 "$receipt"
```

### JSON follow-up result

**Keep this update excluded.** The [public panel](../artifacts/records-qualification-20261218/public-qualification.json) was inconclusive after 125 seconds. Independent checking, blend selection and teaching never started. All 1,112 answer grades and input receipts matched on review. Repairs went from 0 to 128 of 128, copying from 128 to zero. The specialist converted both quoted numbers to integers on every copy and left the other fields intact.

Year reading fell from 230 to 214 of 300. The specialist gained eight answers and lost 24. Accuracy cleared the 65% floor, but the 95% upper loss bound among the original 230 correct answers was **15.1276%** against 15%. Fourteen losses were wrong four-digit answers, three were wrong with extra text, two were truncated and five contained the correct year with extra text. Accepting a trailing period on both models would change the verdict. The registered answer contract stands. The [original result](#smollm2-decision-on-18-december) and [general screen](../artifacts/smollm2-screen-20261218/54ed3a3728a84de2aa1e25ba226acb0608ccc050b66d93fa17ee3fcca4299ab5/screen/report.json) also remain relevant.

## Order extraction and literal dates

**Question.** Can a repair preserve the ability to convert dates to ISO format, restore exact transcription when requested and recover short answers on a separate reading task? This is a different real update to the same [Qwen3 parent](../configs/qwen3_arithmetic.json) used for arithmetic. Assign both to training. The [order adapter](https://huggingface.co/kukutx/qwen3-0.6b-order-extract) was trained with supervised LoRA on synthetic orders. Its author reports 30% to 99.2% on 120 examples using Q8 weights. We test FP16, English only and a single user message. The author's system instruction becomes the first part of the normalization request. A conventional date parser can handle these forms. This is practice in repairing weights, with no claim about real invoices.

### What changed in discovery

The [order pilot](../artifacts/order-discovery-20261218/test-_6ni0eaf/results.json) reused 12 orders across requests. The specialist correctly copied all 12 complete JSON records and failed all 12 requests to extract the same fields while preserving the original date. A [separate pilot](../artifacts/order-discovery-20261218/test-75e25ad4/results.json) reused the 128 discovery articles. Exact year answers fell from 94 to 53 with 41 losses. Of those losses, 21 still contained the answer string. This is evidence of interference with a response contract. We cannot infer that the model forgot the underlying facts.

The [blend pilot](../artifacts/order-discovery-20261218/blends-j61t5jox/blended.json) used the first 48 reading questions, together with the orders and 24 shuffled tables. All arms scored 24/24 table lookups when allowed one JSON code block. Requiring a bare object would have scored the parent 3/24 despite correct values. The [final lookup pilot](../artifacts/order-discovery-20261218/test-sxi0216e/results.json) explicitly permitted either form and both endpoints got all 24 right. Order answers still require bare JSON.

| Pilot weights | Normalize /12 | Literal /12 | Already ISO /12 | Year /48 |
| --- | ---: | ---: | ---: | ---: |
| Original | 0 | 12 | 11 | 32 |
| Specialist | 12 | 0 | 12 | 16 |
| 25% original | 12 | 0 | 12 | 25 |
| 50% original | 12 | 3 | 12 | 30 |
| 75% original | 12 | 11 | 12 | 32 |

The strongest pilot blend also won on arithmetic. If this repeats, a fixed recipe could solve both. The cases differ in task and optimization method but would give little evidence that adaptive search is worthwhile. Compare against that recipe directly. Neither case can demonstrate transfer to a new lineage.

### Frozen order study

1. The [checkpoint builder](../tools/order_models.py) checks the [pinned adapter](../configs/qwen3_orders.json), merges 196 linear updates in FP32, then casts both arms to FP16. Preserve all 151,936 output rows. Disable thinking and verify token equality with the native tokenizers. The [offline checks](../artifacts/order-discovery-20261218/verify.log) matched six weight shards and all 2,584 distinct inputs. The longest canonical answer plus stop took 53 tokens. [Pilot replay](../artifacts/order-discovery-20261218/preflight.log) reproduced both endpoints on both panels in 40 comparisons.
2. Each [panel](../tools/order_questions.py) measures 144 conversions, 144 literal dates and 144 already-normalized orders. Each order has a unique customer and calendar date. The names, cities and dates exclude those in the 648 [published training, validation and extraction examples](https://huggingface.co/datasets/kukutx/order-extract-multilingual/tree/bdd880890242dca0237d242c3bdb5addf43a5d9f/data). Balance templates, punctuation and date ambiguity. Shared phrasing limits generalization.
3. Include 384 fresh [Natural Questions](../tools/nq_guard.py) articles with three to six distinct years recognized in 1000–2019. Exclude all pilot articles and the entire previous two-year stratum. On the comparable 59 pilot questions, scores fell from 42 to 19. Require recovery of this regression separately from literal dates. Guard 256 unrelated [WikiSQL lookups](../tools/order_tables.py), balanced by position and numeric rank, excluding earlier pages and repeated label–number pairs. Also guard orders already in ISO format. Reserve a further 220 questions per panel and leave them unused.
4. The [runner](../tools/order_case.py) uses greedy decoding at width six, a 96-token cap and a [strict checker](../tools/grade_orders.py) with a required stop. On each panel require paired lower bounds of ten points on conversion gain and both regressions, at least 70% conversion accuracy and 60% on each guard, with at most 15% guard losses. Stop on failure or uncertainty. Report the 16-task screen separately.
5. Compare unchanged weights, rollback and the public choice from the three blends. Require at least 30% recovery **on each regression**, 70% gain retention, continued conversion gain and accuracy, both guard floors and at most 5% observed damage to stable answers. Limit new losses to 25% on conversion, 15% each on reading and both guards, and zero observed losses on literal dates. Replay only the public choice with a scripted teacher. No student training runs.

The [registration](../artifacts/order-qualification-20261218/registration.json) took 17.8 seconds and has SHA-256 `aa3859b234109857c4501a4bccab8d7ba184191a067aae5635e121a2d937f36a`. To reproduce in a fresh directory, use the local setup and general catalog.

```sh
.venv/bin/python -m tools.order_case fetch
out=artifacts/order-qualification
receipt=$(.venv/bin/python -m tools.order_case register "$out")
.venv/bin/python -u -m tools.order_case run "$out" --registration-sha256 "$receipt"
.venv-mlx/bin/python -m quiblet screen artifacts/qwen05b-baseline artifacts/order-screen \
  --original "$out/models/original" --updated "$out/models/updated"
```

### Order results

**Qualified for training.** Both [public](../artifacts/order-qualification-20261218/public-qualification.json) and [independent](../artifacts/order-qualification-20261218/independent-qualification.json) panels passed. On [public selection](../artifacts/order-qualification-20261218/controls/selection.json), only the 75% original blend cleared every check. Literal recovery failed at 25% and was inconclusive at 50%. The [complete study](../artifacts/order-qualification-20261218/result.json) took 44 minutes 34 seconds.

| Independent questions | Original | Specialist | 75% original | Paired result |
| --- | ---: | ---: | ---: | --- |
| Convert a date /144 | 0 | 138 | 132 | Kept 131/138 gains and added one |
| Copy the literal date /144 | 141 | 0 | 141 | Recovered 139/141 losses and added two |
| Answer a year /384 | 257 | 173 | 251 | Recovered 79/92 losses and kept four of eight gains |
| Already ISO /144 | 118 | 137 | 137 | Kept all 22 gains |
| Table lookup /256 | 255 | 239 | 251 | Recovered 13/16 losses and damaged one stable answer |

The [independent comparison](../artifacts/order-qualification-20261218/controls/controls.json) found 218/233 recoveries across the two targeted regressions, 131/138 retained conversions and one damaged answer among 519 stable answers. Leaving the specialist unchanged recovered nothing. Full rollback discarded every conversion gain. The [scripted teacher](../artifacts/order-qualification-20261218/demonstration/study.json) reproduced the chosen patch. Reusing the verified answers for identical weights adds no independent evidence.

**Interpretation.** Of the 92 lost year answers, 51 contained the correct year. On the [separate general screen](../artifacts/order-screen-20261218/dd6e1030ebe7a9b5bc9b116a86c00965ddad12b1ce3a58868897f3c50f091c30/screen/report.json), strict multiple choice fell from 49 to 17 of 128. Thirty of the 34 losses had invalid format. An exploratory reading accepting a completed answer with one unambiguous option label scored 64 versus 57. Keep the strict scores. Evidence for response-format interference is much stronger than evidence for forgotten facts.

The [two training entries](../artifacts/review-20261219/training-candidates.json) validated together. The demonstrations provide ten different inputs but just five distinct action sequences, each repeated twice. Both specialists share a parent. A learner could copy the same program in every case. Keep the 75% recipe as a direct baseline and look for a case that rewards a different decision. We still need an unrelated development update to measure transfer.

## Supplementary SmolLM2 comparison

**Question.** Does a 50% blend restore copying while keeping more JSON repair skill than the Qwen3 recipe? The [follow-up](#json-follow-up-result) stopped correctly at a 15.1276% upper bound against 15%. That small gap motivates a separate exploratory comparison. The original verdict stays inconclusive. This comparison supplies no training examples, rewards or development evidence for model selection.

The historical runner regrades the original public results and verifies the unchanged inputs. It copies the preassigned independent catalog to a fresh directory, freezes all five patches before measurement and uses only the 556 designated questions per panel. Compare 50% and 75% original weights on copy recovery, retained repairs, reading and damage to stable answers. Report 25%, unchanged and full rollback alongside them. Verify both endpoints token for token and report every original check, including failures and uncertainty. Any promising difference needs replication on fresh data.

The [registration](../artifacts/records-practice-20261219/registration.json) has SHA-256 `cb5ba7a283463ed16564f5758cd2a8375bc47eca94d45db8767642c833de4240`. Reproduction requires the completed original study and `tools/records_practice.py` at Git revision `1e990fe`. All 84 registered source files match that revision.

### The best fixed fraction changed

The [exploratory run](../artifacts/records-practice-20261219/result.json) took 12 minutes 18 seconds. The [audit](../artifacts/review-20261219/verify_practice.log) reproduced all 5,560 candidate records. A separate read of the texts confirmed all 2,224 endpoint grades. There were no shared packages, articles or rendered questions across the two measured panels.

| Original weights | Public copies /128 | Public repairs /128 | Independent copies /128 | Independent repairs /128 | Independent years /300 | Damaged stable /205 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0% | 0 | 128 | 0 | 128 | 211 | 0 |
| 25% | 0 | 128 | 0 | 128 | 222 | 1 |
| 50% | 120 | 128 | 109 | 128 | 226 | 1 |
| 75% | 128 | 29 | 128 | 10 | 226 | 0 |
| 100% | 128 | 0 | 128 | 0 | 226 | 0 |

The midpoint won on combined repair and copying accuracy within each of the 12 packages. On independent examples, moving from 50% to 75% bought 19 more copies at the cost of 118 repairs. All 19 midpoint copy errors converted both quoted numbers to integers. Both blends read 226 years correctly, but differed on eight questions. All repair examples used the same READ schema and corruption, limiting the scope of the comparison.

The [independent reading check](../artifacts/records-practice-20261219/independent-endpoints.json) cleared the loss limit with 21 losses among 226 previously correct answers, upper bound 13.85%. The specialist's accuracy was 211/300, lower bound 64.81% against 65%. Both panels remain inconclusive for different reasons. This is strong evidence against using one fraction everywhere. Selecting a fraction by public validation is still a simple alternative to learning.

## Development on Gemma grammar correction

**Question.** Can a repair keep verb corrections and obey an instruction to reproduce a mistake verbatim? Use the [Gemma 3 270M instruction checkpoint](https://huggingface.co/unsloth/gemma-3-270m-it) and a [released grammar specialisation](https://huggingface.co/akashsomanai/grammar-corrector-gemma-3-270m-it) with [pinned sources](../configs/gemma_grammar.json). This is a separate development lineage and a real update tested on constructed sentences. The [runner](../tools/catalog_study.py) rejects teaching plans, compares public-selected controls independently, removes training rewards and never runs a teacher. The development result can guide study design. Final cases stay sealed.

**Checkpoint audit.** The updated metadata claims tied embeddings, but the file contains two different tensors. [Transformers retained both](../artifacts/grammar-discovery-20261219/head.log). The [builder](../tools/grammar_models.py) preserves both, copies the parent's shared embedding into an explicit output head and uses the same text metadata after checking both native token streams. The two generation stops remain 1 and 106. Exclude the image ID beyond the 262,144 text rows. All 474 staged tensors matched the source values after FP16 conversion. Native and staged MLX generation matched on [168 pilot responses](../artifacts/grammar-discovery-20261219/parity.log), including token IDs and stop reasons. [Replaying both endpoints](../artifacts/grammar-discovery-20261219/preflight.log) reproduced another 32 pilot measurements.

**Scope.** The [number pilot](../artifacts/grammar-discovery-20261219/numbers-r2bkdak1/results.json) used 24 nouns in matched variants. With an explicit request for only the corrected sentence, the specialist scored 44/48 on plurals and 0/48 on singulars. The parent scored zero on both. Plural copying fell from 48 to 10. Two [earlier pilot](../artifacts/grammar-discovery-20261219/pairs-41wzfqjk/results.json) targets had unrelated article or spelling errors. Exclude those materials. Test plural agreement only. This selection and the small set of sentence templates limit any general grammar claim.

**Frozen study.** The [generator](../tools/grammar_questions.py) assigns nouns and first names to one partition each. Each panel measures 192 corrections, 192 quotations of incorrect sentences, 192 clean repetitions and 96 order receipts. Counts, places and tenses balance within each measured partition. Repeated nouns use distinct subjects and predicates. Each task reserves 24 more questions. [Score exact text](../tools/grade_grammar.py) after stripping outer whitespace with a required stop within 48 tokens. Require lower bounds of ten percentage points on correction gain and quote loss, 70% correction and guard accuracy, 70% gain retention and 30% quote recovery. Limit new losses to 25% on correction and 15% elsewhere, with at most 5% observed damage to stable answers. The [registration](../artifacts/grammar-development-20261219/registration.json) has SHA-256 `77dd1c9d18ecce5cfb9154d108ac7cd9aa685368a414c5b6aab44cca17dc4008`.

### Gemma results

**Keep this as a development case.** The [six-minute study](../artifacts/grammar-development-20261219/result.json) passed both [public](../artifacts/grammar-development-20261219/public-qualification.json) and [independent](../artifacts/grammar-development-20261219/independent-qualification.json) checks. The [audit](../artifacts/review-20261219/grammar-audit.log) reproduced 5,376 candidate and 2,688 endpoint grades, the public ranking, independent scores and split validation with both Qwen3 entries.

| Independent questions | Parent | Specialist | 50% original |
| --- | ---: | ---: | ---: |
| Correct plural agreement /192 | 4 | 176 | 169 |
| Quote the incorrect sentence /192 | 192 | 37 | 192 |
| Repeat a clean sentence /192 | 192 | 186 | 192 |
| Preserve a receipt /96 | 96 | 95 | 96 |

The specialist changed only the verb on 141 of 155 lost quotations. The midpoint restored all 155, retained 156/173 new corrections and damaged 0/321 stable answers. The [public choice](../artifacts/grammar-development-20261219/controls/selection.json) matters. The 25% blend also passed publicly. The 75% recipe from both training cases retained just 69/169 gains on public questions. It was never tested on the independent panel. This gives us a way to distinguish a student that repeats one action from one that measures the trade-off. No Bonsai evaluation has taken place on Gemma.

## Traceback localization and typed records

**Question.** Does a specialist need a more selective change than the Qwen3 blend? This [SmolLM2 update](https://huggingface.co/ishaanranjan/slm-agent-trace-localizer-smollm2-360m) belongs to training only. Keep the [earlier diverse pilot](#can-the-json-specialist-preserve-reading) in view. In a narrower [single-trace pilot](../artifacts/trace-discovery-20261219/run.log) localization rose from 0 to 54/56. The [midpoint](../artifacts/trace-discovery-20261219/midpoint.json) kept 27 gains and recovered none of 48 quoted copies across two schemas. [75% original](../artifacts/trace-discovery-20261219/qwen_rule.json) recovered all copies but kept no gains. The specialist also lost all ten previously correct JSON lookups from 24 pilot tables. Plain-text lookup changed from 5 to 9, so measure the JSON contract explicitly.

**Prompt dependence.** A request for only an integer produced no correct strict replies across 48 arithmetic items per endpoint. Reading complete correct equations as well gave 44 versus 11. When the [new prompt](../artifacts/trace-discovery-20261219/math) explicitly permitted either form the [new grader](../tools/grade_trace.py) found 46 versus 47. The old pilot logger still compared only bare integers. Use the revised prompt and verify both operands, operator and result. Treat arithmetic as a guard.

**Frozen study.** The [trace questions](../tools/trace_questions.py) use the upstream seven error categories, two project roots, two or three project frames and one or two trailing library frames. These are rendered examples with known locations. They test extraction and classification. They cannot establish causal diagnosis of executing software. Each panel measures 140 locations, 140 copies with quoted line numbers, 140 numeric copies, 192 equations and 192 WikiSQL lookups. The [audit](../artifacts/trace-discovery-20261219/verify.log) verified 1,888 distinct prompts including reserves. Exclude the order study's 608 table pages and all repeated label–number pairs. Keep projects and first operands disjoint across partitions. Shared templates and repeated operands within a partition limit statistical independence.

Require both losses separately, 30% recovery of each and zero newly wrong answers on the sparse updated successes in either. Require ten-point lower bounds on gain and both losses, 70% localization accuracy and retention, at most 25% new localization losses, both guard floors at 70%, guard loss limits of 15% and observed stable damage at most 5%. Select among 25%, 50% and 75% original on public data. Independently compare with rollback and unchanged weights, and replay the selected program. Only verified successes can supply examples. The [registration](../artifacts/trace-qualification-20261219/registration.json) has SHA-256 `9052e557e09f4f4751964a95e5d91884056eb2f4810a829a8927edc73a3cd9af`.

Run either study locally with a fresh output directory. Set `study=grammar_case` for development or `study=trace_case` for training-case qualification.

```sh
study=grammar_case
out="artifacts/$study"
.venv/bin/python -m "tools.$study" fetch
receipt=$(.venv/bin/python -m "tools.$study" register "$out")
.venv/bin/python -u -m "tools.$study" run "$out" --registration-sha256 "$receipt"
```

### Traceback results

The [public](../artifacts/trace-qualification-20261219/public-qualification.json) and [independent](../artifacts/trace-qualification-20261219/independent-qualification.json) panels both qualified the update. A passing case means the gain and both regressions were measurable. A repair must still pass its own tests.

| Behavior | Public parent → specialist | Independent parent → specialist |
| --- | ---: | ---: |
| Locate the project frame /140 | 0 → 120 | 0 → 118 |
| Preserve a quoted line number /140 | 138 → 0 | 139 → 0 |
| Return the requested JSON lookup /192 | 38 → 0 | 44 → 1 |
| Copy a numeric line number /140 | 140 → 139 | 140 → 139 |
| Calculate a result /192 | 184 → 178 | 176 → 176 |

Across both panels all 277 lost copies changed only the line number's type. The independent panel lost 44 table answers and gained one. Of the 44 losses, 23 still included the right integer. Locations were correct on 59/70 independent questions with one trailing library frame and 59/70 with two. A [sensitivity check](../artifacts/review-20261219/trace-panels.log) resampled the 24 first operands as clusters, 50,000 draws per panel with seed 20261219. The 95% percentile ranges for conditional arithmetic losses were 1.1–6.1% publicly and 0–1.8% independently. Neither suggested a different guard decision.

None of the [public blends](../artifacts/trace-qualification-20261219/controls/selection.json) passed. The 25% blend got 102/140 locations and 15/192 lookups. The 50% blend got 44 and 32. Neither copied a quoted line correctly. The 75% blend got 138 copies but just five locations. The prespecified ranking chose 25% for independent testing. The obvious next comparison is a selective repair against this fixed search budget.

The [independent comparison](../artifacts/trace-qualification-20261219/controls/controls.json) found only 5/44 lost lookups and 0/139 lost quoted copies recovered. The blend kept 90/118 newly correct locations and damaged 0/314 stable answers. Both recovery requirements failed. Uncertainty on localization preservation made the overall grade inconclusive. The [27-minute study](../artifacts/trace-qualification-20261219/result.json) reproduced the patch from clean weights. The [answer audit](../artifacts/review-20261219/trace-audit.log) reproduced 6,432 candidate and 3,216 endpoint grades. The [admission check](../artifacts/learning-review-20261219/admission.log) rejected that demonstration, leaving the two Qwen3 demonstrations unchanged. Keep this failure for analysis only.

## Supervised training review

**Review before updating weights.** The [joint registry](../artifacts/learning-review-20261219/registry.json) contains three training updates and one development update. Two share a Qwen3 parent. The third is the SmolLM2 trace specialist. Only Gemma supplies development measurements. The excluded JSON and path models, the exposed TactLM pair and the final evaluation are outside this study. [Registry and job validation](../artifacts/learning-review-20261219/check.log) checked all four entries and the Bonsai installation. The joint registry digest is `300f0723414cfcfe63abc9d3a343dacf97bf79ae829487df70ec538933d52c7e`.

1. **Measure the starting point.** The [offline plan](../artifacts/learning-review-20261219/observe.json) runs frozen Bonsai on Gemma first, seed 501, with 12 decisions and 7,200 seconds including tool work. Then collect four unassisted decisions per training case with seeds 31, 32 and 33. Save only usable training snapshots. Early stops and failures count. No teacher, paid service, optimizer or final questions are in this plan.
2. **Choose examples by behavior.** The [admission check](../artifacts/learning-review-20261219/labels.log) on the two Qwen3 replays found 594 labeled tokens across ten prompts. All five action sequences repeat. Each turn gets 20% of its case's weight despite the write action carrying 170/297 labels. The three tokens closing the empty reasoning block on each action are masked. These examples can teach a workflow but present no reason to choose a different repair. Use the collected training openings to identify the first consequential mistake, demonstrate the next useful action and verify the full continuation from clean weights. Exclude unsuccessful replays, student prefixes, private checks and all Gemma interactions from labels.
3. **Compare before scaling.** After review and authorization, start with the tested rank-8 final feed-forward adapter, one epoch, learning rate 0.0001, clipping at 1 and equal weight by case, then decision. Check finite updates, frozen weights, reload and masked labels. Compare against frozen Bonsai with the same seed, information and budget on Gemma. Report execution, valid submission and independently verified recovery separately. One development start is a feasibility check. Compare against the public-selected blend as well. If the student simply repeats 75%, inspect its decisions before adding more demonstrations.
4. **Review RL separately.** Require different eligible outcomes within paired unaided attempts on at least two training cases. A scripted success, a policy tie or a private checker failure cannot establish that signal. Compare paired feedback with supervised refitting on the same draws. Request authorization before training or any paid teacher use.

The observation plan digest is `96804d2f7a0b59046ebaf145557bb1058127369927c03b75cf3fa43af07478bf`. The [469 case and assessment tests](../artifacts/review-20261219/study-tests.log) and [109 study and teacher tests](../artifacts/learning-review-20261219/study-tests.log) passed. Inspect the existing study with `.venv/bin/python -m quiblet.learning status artifacts/learning-review-20261219/observations`. Keep the registered inputs intact for later matched comparisons.

## Learning when to change the repair

**19 December 2026.** There is enough evidence to produce supervised examples locally. Independent choice of repair remains unproven. In the [earlier assisted experiment](#decision-after-the-full-day) Bonsai changed the coefficient in a supplied program. The revision ran when the host tested it later. The full day ended without a submission. In the [frozen study](../artifacts/learning-review-20261219/observations/jobs/frozen/result.json) the new Gemma start used 4,211 generated tokens in 12 decisions, executed one of two commands successfully and never tested or submitted. One seed cannot establish a capacity ceiling.

The three four-decision openings cost about 44 minutes including setup. Arithmetic showed repeated reading. Orders tried to add shard filenames as numbers. The traceback start completed four Python inspections and saved weight differences. Each snapshot still allowed eight decisions. These are places to teach the next move. Four decisions do not measure whether those episodes would eventually succeed.

### The distinguishing decision

Use the **same first experiment** on arithmetic and tracebacks. Restoring 75% of each parent tensor recovers many losses on both. Only one should finish. The figures below use the original public FIT and VERIFY cohorts. The denominators count new successes and regressions in the assigned behaviors, with damage measured on all stable answers.

| Target and intervention | Recovered | Gains retained | Stable answers broken |
| --- | ---: | ---: | ---: |
| [Arithmetic, 75% parent](../artifacts/carry-qualification-20261218/controls/selection.json) | 121/139 | 106/117 | 12/828 |
| [Orders, 75% parent](../artifacts/order-qualification-20261218/controls/selection.json) | 220/235 | 126/136 | 1/506 |
| [Orders, sparse changes](../artifacts/learning-review-20261219/discovery/orders-sparse/public.json) | 171/235 | 129/136 | 0/506 |
| [Tracebacks, 75% parent](../artifacts/trace-qualification-20261219/controls/selection.json) | 162/176 | 5/120 | 1/317 |
| [Tracebacks, last MLP correction](../artifacts/learning-review-20261219/discovery/trace-contrast/public.json) | 170/176 | 119/120 | 1/317 |

On orders the [attention transplant](../tools/repair_programs/attention.py) keeps specialist attention and restores the other tensors from the parent. It retained 61/65 new normalizations but recovered 9/69 literal dates and 19/38 years on [FIT](../artifacts/learning-review-20261219/discovery/orders-attention/fit.json). The [sparse change rule](../tools/repair_programs/sparse.py) keeps an updated entry only if its absolute change exceeds twice the root mean square change within its tensor. It retained 60/65 and recovered 51/69 and 24/38 on [the same questions](../artifacts/learning-review-20261219/discovery/orders-sparse/fit.json). The saved replacement tensors are dense. These are alternative routes to recovery. The 75% blend remains a strong competitor. Each lesson needs its own independent pass.

The same edits behaved differently on the other Qwen3 update. On arithmetic FIT, [retaining attention](../artifacts/learning-review-20261219/discovery/carry-attention/fit.json) recovered 21/70 lost sums, kept 54/56 new products and broke 24/427 stable answers. The [sparse edit](../artifacts/learning-review-20261219/discovery/carry-sparse/fit.json) recovered only 3/70 sums despite keeping all 56 new products. The two updates differ in training, behaviors and questions. A shared architecture alone gives an inadequate rule for choosing the intervention. These exploratory public trials are additional search cost and cannot establish an investigator advantage.

On [fresh order questions](../artifacts/learning-review-20261219/discovery/confirm-orders.log) the sparse edit restored 55/71 literal dates and 41/57 years while retaining 69/71 normalization gains. Both methods pass the public contract. Under the declared utility the blend leads 0.866 to 0.690. The sparse alternative retained three additional normalization gains and broke one fewer stable answer across the full public panel. Include it as a different successful route if it also passes independent checking. Keep the higher-utility blend as the baseline. This tests whether teaching a broader repertoire helps, with a real risk of steering the student away from a better default.

### A different way to repair a model

The [targeted program](../tools/repair_programs/contrast.py) changes one weight matrix in SmolLM2. It uses public FIT histories. For lost answers, it tries to reproduce successful parent output while keeping JSON field types. For gained and stable answers it asks for zero change. It runs the specialist on the desired prefixes, records the inputs to the last MLP output projection and the final normalization, and finds the strongest rival token at each position. The direction from that rival's readout vector to the desired one gives a local correction. A regularized least-squares solve fits those corrections together with the preservation requests. The FP16 patch is 4,915,312 bytes.

This depends on Llama's final residual addition, RMSNorm and bias-free readout. The program rejects incompatible architectures or inadequate coverage of currently successful behaviors. It targets an approximate two-logit margin at the previous scale and holds the rival fixed. The solve, rounding and free generation can all break the approximation. The test must therefore decode complete answers and check every behavior. An effective edit site alone tells us little about where the regression originated. [Does Localization Inform Editing?](https://arxiv.org/abs/2301.04213)

The public fit used 93 completions, 1,954 target positions and all 21 lost table answers in FIT. Two fresh runs produced patch digest `715ab71ae0068bb50158bec11235fb71bf58995370d179d8f1bafbc8ef6a0258`. The table shows why fitting accuracy alone would mislead.

| Behavior | FIT | [Fresh VERIFY](../artifacts/learning-review-20261219/discovery/confirm-trace.log) |
| --- | ---: | ---: |
| Lost quoted copies restored | 69/69 | 68/69 |
| Lost table answers restored | 21/21 | 12/17 |
| Localization gains kept | 58/59 | 61/61 |
| Previously stable arithmetic and numeric copies broken | 0/156 | 1/161 |

**Independent training check.** The [first teacher replay](../artifacts/learning-review-20261219/observations/jobs/trace-demo/attempt/grade/assessment.json) passed. The program regenerated the selected patch from clean weights. It recovered **137/139 quoted copies and 29/44 table answers**, retained **117/118** localization gains and damaged **0/314** stable answers. The public-selected blend recovered 0 and 5, retained 90 and damaged 0 on that panel. The correction used public example activations and additional engineering and search, so this is a comparison of realized repairs on one update. It cannot establish a learning effect or equal-cost method superiority.

The [admitted demonstration](../artifacts/learning-review-20261219/trace-first/summary.json) has seven decisions and 1,664 labeled tokens. The job took 936 seconds including 639 seconds of investigation and 277 seconds of assessment with other work running. Its first test retained 5/120 public localization gains. It recorded the problem, wrote the targeted change, tested it and submitted the second patch. This is the first half of the matched pair. Count it once. It is assisted and ineligible for RL.

This work combines established ideas. [WiSE-FT](https://arxiv.org/abs/2109.01903) motivates interpolation, [TIES](https://arxiv.org/abs/2306.01708) motivates trimming small changes and [activation-guided recovery](https://arxiv.org/abs/2601.09398) motivates looking beyond uniform mixing. The contrast edit uses soft preservation like the [preservation and memorization framework](https://arxiv.org/abs/2403.14236). [AlphaEdit](https://arxiv.org/abs/2410.02355) offers a stronger constraint through projection, worth testing if preservation is the limiting factor. None of these citations establishes an effect on these targets or priority for this particular combination.

### How to tell whether Bonsai learned to choose

1. **Match what is taught.** [Replay the teacher scripts](../artifacts/learning-review-20261219/lessons.json) from a clean start and from each actual student opening. Give both arms identical target actions. Use the actual public results of each tool call. Successful lessons may include a technically valid first experiment with poor performance followed by a revision. The script specifies the decision in advance. It provides no evidence of student judgment. [On-policy expert corrections](https://proceedings.mlr.press/v306/lauffer26a.html) improved software agents in a much larger study. Their effect size cannot predict ours.
2. **Admit only verified data.** [Export both arms](https://github.com/joelsjo01/quiblet/blob/7bf84bb44a036d00967cbb11d7ff75166422a9b1/tools/lesson_export.py) after checking the study chain, training split, branch origin, last student exchange, test numbers, patches, scores, independent replay, label masks and case weights. Student outputs are history only. The teacher's empty reasoning transition is masked. Report prompt lengths and collection cost separately. Never mix the paired arms into a single claim of twice as many independent cases. All assisted attempts remain ineligible for RL.
3. **Separate reaching a decision from making it.** After authorization, compare equal updates from the same frozen model. The rank-eight adapter has 540,672 trainable values across the final gate, up and down projections. It can change output choices but cannot update the earlier features. Check unassisted starts and separately give matched public histories to each solver. Record valid program, first test, revision after a trade-off, submission, independent success and cost. A gain limited to supplied histories isolates a problem getting to that state. [Checkpoint handoffs](https://arxiv.org/abs/2609.19636) motivate this separation. The [model release](https://prismml.com/news/bonsai-2-5-27b) describes other coding benchmarks.
4. **Try to falsify transfer.** Three updates share only two parent lineages. A learner could recognize a task label or architecture and replay one script. Seek crossed training cases where the same family needs different decisions, and unrelated families need the same decision. Include healthy controls and cases where the correct action is to leave weights alone. Vary surface names independently of the mechanism. Compare against a fixed 75% blend, public-selected interpolation and an equally funded search over the same programs. Count distinct executed interventions and independent passes. Renaming files, changing coefficients or changing comments does not establish a new repair family.
5. **Raise the bar for discovery.** Withhold a repair family and related checkpoint lineages from training, freeze budgets before transfer tests, and allow unrestricted executable solutions within the normal sandbox. A novel-looking program needs independent success, replay on another compatible update and a serious comparison against the accessible alternatives. [AlphaEvolve](https://arxiv.org/abs/2506.13131) illustrates how evaluation-guided search itself can explain progress. Compare search at matched total cost before crediting learning.
6. **Let the draws decide when RL is informative.** [Chu et al.](https://arxiv.org/abs/2501.17161) found transfer gains from RL on rule and visual shifts. [Hou et al.](https://arxiv.org/abs/2611.14912) show that data coverage and matched rollout budgets can change the ranking. [Yue et al.](https://arxiv.org/abs/2504.13837) report weaker high-sample coverage in their RL experiments, while [ProRL](https://arxiv.org/abs/2505.24864) reports expansion under prolonged training. Measure first-attempt success and distinct successes across a fixed number of attempts. Retain the same-draw supervised comparison and the two-case minimum below. A diverse teacher set alone supplies no independent policy gradient.

The single Gemma case tests feasibility under a shift. It cannot demonstrate open-ended repair discovery. Keep Gemma interactions, independent answers, diagnostic hints, inconclusive updates and all reserved cases out of teacher inputs. Treat the independent training panel as an admission check once consulted. Reserve new lineages for claims about generalization.

### Collecting the first matched lessons

The historical [blend control](../artifacts/learning-review-20261219/blend-control/summary.json) contains 10 admitted decisions, five unique targets and 594 labeled tokens. Keep it separate. The [trace plan](../artifacts/learning-review-20261219/trace.json) appends a demonstration and a correction to the original observations. The [combined plan](../artifacts/learning-review-20261219/lessons.json) adds orders and arithmetic. Its digest is `ab065008737947eb352dc25728f0a22c25e3426e553b142851ef1231211516fb`. It schedules six scripted attempts. A complete export requires three independently successful pairs. Identical patches can reuse independent measurements. Repeating the same patch from different histories never doubles the effective target sample size.

The [tokenizer preflight](../artifacts/learning-review-20261219/label_preflight.log) predicts 18 decisions per arm, 13 distinct action sequences and 2,772 target tokens if every pair passes. That includes 1,166 tokens for the contrast program. Under equal case and decision weights its write receives only 1/21 of the total training weight. Track program correctness separately from selecting and submitting a test. A drop in average loss could reflect improved tool syntax alone. Both arms include the same scripted notes and empty reasoning transitions. A small gain on these examples cannot settle whether the frozen internal features can support unfamiliar algorithms.

Use the [study progress](../artifacts/learning-review-20261219/observations/progress.json) and the [collection log](../artifacts/learning-review-20261219/lessons-run.log) to distinguish scheduled work, measured results and exported data. The original three-case scripts are frozen in that study's combined plan. The [archived sources](../artifacts/diversity-20261220/review/source-snapshot/tools/) include the one-time script builder and first expansion queue. Verify the pinned sources as data. Use the [paired pilot check](#paired-supervised-pilot) for the current training inputs. Keep the JSONL files local because they contain model-visible histories.

## Is the first dataset diverse enough?

**19 December 2026 · Coverage audit.** Finish this collection and use it for an authorized supervised pilot. The narrow question is whether Bonsai can move from inspection to a tested submission without help. The present data cannot establish that it learned to choose or invent repairs. Keep RL on hold pending fresh, informative student attempts.

The [traceback pair](../artifacts/learning-review-20261219/trace-pair/summary.json) passed admission. The corrective version used 86,186 cumulative prompt tokens compared with 42,447 from the clean start. Both supply the same 1,664 target tokens. These counts include repeated context. The [first sparse order demonstration](../artifacts/learning-review-20261219/observations/jobs/orders-demo/attempt/grade/assessment.json) passed independent checking with 107/141 literal dates and 64/92 years recovered, 134/138 gains kept and 1/519 stable answers damaged. A completed demonstration alone does not qualify its paired correction.

### What a shortcut can achieve

The [plan audit](../artifacts/learning-review-20261219/coverage/summary.json) found three training updates, two parent lineages, four programs tried and three intended final methods. The attention transplant is shown only as an experiment to improve on. Interpolation and sparse restoration both reuse the difference between checkpoints. The targeted program estimates a new change from activations. It explicitly requires a Llama-compatible architecture. These methods cover fewer kinds of reasoning than the program count suggests.

If all pairs qualify, the [decision weights](../artifacts/learning-review-20261219/coverage/decisions.json) assign 63.1% to the common inspection, testing and submission actions, 27.4% to writing repair programs and 9.5% to notes. Exact targets appearing in multiple cases receive 53.6% of the total weight. These coefficients determine loss weighting. Actual gradients also depend on model predictions. The three planned corrections all begin before any student test. None teaches recovery from a student's own damaging patch. All three scripts finish with the latest test.

Three retrospective checks expose different weaknesses. These are analyses of recorded training cases. No new student inference or tuning was used.

1. **Memorizing a script.** The first inspection prints the number of named weights and the generation cap. Arithmetic gives (310, 512), orders (310, 96) and tracebacks (290, 96). A lookup table holding the three scripts can reproduce all 18 planned decisions without consulting repair feedback. This demonstrates that the labels permit memorization. It says nothing about whether Bonsai will actually do it.
2. **Choosing by architecture.** A [reanalysis of independently graded patches](../artifacts/learning-review-20261219/coverage/replay.json) uses the 75% blend for both Qwen3 targets and the targeted edit for SmolLM2. All three passed. Their mean per-case utility was 0.864 compared with 0.806 for the three intended teaching choices. The entire difference comes from substituting the blend on orders. This rule was devised after seeing the results, assumes the programs are available and has no validation on a new family. A sparse repair is useful to study the trade-off, while calling it optimal would give the wrong lesson.
3. **Choosing by two totals.** From [12 fully measured public candidates](../artifacts/learning-review-20261219/coverage/selection.json), take the three interior blends on each case, the attention and sparse edits on orders, and the targeted edit on tracebacks. A rule requiring over half the aggregate losses restored and over half the gains kept matched all 12 public decisions. It ignores stable damage and each individual behavior. This is a deliberately weak baseline to challenge on new cases. Keep the full checker unchanged.

I compared every pair of those candidates on the same target in both orders. The 19 pairs yield 38 orderings of the same evidence. The host chooses the higher-utility passing patch, or asks for revision if neither passes. Selecting the latest gets 12/38 correct. Selecting the most recoveries gets 24/38. Applying the two-total rule first and then preferring more recoveries gets 38/38. In 14 orderings neither option passes. There is only **one** pair where both pass. These are correlated diagnostic opportunities, never 38 independent training or evaluation cases. The public checker has information unavailable to the student. The simple rule uses only visible counts.

### Which data to add first

| Priority | What to collect | What it distinguishes |
| --- | --- | --- |
| 1 | On the same target, replay real public measurements in both orders with neutral filenames. Include a later harmful edit, two inadequate edits and a choice between two acceptable edits. | Whether the student uses feedback, can return to an earlier patch and recognizes when to continue. Evaluate supplied histories separately from unaided starts. |
| 2 | Find updates where an edit restores most losses and preserves most gains yet damages stable answers or fails one required behavior. Include cases where the smaller recovery is preferable. | Whether the full trade-off matters. Preserve the existing thresholds and check independent responses after selection. |
| 3 | Seek a Qwen update needing a selective repair and another training lineage where a simple restoration suffices. Repeat a similar regression across families. Seek two verified routes or credible failures per method across different updates. | Whether architecture or task wording alone determines the action. Record unsuccessful candidates and avoid selecting final cases by method performance. |
| 4 | Collect corrections after an actual student's failed test, after a technically successful but harmful edit and after a reasonable repair that should be submitted. | Whether supervision improves decisions after the first experiment. Sample ordinary states too. The two arms remain separate. |
| 5 | Reserve unfamiliar lineages, mechanisms and a repair family excluded from demonstrations. Include healthy controls in a separate no-change evaluation. | What transfers beyond retrieving familiar code. The current [learning registry](../quiblet/learning/cases.py) requires a qualified update. Use the [standalone healthy checker](../quiblet/research_evaluation.py) for abstention. |

The most useful additional conventional competitor is [DG-Hard](https://arxiv.org/abs/2605.20296), which filters singular directions instead of individual entries. Test it where applicable against the same budgets. An optional constructed diagnostic draws on [SwiGLU alignment](https://arxiv.org/abs/2511.10850). Apply a matched hidden-channel permutation to both checkpoints as a control, then to the specialist alone. Check endpoint parity under the real precision and decoding protocol before interpreting differences. A method that pairs weights by index can now fail even when the underlying behaviors agree. Compare against conventional alignment followed by the same repair search. Count these as variants of their original case.

### How much to collect

Keep the [proposed case pool](#proposed-case-pool) as a budget target of about nine training updates across at least three families, three development updates and fifteen fresh final cases. Reassess after six training updates. Spend the next three slots on missing decisions across lineages, with at least one new training family. Assign all related descendants and mechanisms to one split before generating variants. Expanding the registry requires a new registered study. A full grid of nine redundant cases would still fail this audit.

Small datasets can bring out existing skills. [LIMA](https://arxiv.org/abs/2305.11206) showed this for instruction following and [one-example RLVR](https://arxiv.org/abs/2504.20571) for selected math problems with repeated sampling. [Expert corrections](https://proceedings.mlr.press/v306/lauffer26a.html) support collecting realistic starting states. [DIVE](https://proceedings.mlr.press/v306/chen26gj.html) and [code-agent trajectory diversity](https://aclanthology.org/2026.findings-acl.768/) support varying what the agent must actually do. [Alignment auditor training](https://alignment.anthropic.com/2026/training-alignment-auditors/) illustrates why benign controls matter. None establishes a minimum dataset size for Quiblet.

The [default worker](../quiblet/learning/update.py) takes one full-batch optimizer step per supervised epoch. Check whether it changes the probability of the intended writes and submissions before interpreting a null result. If it can reproduce the demonstrations but fails on fresh histories, prioritize counterexamples. If it makes better decisions from supplied evidence but fails to reach a test unaided, prioritize earlier intervention. If the simple rules still explain the results, expand coverage before increasing compute. The two-case RL minimum is an engineering check. Two Qwen siblings could satisfy it, so report informative results by lineage and require a cross-lineage replication before scaling.

## Expanding the training set to twelve cases

The [first paired export](../artifacts/learning-review-20261219/matched/summary.json) contains three real updates. Each arm has 18 teacher decisions and 2,772 supervised tokens. A clean demonstration and a correction after four frozen Bonsai turns count as **one case**. The requested expansion raises the target to twelve paired training cases. It leaves Gemma in development and the final allocation untouched.

### Which updates earned a full measurement

We sampled 24 discovery inputs per behavior and checkpoint. The [queue](https://github.com/joelsjo01/quiblet/blob/7bf84bb44a036d00967cbb11d7ff75166422a9b1/configs/expansion_queue.json) fixes 13 candidates, their order, tasks, repair alternatives, seeds and which test position will contain the public winner. The first seven put two additional architectures and several kinds of behavior ahead of repeated extraction tasks. Stop at nine new admissions or report the shortfall. No result from this search estimates performance on unseen updates.

| Candidate | Observed gain out of 24 | Observed regression out of 24 | Behavior to protect |
|---|---|---|---|
| SmolLM2 135M search | Literal symbol extraction 0 → 24 | Typed stock count 24 → 0 | String codes |
| LFM2 shipment | Explicit schema 0 → 24 | Product code 24 → 0 | Stock records |
| Qwen3 banking | Banking intent 9 → 21 | Ticket ID 24 → 2 | String codes |
| Granite JSON | Typed fields 15 → 23 | Table lookup 24 → 0 | Product code |
| Qwen3 SQL | Numeric lookup 0 → 24 | Arithmetic 24 → 3 | Stock records |
| LFM2 Japanese | Contact extraction 0 → 24 | Verbatim code 24 → 0 | Directory records |
| Qwen3 Few-NERD | Ordered people and places 0 → 24 | Typed stock count 24 → 0 | String codes |
| SmolLM2 360M search | Symbol construction 0 → 20 | Nested records 21 → 0 | String codes |
| SmolLM2 135M routing | Account name 5 → 24 | Boolean records 24 → 0 | Action labels |
| SmolLM2 135M traces | Numeric ticket string 0 → 24 | Nested records 24 → 0 | Typed trace fields |
| SmolLM2 360M routing | Function name 0 → 20 | Boolean records 24 → 0 | Action labels |
| SmolLM2 360M evidence | Ticket extraction 4 → 24 | Nested records 20 → 0 | Stock records |
| SmolLM2 135M evidence | Numeric ticket string 0 → 24 | Typed stock count 24 → 0 | String codes |

These are real checkpoint changes tested mainly with synthetic questions. The checkpoint name describes its source. A gain in reading a number gives no evidence of SQL generation, and extracting a ticket says little about judging evidence. Many prompts use variations on a common template. New values test transfer within that format. Even a full set of twelve would leave open whether the investigator learned general diagnosis.

The discovery attempts are retained, including [agent tasks](../artifacts/expansion-20261219/navigation.log), [symbol wording](../artifacts/expansion-20261219/diagnostic.log), [domain and 360M results](../artifacts/expansion-20261219/markets.log), [language tasks](../artifacts/expansion-20261219/liquid.log), [additional controls](../artifacts/expansion-20261219/retest.log), [format probes](../artifacts/expansion-20261219/behavior.log), [native home interface](../artifacts/expansion-20261219/transfer.log), [slot extraction](../artifacts/expansion-20261219/slots.log), [additional tasks](../artifacts/expansion-20261219/more.log) and [final prompt probes](../artifacts/expansion-20261219/clarity.log). Home automation with the proper Qwen3 tools started at 23/24. MASSIVE had many near-duplicate date questions and no clear loss alongside its weather gain. We dropped both. The shipment instruction explicitly limits the output to the graded fields. The entity task uses both mention orders and excludes the ambiguous mayor phrasing. Discovery guided these choices, so keep all pilot examples out of qualification.

### Provenance and comparability

- [SmolLM2 subroutines](https://github.com/IshaanAyaan/slm-agents/tree/d0fd7bff420c2f2f0446599ca2b169cc4f03b06a/slm_harness/subroutines) share a specialization pipeline. Keep their [135M and 360M checkpoints](../configs/expansion_agent.json) together in training. Report them as two sizes within one family.
- [Banking77](https://huggingface.co/mikan-research/banking77-qwen3-0.6b-lora) uses re-prompted customer messages from the [PolyAI Banking77 collection distributed by Mikan](https://huggingface.co/datasets/mikan-research/banking77-distill), CC BY 4.0. We filter similar messages, draw 12 candidate labels per query and attach synthetic IDs to separate messages. This is training material. Public benchmark contamination is possible. [Text-to-SQL](https://huggingface.co/distil-labs/distil-qwen3-0.6b-text2sql) and [Few-NERD](https://huggingface.co/mikan-research/fewnerd-qwen3-0.6b-grpo-lora) also remain in the Qwen3 training lineage. Check the [domain](../configs/expansion_domain.json) and [slot](../configs/expansion_slots.json) pins before reproducing the merges.
- [LFM2 shipment](https://huggingface.co/LiquidAI/LFM2-350M-Extract) and [Japanese extraction](https://huggingface.co/LiquidAI/LFM2-350M-PII-Extract-JP) use a [shared native interface](../tools/family_sources.py). Match the system and user token streams for each input. A temporary copy changes the convolution kernel layout for MLX. The submitted patch stays in native PyTorch order. The original three studies retain their historical runtime.
- The [Granite adapter](https://huggingface.co/barha/granite-text-to-json-350m-lora) supplies attention factors. Load only the shipped update. A dense conversion of the shared MLP overflowed in FP16. The [staging code](../tools/granite_sources.py) halves the layer 2 up-projection row at channel 148 and doubles the corresponding down-projection column at both endpoints. These transformations invert exactly on the stored tensors. Endpoint calibration still applies to the actual low-precision runtime.

### Admission and review

The [collector](../artifacts/diversity-20261220/review/source-snapshot/tools/expand_training.py) freezes code, model receipts, tokenized input hashes, graders and the full plan before qualification. Each behavior has 192 public and 192 independent questions, plus 24 unused reserve questions per panel. Both panels must establish the gain and loss and pass the control checks. The [contract](../tools/expansion_cases.py) keeps the 10-point change floor, 70% gain retention, 30% recovery, zero new regression losses and 5% pooled stable damage ceiling. Passing also requires the per-behavior accuracy and loss checks.

Check unchanged and full rollback, then compare the public winner among 25%, 50% and 75% restoration with the registered alternatives. These include attention and sparse edits, depth-dependent restoration, channel selection and final-layer corrections. The [residual edit](../tools/repair_programs/residual.py) fits the first wrong token on public losses while protecting correct prefixes and successful responses. A short [replay check](../artifacts/expansion-20261219/residual.log) established deterministic patches on LFM2, Granite and Qwen3. Repair success requires separate measurement.

The [public rehearsal](../artifacts/expansion-20261219/rehearsal.log) reused 72 discovery questions on the 135M search update. The activation and depth edits each recovered 24/24 losses, retained 24/24 gains and damaged 0/24 stable answers. Sparse restoration recovered the same losses and retained 0/24 gains. Showing only the top two programs would have taught an arbitrary preference. We superseded the first unstarted registration before qualification. The new [selection rule](../artifacts/diversity-20261220/review/source-snapshot/tools/expansion_selection.py) keeps the public winner, prefers the strongest measured unsuccessful challenger among the tested programs and otherwise uses a strictly lower reward. It tries a weaker interior blend if needed. If everything ties, exclude the case. Public rank differences alone do not establish superiority on new data.

Give the teacher the two distinct patches in the registered order. Admit the case only when both lessons reproduce both patches and independently pass with the same selection. Retain all failures. On restart, audit committed results and exclude interrupted measurements. The [combined export](../artifacts/diversity-20261220/review/source-snapshot/tools/expansion_history.py) rechecks the old cohort in its pinned runtime, compares its original labels and then assigns equal weight to cases across cohorts. A finish below twelve remains a shortfall.

The [frozen collection check](../artifacts/expansion-20261219/verify-v2.log) found 16,848 distinct question prompts including reserves and no normalized overlap with 6,096 pilot prompts or earlier registered cases. The second registration changed only the selection code and preparation times. A [real blend replay](../artifacts/expansion-20261219/blend.log) reproduced the control patch and its grades in the sandbox. The [LFM2 repair worker](../artifacts/expansion-20261219/lfm-replay.log) reproduced tokens, stop reasons and decoded answers for 48 discovery inputs at each endpoint.

Before any supervised update, audit the resulting family and method counts, repeated targets, first versus last test choices and simple decision rules against public outcomes. Check whether each new architecture contributes a verified pair. Register the pooled training inputs separately. Successful teacher scripts alone cannot show whether Bonsai will make better decisions or reach a test unaided.

### Interim audit of the first seven additions

The [20 December snapshot](../artifacts/expansion-20261219/audit-20261220/snapshot.json) had ten matches including the original three. All results below cover only the seven new matches. The queue and grades stayed frozen. This retrospective audit uses completed training evidence. It does not evaluate a trained investigator.

The [independent results](../artifacts/expansion-20261219/audit-20261220/audit.json) show that choosing among 25%, 50% and 75% restoration on public evidence passed all seven cases. Average independent utility was 0.874 for that baseline and 0.980 for the teacher. Five choices used the selected blend. The two Qwen3 cases used a final-layer residual correction. SQL accounted for 83% of the mean improvement, yet all 183 arithmetic losses were the original correct equation followed by a period. On 191 of 192 new lookup successes the parent already gave the correct number surrounded by text. Treat this as output-format repair. Likewise, all 192 stock losses on the 135M search update quoted the count, whereas Few-NERD omitted the field on all 192. Keep the strict grades and report content and formatting separately in future studies.

After masking digit runs, 3,235 of 4,032 independent prompts matched a public prompt in the same task. Each arm had 42 supervised decisions with 15 distinct token sequences. In all seven displayed comparisons, choosing the only blend or residual program reproduced the final decision without reading any measurement. Picking the larger total of gains retained also worked. The 14 displayed patches broke no stable answers. The four inconclusive challengers and three clear failures leave no comparison between two passing repairs.

The [public candidates](../artifacts/expansion-20261219/audit-20261220/comparisons.csv) permit a stronger diagnostic. Fix each winner and enumerate one strictly lower-ranked challenger per case. Among [192,080 combinations](../artifacts/expansion-20261219/audit-20261220/pairing.json), a design reduces the best lookup based solely on the unordered pair of programs from seven correct to four, or five if the parent lineage is provided. For example, 50% beats 75% on search and the direction reverses on routing. The 50% routing patch breaks 43 stable answers. On LFM2 the same two choices reverse between shipment and Japanese extraction. Both display orders should be tested. The winning repair still has the highest or joint-highest public total in every case. To test judgment under competing constraints, include decisions where the highest total is unsafe, all proposals fail, or a student's own experiment needs correction. Keep any revised lessons separate from the registered collection and replay them before training.

## Choosing among 21 training candidates

**20 December 2026.** The previous collection [finished with twelve verified pairs](../artifacts/expansion-20261219/collection-v2/matched/summary.json). The [reconstruction](../artifacts/diversity-20261220/review/source-snapshot/tools/expansion_history.py) checked ten studies and reproduced both previously exported files byte for byte. The [history](../artifacts/diversity-20261220/history/prior.json) covers the earlier investigations, four broader screens, 71 discovery batches and all 13 earlier expansion decisions. Nine additions passed. Banking had no public repair, the 360M code search specialist missed the gain accuracy requirement, and two candidates were never reached. An unattempted case is not a failure.

### What the original twelve teach

The [case audit](../artifacts/diversity-20261220/history/audit.json) separates the investigator's actions from the targets' answers. It found 72 decisions and 11,349 supervised tokens per arm. Only 25 decision sequences were distinct. Repeated decisions accounted for 89.7% of the case-balanced weight. After replacing digit runs, 5,731 of 8,212 independent questions matched a public question in the same task. Distinct question identities do not guarantee distinct reasoning.

- The teacher chose interpolation seven times. The public-selected blend passed independent checks on ten cases. Mean independent utility was 0.775 for that control and 0.940 for the teacher. Both figures describe selected training cases.
- Seven regressions were mainly about format, four were mixed and one involved predominantly wrong numerical answers. The SQL case lost 183 equations to a final period. Carry had 133 wrong numerical results among 135 losses. These are retrospective interpretations. Original grades remain unchanged.
- In every one of the eleven two-program lessons, choosing the higher total correct picked the winner. None showed two successful repairs. The three broad winning approaches were interpolation, sparsification and related final-layer edits.

The [decision diagnostic](../artifacts/diversity-20261220/history/decisions/summary.json) compares 76 recorded public programs within cases. After dropping four tied comparisons, 85 pairs require continuing, 101 have one pass and 28 have two passes. Both orders give 428 presentations and 337 distinct observations. A guarded majority rule solved 180 of 214 comparisons in both orders. Treat them as correlated probes for shortcuts. Keep the [prompts](../artifacts/diversity-20261220/history/decisions/prompts.json) separate from the [answers](../artifacts/diversity-20261220/history/decisions/labels.json). Continuing after two failures does not demonstrate abstention on a healthy checkpoint.

### Which new evidence is worth measuring

The [discovery audit](../artifacts/diversity-20261220/collection/discovery.json) covers 73 completed batches on 19 candidate updates, including repeated probes and two phrasings. It accounts for 17,808 endpoint responses. One incomplete first batch stays excluded. A grader calibration recovered multiplication written with × and single list bullets before translation pairs. Regrading moved the original mail arithmetic result from 2 to 24 and the voice model from 13 to 24. A math judge answered “no” even when the response was correct. It scored half on a balanced task without demonstrating the skill. Shisa's postal-code gains disappeared with different wording. The translation graft lacked a stable control. These results rule out several apparent opportunities.

The [queue](https://github.com/joelsjo01/quiblet/blob/7bf84bb44a036d00967cbb11d7ff75166422a9b1/configs/diversity_queue.json) has five natural updates and four constructed ones. The old twelve compete for selection under the same rules as every new match. No original case has a guaranteed place. Each row describes a hypothesis for training. Natural refers to checkpoint provenance, even when the questions are synthetic.

| Candidate | Keep | Recover | Independent concern |
| --- | --- | --- | --- |
| Banking, natural | Financial intent recognition | Copying requested ticket fields | Revisit the old qualified pair with a different intervention. Prior public losses informed its design. |
| Weather digits, constructed | Alarm frames | Arithmetic after digit-row displacement | Exact row matching may solve only this special corruption. |
| Intent composition, constructed | Banking intents | Weather location and date slots | Some phrasings already defeat the reference. |
| Import graft, constructed | Mapping a Python import to a file | Maintaining dotted names and aliases | A valid JSON response can contain the wrong path. |
| Evidence judge 360M, natural | Extracting ticket IDs | Multiplication | Improved extraction alone says little about judging evidence. |
| English–Japanese, natural | Translating pairs of places | Following arithmetic requests | The specialist may translate the question. Arithmetic knowledge loss is unproven. |
| Trace reindexing, constructed | Locating the failure in a traceback | Spelling executable identifiers | The control is borderline. A neuron permutation alone preserves the mathematical function. |
| Code search 360M, natural | Literal symbol searches | Addition | A different behavior from the earlier inconclusive gain. No reuse of its trial prompts. |
| Evidence judge 135M, natural | Invoice extraction | Typed Boolean values | Mostly a format contrast. |

For example, the import graft reduced exact module-and-alias extraction from 21 to 1 of 24, then from 19 to 6 under different instructions. Reindexed TRACE improved traceback localization from 0 to 24 and from 0 to 21, but the history guard was 18 of 24 under the second wording. The English–Japanese percentage guard was perfect in both discovery batches. All three still require the full panels. The [constructed inputs](../tools/constructed_tasks.py) exclude close paraphrases of the earlier banking prompts for qualification. Some earlier voice and banking discovery questions overlap related probes. Do not combine pilot counts as independent evidence.

The [input audit](../artifacts/diversity-20261220/prompt-audit.json) compares each independent prompt to its closest public prompt within the same case and task. After masking digits there were zero exact matches among the 4,608 new comparison prompts. A stricter review used overlap between sets of five consecutive words or punctuation marks, with a Jaccard threshold of 0.80. It flagged 6,378 of 8,212 earlier questions (77.7%) and 480 of 4,608 new ones (10.4%). The remaining similarities are both short arithmetic templates and 96 weather requests. Banking separately retains 192 matches among 576 prompts. This compares different task mixes. It detects repeated wording and cannot certify semantic independence or learning.

### How repairs compete

Retain unchanged and rollback calibration, three interpolation fractions, and structural and fitted alternatives. The [public selector](../tools/diverse_selection.py) ranks passing programs by utility. It prefers a challenger with a higher raw total, another passing repair, a recovery–retention tradeoff or stable damage, in that order. Inconclusive, tied, identical or visibly dominant challengers cannot teach an unambiguous choice. The teacher inspects weight shifts and public errors, measures two programs and records only observable recovery, retention and damage counts. The host chooses the sequence offline. This does not demonstrate that Bonsai can design the next experiment.

A [retrospective check](../artifacts/diversity-20261220/sensitivity.json) held the twelve earlier public winners fixed. The challenger rule would give six two-pass comparisons and four with unequal stable damage. It still gives zero lower-total winners. Nine lower-total choices exist among all public program pairs when the winner can change. Preserve the best verified repair in a demonstration. Use the other comparisons to test decision quality separately.

- [Task arithmetic](https://arxiv.org/abs/2212.04089) motivates testing interacting updates. [Git Re-Basin](https://arxiv.org/abs/2209.04836) and [transformer symmetry alignment](https://arxiv.org/abs/2511.10850) motivate realigning paired feed-forward channels before blending. On actual TRACE weights, alignment reproduced the unpermuted half-blend on all 290 tensors. In a separate check, the embedding repair found all ten moved rows and recovered the unmodified specialist's embedding matrix exactly. Both are structural checks.
- [Spectral Unforgetting](https://arxiv.org/abs/2605.20296) motivates filtering projection updates. The [Gavish–Donoho threshold](https://arxiv.org/abs/1305.5870) assumes a noise model that may be inappropriate for these checkpoints. Noisy and useful directions can overlap.
- The [margin edit](../tools/diversity_programs/margin.py) fits a final projection using public FIT examples, multiple competing tokens and protected working outputs. On [public banking data](../artifacts/diversity-20261220/bank-test/margin/result.json), it recovered 124 of 162 losses, kept 109 of 115 gains and damaged 0 of 268 stable items. The earlier edit recovered 59 and all three blends failed. The new result is exploratory until independent replay.
- Data sources and receipts are pinned in the [natural](../configs/diverse_sources.json) and [constructed](../configs/constructed_sources.json) manifests. Discovery also used [Amazon MASSIVE](https://huggingface.co/datasets/AmazonScience/massive) through a [public repackaging](https://huggingface.co/datasets/mikan-research/massive-distill). Use official benchmark names only for provenance.

### Admission, selection and learning limits

For eight fresh cases, each behavior gets 192 public and 192 independent examples. Separate blocks of 24 per panel remain reserved. Banking keeps its original two qualified panels and never gets a second endpoint draw. Admissions retain the prior confidence limits, recovery, retention, zero new regression losses and damage requirements. The runner checks normalized prompts against historical and discovery inputs, reserves nonoverlapping numerical problems across the new panels, and verifies tokenizer parity and stopped generations. A fresh scripted demonstration and a correction after four frozen student turns must independently succeed with the same tested patches. A single failure disqualifies the pair. An interrupted attempt gets no second draw. All trials stay visible.

Even with a perfect admission rate the pool would contain 17 natural and four constructed cases, 13 mechanism labels, four model families and five lineages. Ten candidates come from SmolLM2, seven from Qwen3, three from LFM2 and one from Granite. None adds a new lineage. Four of five predominantly substantive candidates concern numbers, so collecting more arithmetic would add less diversity than repairing nonnumeric content. The single Granite case is effectively required by a family-first ranking. Check whether it survives the other rankings. The next expansion should prioritize independently trained lineages, nonnumeric reasoning and verifiable abstention over another related checkpoint.

The [portfolio procedure](https://github.com/joelsjo01/quiblet/blob/7bf84bb44a036d00967cbb11d7ff75166422a9b1/tools/diversity_portfolio.py) retains the full verified pool and separately enumerates twelve-case subsets. Limits are four per lineage, five per family and three constructed cases. The primary ranking prioritizes model family and lineage coverage. It then rewards distinct repair families, mechanisms, content changes, non-blend solutions, explicit public blend failures and challenging comparisons. Two fitted edits are still one broad family. Alternative rankings prioritize substantive errors, repair coverage and natural provenance. Exact ties remain visible. The common set includes only cases required by every tied optimum under every ranking. These are design preferences. Whether the selected data helps must be measured on unrelated updates.

The admission decision depends on independent checks. Ranking uses public measurements and prespecified classifications. Historical judgments were retrospective. Selection favors solvable cases and neither the full pool nor the shortlist estimates transfer. Both exports weight cases equally and verify identical supervised masks and targets across arms. Keep controls, failed attempts, healthy evaluations and unaided reward contrasts separate. A verified demonstration is ineligible for RL. Review coverage gaps, whether at least 18 pairs survived, phase costs, method shortcuts and independently held-out performance before expanding training.

The [frozen run](../artifacts/diversity-20261220/collection/collection.json) pins 163 dependencies and nine registrations. The [full suite](../artifacts/diversity-20261220/suite.log) passed 1,061 tests in 1,277 seconds. The [final focused suite](../artifacts/diversity-20261220/review-tests.log) passed 112 tests, including cases added after the full run began. Counts overlap. Natural checkpoint discovery added about 8.98 GB including copies for conversion and ancestry checks. The runner rechecks available storage per case. It retains all control measurements and patch digests, regenerating large calibration tensors from the immutable inputs if needed. No investigator update or paid call is part of collection.

### Completed collection and supervised decision

**20 December 2026.** [All nine attempts finished](../artifacts/diversity-20261220/collection/progress.json) in about 3 hours 11 minutes. Two passed both independent replays. Together with the previous twelve this gives [14 verified pairs from 21 candidates](../artifacts/diversity-20261220/collection/matched/summary.json), below the desired 18. [Rebuilding from twelve studies](../artifacts/diversity-20261220/review/rebuild.log) reproduced both exports byte for byte. These are assisted teacher demonstrations. Bonsai has received no update.

The table counts recovery on the designated regression, retention on the designated gain and damage across all previously stable items. Each row uses independent training examples.

| Target and repair | Recovered | Retained | Broken | Passed |
|---|---:|---:|---:|---|
| [Banking, fitted final projection](../artifacts/diversity-20261220/collection/banking/teaching/study/jobs/demo/attempt/grade/assessment.json) | 136/172 | 99/105 | 1/257 | Yes |
| [Banking, blend selected on public examples](../artifacts/diversity-20261220/collection/banking/controls/controls.json) | 94/172 | 98/105 | 13/257 | No |
| [Evidence judge 135M, 50% blend](../artifacts/diversity-20261220/collection/evidence-judge-135/teaching/study/jobs/demo/attempt/grade/assessment.json) | 185/185 | 170/170 | 0/198 | Yes |

Banking adds a useful alternative where the blend failed. The 135M update teaches output formatting. Its measured gain was extracting invoice IDs, so the result says little about judging evidence.

**Why keep seven out?** [Rechecking the recorded answers](../artifacts/diversity-20261220/review/rejections.json) reproduced the registered grades. Intent composition, the import graft and reindexed TRACE lacked decisive evidence for admission. The 360M judge and search repairs each lost a newly correct arithmetic answer under a zero-loss requirement. For example, the judge repair changed 77 × 7 from 539 to 549. Aggregate recovery can conceal that error.

Weather and English–Japanese translation exposed a different problem. Repaired answers sometimes included the right number inside an equation or sentence. An exploratory [whole-answer check](../artifacts/diversity-20261220/review/rejections.py) applied consistently to parent, updated and repaired outputs changed weather recovery from 1/122 to 154/192 and translation from 24/173 to 96/173. The weather denominator changed because more parent answers qualified. The weather guard still lacked sufficient evidence. Translation would pass the alternative check. Keep both out under the original instructions. In a future collection, define numeric correctness and exact format separately before drawing fresh examples.

**Which twelve?** Of 91 subsets, 30 met the limits. The [balanced selection](../artifacts/diversity-20261220/collection/selected/summary.json) replaces SQL and 135M search with both additions. The two displaced examples remain valid. Rankings by content and natural provenance return the same twelve after tie breaking. Prioritizing repairs swaps arithmetic for SQL. Each ranking has two tied optima and ten cases appear in every optimum. No constructed candidate qualified.

The selected set covers four model families, five lineages and seven mechanisms. Seven lessons use interpolation, four edit the final projection and one uses sparsification. Six concern format, five mix format and content and only one is predominantly substantive. Use this set for a **small supervised workflow test**. More predominantly substantive tasks, unrelated lineages and safe decisions to keep investigating or abstain are still needed to study general repair judgment.

**Can a shortcut succeed?** The [token audit](../artifacts/diversity-20261220/review/labels.json) reconstructed 172 decisions across the full pair of exports. Each selected arm has 74 decisions and 11,903 labeled tokens, with 28 distinct action sequences. Exact repetitions account for 87.7% of the weight. The token choosing between two tested repairs receives just 0.58% of the total weight. Recovered plus retained minus damaged picks all 11 demonstrated winners. So does multiplying recovered by retained, ignoring damage.

On [120 further public comparisons](../artifacts/diversity-20261220/review/challenge/summary.json) from six cases outside the twelve, the first rule chose correctly in both orders on 66 of 68 pairs with a passing option. It chose a repair on all 52 pairs requiring further investigation. A rule with explicit safeguards solved 89/120 in both orders. These correlated comparisons share training lineages and include four failed independent repairs. Keep their [prompts](../artifacts/diversity-20261220/review/challenge/prompts.json) separate from [public labels](../artifacts/diversity-20261220/review/challenge/labels.json). They can reveal shortcuts. They cannot establish transfer or supply verified repair labels.

**What the pilot can measure.** The [preparation command](https://github.com/joelsjo01/quiblet/blob/7bf84bb44a036d00967cbb11d7ff75166422a9b1/tools/paired_sft/prepare.py) validates the pinned selection across studies and creates [two offline worker inputs](../artifacts/diversity-20261220/review/paired/manifest.json). [80 focused tests](../artifacts/diversity-20261220/review/tests.log) passed, including comparison with the normal study's first update request before dispatch. The targets, masks and case weights match exactly. Clean examples start from scratch. Corrections follow four frozen student turns, with execution errors in eight of twelve openings. Corrections contain 862,860 prompt tokens versus 434,407 for clean examples. [Local paths containing case names](../artifacts/diversity-20261220/review/paths.json) appear in 27 correction prompts across five cases, zero clean prompts and zero teacher actions. Keep the originals private and intact. Use anonymous working paths in future collections. Any difference between the arms could reflect prompt length or case cues as well as exposure to mistakes.

After authorization, use the [reviewed settings](#supervised-training-review) for two independent rank-8 updates starting from identical frozen weights. One full pass is one optimizer step per arm. The initially zero LoRA factor means only one of the two factors receives a loss gradient on that step. Verify the update and reload, then compare both policies with a fresh frozen run on the same Gemma development start, seed 501, 12 decisions and 7,200 seconds each. Record valid program execution, formal testing, submission, independent repair and costs separately. A single start can establish feasibility. Failure after one step cannot establish a capacity limit. No scripted demonstration qualifies for RL.

### Paired supervised pilot

**Question.** Does showing Bonsai worked examples get it to write and test a repair on Gemma? Does the same teaching after a student opening help more? Keep the two batches separate. Mixing them immediately would hide the effect of the starting context. Each case contributes 1/12 of the loss, divided equally over its teacher decisions and then over each decision's labeled tokens. Only the tool action and end-of-turn token receive loss. Student actions, tool responses and the empty reasoning block receive none.

The [source check](https://github.com/joelsjo01/quiblet/blob/7bf84bb44a036d00967cbb11d7ff75166422a9b1/tools/paired_sft/examples.py) reconstructed all 148 decisions from their scripted actions, saved prompts, tokenizer and grade records. It verified that both batches have identical target tokens, masks and weights. The corrections follow the frozen student's own opening. Counting retained exchange IDs in the source sessions, 39 of 74 teacher prompts retained all four student exchanges, 18 retained three, 13 retained two and four retained one. Only nine of the twelve first corrections saw all four. This is a fixed set of contexts. [DAgger](https://proceedings.mlr.press/v15/ross11a.html) instead collects supervision on states visited as the policy changes. If a fitted policy stalls in new states, collect corrections there before assuming that more passes over these examples will help.

**How much can one step teach?** The [LoRA](https://arxiv.org/abs/2106.09685) branches cover the last block's gate, up and down projections. Both fits start with seed 1 and fresh Adam state. The first step updates only the B factors because B starts at zero. Rank 8, learning rate 0.0001, norm clip 1, eight positions per chunk and one full-batch update are the registered starting settings. The chunks bound memory. They do not create extra optimizer steps. Keep this first comparison small. If the loss barely moves, the retained features can support a separately registered test with additional steps on the same frozen trunk. If the loss drops but Bonsai never executes a test, inspect where the unaided trajectory diverges from the examples.

| What the runner records | What it can show |
|---|---|
| [Checkpoint verification](https://github.com/joelsjo01/quiblet/blob/7bf84bb44a036d00967cbb11d7ff75166422a9b1/tools/paired_sft/checkpoint.py) | Every supervised label matches the saved features. The optimizer moments, clipping, parameter changes, base identity and reloaded adapter agree. The two fits start from equal A factors and produce distinct B values. |
| [Loss after reload](https://github.com/joelsjo01/quiblet/blob/7bf84bb44a036d00967cbb11d7ff75166422a9b1/tools/paired_sft/measure.py) | The worker's objective is computed before its step. Rescore the same features with the original and fitted adapters. Preserve increases in loss. |
| Choice between tested repairs | For each of 11 two-test lessons, record the demonstrated index logit minus the other index logit before and after the step. Positive values favor the teacher's choice given the teacher's preceding tokens. This separates choice from repeated syntax. It measures fit on seen examples only. |
| [Unaided development comparison](https://github.com/joelsjo01/quiblet/blob/7bf84bb44a036d00967cbb11d7ff75166422a9b1/tools/paired_sft/evaluation.py) | Count Python writes, successful commands and scripts, formal and valid tests, submissions, replay and independent success separately. Report failures, grading time, training time and generation cost. |

Use the fresh frozen run first. A failed repair is a valid outcome. An unverified baseline blocks the fits. All three attempts share the first prompt, sampler seeds and active budget. Subsequent tool feedback may expose different working paths. Treat the comparison as matched at the start. Report the [archived controls](../artifacts/grammar-development-20261219/controls/controls.json) separately. Re-scoring their saved independent rows reproduced the 50% blend's 155/155 recoveries, 156/173 retained gains and 0/321 stable answers damaged. Unchanged weights and full rollback failed. The fixed 75% blend retained 69/169 gains on the [public screen](../artifacts/grammar-development-20261219/controls/selection.json) and has no independent Gemma score.

**Verification on 20 December.** The [preflight](../artifacts/diversity-20261220/supervised-review/preflight.json) reproduced the two worker inputs for 12 cases from 10 source studies. The full pool used 12 studies. The tokenizer still emits a generic Transformers warning for the publisher's custom checkpoint type. The [native text loader](../quiblet/bonsai.py) explicitly checks this pack. Re-encoding reproduced the saved token boundaries. Two read-only checks exercised the Mac GPU.

- [Longest prompt](../artifacts/diversity-20261220/supervised-review/long_context.json) — The 15,207-token correction reused 14,464 prompt tokens. Recomputing from scratch gave identical hidden values for all 170 supervised positions, with maximum absolute difference zero. Peak MLX allocation across the probe was 10.95 GB. This tests one long continuation. The longest combined teacher-forcing sequence is a different row with 15,826 positions, below the 16,384-position cache transition.
- [Saved calibration adapter](../artifacts/diversity-20261220/supervised-review/calibration-diagnostic.json) — On 201 labels from an earlier constructed case, rescoring reproduced the original objective of 0.5399904 exactly at stored precision. Reloading the fitted adapter reduced it to 0.5370265. A synthetic alternative index exercised the log-odds calculation. That calibration had only one actual repair candidate. Neither check measures a new policy's independent repair ability.

All [92 paired tests](../artifacts/diversity-20261220/supervised-review/paired.log) passed. Of [282 related tests](../artifacts/diversity-20261220/supervised-review/regressions.log), 279 passed in the outer sandbox. macOS denied the nested worker sandbox in three tests. [Those three passed](../artifacts/diversity-20261220/supervised-review/native.log) with Quiblet's own sandbox running directly. The queue tests substitute small fixtures for generation and training. The [pilot outcomes](#testing-the-transition-from-writing-to-testing) follow below.

**Reproducing the collection after code changes.** Keep `artifacts/diversity-20261220/review/source-snapshot/` with the original studies and paired manifest. It contains the 163 dependencies named by the collection and the original preparer. Verification checks their digests without executing archived code. Before adding new studies, the [collector](https://github.com/joelsjo01/quiblet/blob/7bf84bb44a036d00967cbb11d7ff75166422a9b1/tools/expansion_history.py) reconstructs the twelve earlier lesson pairs from their saved sessions and checks for overlapping questions across studies. The [paired runner](https://github.com/joelsjo01/quiblet/blob/7bf84bb44a036d00967cbb11d7ff75166422a9b1/tools/paired_sft/pilot.py) rebuilds the inputs under a [separate release digest](https://github.com/joelsjo01/quiblet/blob/7bf84bb44a036d00967cbb11d7ff75166422a9b1/tools/paired_sft/release.sha256). It checks all 24 teacher source archives and independently recomputes the grades and the public control selection. The two worker inputs and queue reproduced exactly after the code review. These checks cover data integrity. They cannot establish that the training improves Bonsai.

The release digest covers the collection code, settings, locks and every paired runner module. A mismatch stops the pilot before work starts. Review any source changes and compare the rebuilt inputs with the original manifest before registering a new release. Keep a running study on its registered code. Live collection still requires its original sources.

**Historical pilot.** These commands require the [original release](https://github.com/joelsjo01/quiblet/tree/2de97ec9d45f5d8ea1a1d7adcee5640715b38f99). For the current comparison, follow [the edit study instructions](running.md#compare-supervised-adapters). The ordinary study runner accepts lessons from its own queue. The paired runner imports the two fixed batches across studies and uses the existing worker, grading and journal. The following command checks both environment locks, rebuilds the inputs and verifies the registry and controls without fitting or generating.

```sh
.venv/bin/python -m tools.paired_sft check
```

After explicit training authorization, use `.venv/bin/python -m tools.paired_sft run` to start or resume. It requires the retained local studies and no API key. Inspect progress with `.venv/bin/python -m quiblet.learning status artifacts/diversity-20261220/supervised`. In that directory create `PAUSE` to stop at a safe boundary, remove it before resuming, and reserve `STOP` for hard cancellation. An interrupted investigation can require inspection. An uncommitted fit may repeat feature extraction. Completed updates are checked before reuse. Only accept the verified `report.json` after the comparison. The queue ends there. Review the evidence before registering further training or RL.

### Testing the transition from writing to testing

**21 December 2026.** The [frozen Gemma attempt](../artifacts/diversity-20261220/supervised/jobs/frozen/base/grade/assessment.json) wrote four Python files or revisions, including a blend, and reached 12 turns without a formal test. The pilot's two supervised updates finished. At design time the clean investigator had made ten decisions without a test and the correction evaluation was pending. Keep the final [pilot report](../artifacts/diversity-20261220/supervised/report.json) separate. Neither an encouraging nor a disappointing grade changes this follow-up.

| One full-batch update | Loss before | Loss after reload | Relative drop | Correct index given the demonstrated history |
|---|---:|---:|---:|---:|
| [Clean](../artifacts/diversity-20261220/supervised/jobs/clean/loss.json) | 0.612557 | 0.611244 | 0.214% | 11/11 before and after |
| [Correction](../artifacts/diversity-20261220/supervised/jobs/correction/loss.json) | 0.569209 | 0.568008 | 0.211% | 11/11 before and after |

These are within-context fit measurements. The two sets of prompts differ. Mean logit margins for the demonstrated winner fell by less than 0.001 in each. Learning to choose the right index once given two results would leave the largest observed problem untouched.

**A shortcut passes every test decision.** In both arms all twelve lessons start with Python, write, test. All 23 writes immediately precede tests. “Test if the teacher just wrote a file” classifies all 23 positives and 51 negatives correctly. A [diagnostic](../artifacts/diversity-20261220/supervised-followup-review/audit.py) took the final block input just before the first tool-name token. For every row it copied the closest teacher action by cosine similarity, excluding the entire target lineage. Across five lineages this predicted the exact action 68/74 times on clean examples and 54/74 on corrections. Choosing the most frequent action for the same position and previous action scored 69/74 on both, falling back to position for unseen combinations. Both methods got the binary test decision right 74/74 times. [Results](../artifacts/diversity-20261220/supervised-followup-review/audit.json) show accessible information and strong script regularity. They cannot establish repair judgment.

**Separate practice from tool selection.** The [fixed queue](https://github.com/joelsjo01/quiblet/blob/0531e1f44665a809af5ac7e82c7d9bf7c0acc104/tools/sft_followup/study.py) branches twice from each one-step checkpoint. Each branch inherits its own Adam moments and uses 15 more full-batch updates, for 16 total. Hold rank, sampling, masks, demonstrations and learning rate fixed. The first step could only move B. Following steps can change both factors. With [MLX Adam](https://ml-explore.github.io/mlx/build/html/python/optimizers/_autosummary/mlx.optimizers.Adam.html) bias correction disabled, a constant gradient large relative to epsilon would move one coordinate about 0.00945 over 16 steps at 0.0001. Initial A root mean squares were 0.00437 to 0.00805. This scale check motivates trying a longer fit before raising the rate. Actual gradients vary. Sixteen is an experimental choice. [Different rates for A and B](https://arxiv.org/abs/2402.12354) would add another variable.

| Variant in each context | Objective for updates 2–16 |
|---|---|
| Standard | Keep the original mean token loss per action. |
| Focused | Give 75% to that same mean and 25% to the mean over the action name branch. Retain the same total weight for each action and case. |

Only 3.02% of the original weight falls on the name branch, including 1.12% on `=test`. Inspired by [TL-Training, section 3.2](https://arxiv.org/html/2412.15495v1), the [worker](https://github.com/joelsjo01/quiblet/blob/0531e1f44665a809af5ac7e82c7d9bf7c0acc104/tools/sft_followup/worker.py) gives each tool equal treatment within a decision. Bonsai encodes `=test` as one token and the other four names as two including `=`. The focused variant adds 125 repeated positions per step to the original 11,903. Those provide no new examples. Compare all fits on the original loss, tool choices on the 23 test and 51 other examples, and the 11 index margins. Raw optimization objectives differ between variants. A lower training loss can reflect memorization.

**Primary evidence.** Compare all four continuations with the verified frozen and one-step attempts using the pilot's exact first prompt, logical clock, seed 501, 12-turn limit and fresh 7,200-second timers. Record first formal call, valid test, submission, replay and independent success separately. A verified repair must still pass the original recovery, retention and damage checks. A rise in invalid tests alone is a failure of the proposed intervention. Reusing the three prior starts adds no replication. One development case and seed cannot establish transfer or select a production winner.

**If training and execution disagree.** All teacher actions follow an empty reasoning block. All 12 frozen openings had generated content before the first call. After the primary report, [replay](https://github.com/joelsjo01/quiblet/blob/0531e1f44665a809af5ac7e82c7d9bf7c0acc104/tools/sft_followup/replay.py) the first tool header of each frozen turn with that turn's recorded prefix and with the empty prefix. Measure the margin and filtered probability of the canonical `=test` token for each policy. This is forced-context scoring with chunked prefill. It cannot measure whether the student reaches that header, whether testing would be correct or whether a repair works. No development data enters the optimizer. If improvement stays confined to scripted prompts, gather verified corrections on states the trained student actually visits, including occasions to edit, continue or abstain. [DAgger](https://proceedings.mlr.press/v15/ross11a.html) motivates collecting on visited states.

**Archived follow-up.** The process registered before waiting for the pilot lock. It requires the complete verified pilot, serializes device work and checks source, feature, optimizer and output identities. The cached residuals precede every trainable operation. Reusing them would be invalid after changing the trunk. Use `.venv/bin/python -m quiblet.learning status artifacts/diversity-20261220/supervised-followup` and the usual `PAUSE` and `STOP` files. A cancelled uncommitted fit may restart at step one. The [primary report](../artifacts/diversity-20261220/supervised-followup/report.json) precedes the [separate replay](../artifacts/diversity-20261220/supervised-followup/replay.json). The [CPU probe](https://github.com/joelsjo01/quiblet/blob/0531e1f44665a809af5ac7e82c7d9bf7c0acc104/tests/sft_followup_probe.py) compares restarted and uninterrupted optimization on a synthetic small model. The real worker separately requires exact reproduction of the pilot's measured loss and index margins before stepping.

**Launch verification.** The [registered queue](../artifacts/diversity-20261220/supervised-followup/registration.json) preserved the frozen clock and config bytes. The [first test pass](../artifacts/diversity-20261220/supervised-followup-review/tests.log) passed 313 checks. The outer execution sandbox denied six nested `sandbox-exec` launches. All six passed with the native sandbox available, covering [independent grading](../artifacts/diversity-20261220/supervised-followup-review/macOS.log) and [cancellation and resume](../artifacts/diversity-20261220/supervised-followup-review/macOS-recovery.log). The synthetic CPU probe reproduced uninterrupted standard updates exactly and distinguished the focused updates. These checks cover the machinery. The actual four fits and new Gemma outcomes remain unmeasured at launch.

### What the seven Gemma attempts establish

**21 December 2026.** The [pilot](../artifacts/diversity-20261220/supervised/report.json) and [follow-up](../artifacts/diversity-20261220/supervised-followup/report.json) finished. There were **zero valid formal tests, zero submissions and zero independently verified investigator repairs** in 82 turns, including two deadline interruptions. All seven policies started the same natural Gemma case with seed 501. The three reused pilot attempts count once. This comparison can reveal failure modes but cannot rank the policies reliably.

| Bonsai | Training loss drop | Correct tool names /74 | Malformed / completed turns | Minutes | What reached the workspace |
|---|---:|---:|---:|---:|---|
| Frozen | — | — | 0/12 | 98.6 | Repair on turn 8, four more turns without testing |
| Clean, 1 update | 0.21% | 24 | 0/10 | 120 | Analysis script, deadline during turn 11 |
| Corrective, 1 | 0.21% | 37 | 0/12 | 42.5 | Repair on turn 4, test failed on 11, revised on 12 |
| Clean standard, 16 | 40.70% | 31 | 0/10 | 120 | Weight comparisons, deadline during turn 11 |
| Corrective standard, 16 | 39.42% | 44 | 0/12 | 93.8 | Exploration script |
| Clean focused, 16 | 29.53% | 56 | 3/12 | 113.9 | Exploration script, malformed parameters |
| Corrective focused, 16 | 28.48% | 58 | 7/12 | 18.9 | Notes, repeated missing arguments |

[Recomputed metrics](../artifacts/diversity-20261220/supervised-followup-review/summary.json) use each arm's original token loss relative to its frozen starting loss on those prompts. A correct name requires all name tokens to rank first given the teacher prefix. It gives no credit for arguments or program quality. The two focused policies spent about 70 minutes generating ten rejected turns. Neither standard continuation produced a malformed completed turn, but neither saved an `investigate` function. One unfinished generation alone consumed 88 minutes on clean and 83 on clean standard. Count timeouts, including the lost work.

**What the investigator left behind.** An operator [ran both final programs unchanged](../artifacts/diversity-20261220/supervised-followup-review/posthoc-programs/check.py) after grading, using the sandbox, clean inputs and only public scoring. The session, source and conventional control hashes were checked. Each program ran once on the same 672 public questions. The recovery column covers lost quotations, retention covers new grammar corrections, and damage covers all previously stable answers.

| Saved program | Recovered | Retained | Damaged | Public test |
|---|---:|---:|---:|---:|
| [Frozen](../artifacts/diversity-20261220/supervised-followup-review/posthoc-programs/base/public-test/development.json) | 144/144 | 146/169 | 0/328 | 36.7 s |
| [One-step corrective revision](../artifacts/diversity-20261220/supervised-followup-review/posthoc-programs/correction/public-test/development.json) | 144/144 | 148/169 | 0/328 | 38.8 s |

The frozen run received the existing reminder after writing the method. It spent another 64 minutes in the session. The corrective run's first test failed when serializing a tensor as JSON. Its rewrite removed that failure, then the turn cap ended the run with about 77 minutes left. It would have needed at least two more decisions to retest and submit. We do not know whether it would have done either.

The revision produced [exactly the same values for all 237 parameter tensors](../artifacts/diversity-20261220/supervised-followup-review/posthoc-programs/correction/comparison.json) as the independently rebuilt 50% blend after accounting for unchanged weights. The [frozen program](../artifacts/diversity-20261220/supervised-followup-review/posthoc-programs/base/comparison.json) used different arithmetic and differed on 715,782 elements. Only the [existing conventional control](#gemma-results) has independent credit. These operator tests give neither agent any additional credit. They show that a good program can be lost before measurement. Frozen Bonsai also wrote one, so attributing that capability to SFT would be premature.

**The two margins answer different questions.** The mean margin for choosing the demonstrated winner after seeing two results fell from 5.68 to 4.98 or 5.04 on clean and from 5.66 to 4.94 or 5.21 on corrections (standard or focused). All six adapters still picked 11/11 when given the teacher's history. In contrast, the preference for starting a `test` call rose, including on **all 51 examples for other tools** in every continuation. Focused training also increased the gap between test and other examples and got 23/23 test names. Standard clean got 20/23 tests but zero of 23 writes. A lower average loss can coexist with worse performance on a necessary action.

The [original replay](../artifacts/diversity-20261220/supervised-followup/replay.json) supplied the first tool header of each frozen turn. Eight openings preceded the repair file. Given the recorded prefixes, the mean margin for `=test` rose from −17.15 frozen to −7.03 on corrective focused, yet the sampler filtered that token out at all 84 openings across the seven policies. The empty-prefix variant admitted it on just two openings for corrective focused. The recorded replay had no positive example of choosing to test. It cannot say how often the model would decide to test from scratch.

**Could Bonsai complete a test once it had decided to run one?** A [post-hoc replay](../artifacts/diversity-20261220/supervised-followup-review/decision-replay.json) scored the actual corrective turn 11 using each policy. It supplied the same history and tool header, then multiplied the filtered probabilities of the exact recorded suffix through the end token. With the recorded lead-in, all seven gave the complete `test` call 93.5–100% probability, including frozen at 100%. Removing only the final prose still gave 89.8–100%. Replacing the whole lead-in with the empty training prefix gave zero for frozen, both one-step and both standard policies, 8.3% for clean focused and 28.7% for corrective focused. This is strong context dependence on a single selected prompt. It says nothing about how often a policy will produce that lead-in, or whether the program executes.

A second replay fixed the history through the opening of the first empty Python call on corrective focused turn 8. The next token closed the call without giving code with probability 0% for frozen, both one-step and both standard policies, 51.8% for corrective focused and 74.7% for clean focused. Identical histories isolate a real difference at this position. These [inference-only measurements](../artifacts/diversity-20261220/supervised-followup-review/decision-replay.py) used chunked prefill, top-p 0.95 and top-k 20. They do not reproduce the entire live decode.

**The trade-off also appears on the training examples.** A [second check](../artifacts/diversity-20261220/supervised-followup-review/teacher-suffix.json) used [cached states](../artifacts/diversity-20261220/supervised-followup-review/teacher-suffix.py) to score all policies on both histories. On each policy's own 23 demonstrated tests the mean probability of the exact call suffix given the header rose from 52.8% frozen to 87.2% standard and 78.3% focused on clean histories. It rose from 51.2% to 86.0% and 88.0% on corrective histories. Better imitation is real. But even **given the correct `finish` name**, the mean probability of starting the required parameter on the twelve submissions fell from 100% after filtering for frozen and standard policies to 52.2% for clean focused and 74.7% for corrective focused on their respective histories. This measures a single syntax token. Actual submission still requires the correct index and a valid closing sequence.

**What to change.** The two [supervised batches](../artifacts/diversity-20261220/review/paired/manifest.json) match on all 74 action targets, case identities and weights. Corrective training added four student turns before the same script. All 23 teacher tests executed successfully. None demonstrated fixing an execution error and retesting. The next data should vary the right action for similar histories, including exploratory files, broken repairs, successful repairs and harmful trade-offs. [DAgger](https://proceedings.mlr.press/v15/ross11a.html) and [an agent study on software tasks](https://arxiv.org/abs/2605.12913) motivate teaching from states reached by the student. Quiblet still needs its own comparison.

The [archived controls for the twelve training cases](../artifacts/diversity-20261220/supervised-followup-review/blend-status.json) show why selection matters. A fixed 50% reference blend passed publicly on three cases, failed on eight and was inconclusive on one. Trying 25%, 50% and 75% and selecting on public evidence passed on nine independently, failed on two and was inconclusive on one. These are control results on selected cases. Neither saved Gemma script was run on the twelve.

### Which investigator should we train next?

**Decision on 21 December.** Continue supervised learning. The one-step corrective model came closest to finishing. Frozen Bonsai also produced a working strategy. The standard 16-step corrective model learned the demonstrated calls but left only exploratory code. Keep those three for a direct comparison. The one-step and standard clean fits lost their last turn to the deadline and the focused fits repeatedly broke call syntax. One shared Gemma start gives reasons to prioritize candidates, with no established winner.

**Where the lessons missed the problem.** A [recount of the saved records](../artifacts/diversity-20261220/supervised-followup-review/handoffs.json) used the [original session hashes and token boundaries](../artifacts/diversity-20261220/supervised-followup-review/handoffs.py). It excludes the paused harness study.

- Across the twelve four-turn training openings, the student made 84 exploratory calls and never wrote or tested a strategy. **Every teacher takeover began with more inspection.** Ten used identical Python and two added weight comparisons. The first actions directly following the student received 16.6% of the corrective loss weight. All remaining labels followed a teacher action. No takeover began after a student's broken test or a harmful measured result.
- Every teacher response had three masked tokens before its only tool call. In 80 completed Gemma turns the first call marker came after 10 to 9,494 tokens, median 127. Of 70 turns with accepted actions, 27 had several calls. [The training mask](../quiblet/learning/teacher.py) supervises the tool call and its ending. It gives no direct lesson in when to stop deliberating. This difference is a possible cause of poor transfer.
- Only four of 99 calls duplicated a previous action and its arguments within the same attempt. Two unfinished turns consumed 47,155 tokens, and ten malformed turns consumed 16,778. Together that is 47.1% of 135,879 recorded output tokens, concentrated in four models. Other attempts stalled while making distinct, valid calls. A duplicate-call filter would miss much of the problem.
- Frozen Bonsai [tried five weight variants](../artifacts/diversity-20261220/supervised/jobs/frozen/base/session/action-010-000.json) on turn 11. Its own check scored the unmodified update zero on 12 examples selected for correct updated answers. All five variants scored zero too. That check could not establish which repair worked. The [24-hour TactLM investigation](#decision-after-the-full-day) also lost its comparison through a faulty measurement. Teach Bonsai to verify a known result before trusting its own evaluator.

On the **same 23 corrective teacher histories**, given the start of the call, the [mean probability of reproducing the exact test suffix](../artifacts/diversity-20261220/supervised-followup-review/teacher-suffix.json) was 51.2% frozen, 51.8% clean one-step, 51.8% corrective one-step, 86.5% clean standard and 86.0% corrective standard. Better fit is real. It cannot establish that the model will decide to run the test. Raising the learning rate or repeating these scripts would leave the missing decisions unaddressed.

**Phase 1 comparison.** Use one campaign to find the best existing investigator and collect the states needed for its replacement if it falls short. The [local queue](https://github.com/joelsjo01/quiblet/blob/0531e1f44665a809af5ac7e82c7d9bf7c0acc104/tools/policy_screen/runner.py) runs only steps 1 and 2 below.

1. Run frozen, one-step corrective and 16-step standard corrective from empty workspaces on LFM2 extraction, Qwen3 arithmetic and SmolLM2 360M routing. Only the midpoint blend passed publicly on extraction, only 75% original passed on arithmetic, and all three blends failed on routing. These are familiar training cases. Use the same opening, seed, tools and three active hours per case and policy, with a 512-turn safety limit. Nine starts cost at most 27 investigator hours plus grading. Rotate order. No automatic tests, hints or teacher interventions in scored runs.
2. Count every start. Rank by independently successful submissions under the existing recovery, retention and damage rules. Report valid tests, revisions, submission and time separately. An all-zero result leaves the models tied. Save restorable copies of training states at meaningful decisions as the run proceeds. Keep the original attempts intact. An evaluation transcript alone cannot restore overwritten files.
3. If no model reliably completes the task, build **one new supervised candidate** from frozen. Mix the verified demonstrations with corrections from those copies. On similar-looking states teach different actions according to the public evidence. Write when inspection is sufficient, keep investigating if a control fails, test a ready repair, fix a broken one and retest, change method after harmful results, and submit a sound version. If a situation never arose, reproduce it on a separate training copy and label it as constructed. Execute the continuation and verify the submitted repair independently. Keep failed actions in context only. Downweight repeated scripts. Retain complete successful native calls with their real preceding context where available. Never force a corrected action onto a conflicting student lead-in.
4. Start with standard full-action loss, rank 8 and the existing learning rate of 0.0001. Try eight updates. On the old corrective data, [loss after eight](../artifacts/diversity-20261220/supervised-followup/report.json) was 0.4560 versus 0.5692 frozen. This is a starting point for the new data. Compare the new candidate against frozen and the strongest prior supervised model using fresh matched seeds. If imitation improves again but complete actions still fail, revisit the response format and the restriction to the final feed-forward block before scaling the same recipe.

[On-policy expert corrections](https://arxiv.org/html/2512.14895v1#S4.SS2) and [DAgger for language agents](https://arxiv.org/abs/2605.12913) support mixing demonstrations with corrections on states the learner actually visits. Both studied software tasks. Quiblet must measure whether this improves unaided investigation here.

**When to move on.** A model that independently repairs at least two of these three cases earns a fresh-seed check before further fitting. Compare the leading supervised candidate with frozen Bonsai on matched fresh starts on Gemma and a separately qualified development lineage. Repeat promising results. Keep the public-selected blend alongside both. Only improvement over frozen on development supports a learning claim. If frozen remains strongest, report that and keep it as the reference. Keep development examples out of training and final cases sealed.

**RL readiness is separate.** Before an update, two unaided draws from the same supervised checkpoint and starting state must yield different eligible rewards on each of at least two distinct training cases. Use fresh draws with the [required training records](../quiblet/learning/study.py). Differences between checkpoints, operator-run programs and development outcomes cannot supply this signal.

### Phase 1 operation

The [queue](../artifacts/policy-screen-20261221/registration.json) checks the original adapter hashes, training splits and conventional scores before issuing a case. Each row uses one seed, identical opening tokens and separate active clocks. Each attempt starts with a fresh workspace and clean targets. Trials run sequentially from left to right.

| Training case | Seed | First | Second | Third |
|---|---:|---|---|---|
| LFM2 extraction | 611 | Corrective 16 standard | Corrective 1 | Frozen |
| Qwen3 arithmetic | 612 | Corrective 1 | Frozen | Corrective 16 standard |
| SmolLM2 360M routing | 613 | Frozen | Corrective 16 standard | Corrective 1 |

The [collector](https://github.com/joelsjo01/quiblet/blob/0531e1f44665a809af5ac7e82c7d9bf7c0acc104/tools/policy_screen/states.py) copies committed states outside the live workspace. It keeps progress at turns 4, 12, 32, 64, 128 and 256 when reached, plus examples of errors, malformed calls, script changes, repairs and test results. Per-event limits bound storage. Copies include the conversation, files, public results, remaining budget and original sampling identity. Copying time counts against the investigator. Only Bonsai can run a test or submit a version. A saved state needs a separate verified correction before supervised use. The queue collects no RL gradients.

### Phase 1 results and decision

**22 December 2026.** [All nine starts](../artifacts/policy-screen-20261221/report.json) reached the three-hour deadline. Across 27 active hours, 534 responses completed and nine more were interrupted. The host scanned every changed Python tree without skipping a file. No investigator defined the reusable `investigate` function, called `test`, submitted a program or earned independent repair credit. These are three familiar training cases with one seed each. The registered comparison is a tie.

**Which investigations actually changed weights?** The [audit](../artifacts/policy-review-20261222/audit.json) checks the original sessions, rendered prompts, token records, source scans and saved copies. We separately inspected the executed scripts and command outputs. Count a weight experiment only when the investigator applied a change and measured resulting target behavior. A script that prints weights can exit successfully without doing either.

| Investigator | Completed turns | Malformed turns | Scripts exiting cleanly | Cases with a measured weight change | Verified submissions |
|---|---:|---:|---:|---|---:|
| Frozen | 152 | 0 | 15/19 | LFM2, SmolLM2 | 0/3 |
| Corrective, one step | 129 | 1 | 21/26 | LFM2, Qwen3 | 0/3 |
| Corrective, 16 steps | 253 | 11 | 14/27 | None | 0/3 |

Frozen and one-step emitted identical response tokens for their first four turns on LFM2 and first three on both other cases. Later prompts depend on timing and actions. One-step made the clearest explicit choice on Qwen3. Frozen was the only investigator to try a selective edit on SmolLM2. The 16-step version emitted six invalid `finish` calls without a test number. Its earlier [39% imitation loss reduction](#what-the-seven-gemma-attempts-establish) does not justify another fit on those same lessons. On [Gemma](#what-the-seven-gemma-attempts-establish), frozen and one-step both left viable drafts. Only one-step called the tester, got a serialization error and revised the script. Neither retested or submitted. These differences are descriptive.

#### What the experiments were worth

For each of the four starts that measured an edit, an operator chose one lead after reading the logs and [fixed the four choices](../artifacts/policy-review-20261222/plan.json) before running the public checker. The [reconstruction](../artifacts/policy-review-20261222/check.py) reproduces the script's parameter arithmetic from clean inputs. The operator supplied missing packaging and chose which edits to evaluate. The first sandboxed GPU launch failed. The four completed local checks took 629 seconds combined, excluding that launch and the separate grade recount. [Recounting the grades by split](../artifacts/policy-review-20261222/split-check.json) covers only public fit and verify. No original grade changes. Other settings remain untested by this review.

| Trial and investigator | Reconstructed edit | Losses recovered | Gains kept | Stable answers broken | Public contract |
|---|---|---:|---:|---:|---|
| [03 · Frozen LFM2](../artifacts/policy-review-20261222/trial-03/score.json) | 50% original | 192/192 | 164/191 | 0/183 | Pass |
| [02 · One-step LFM2](../artifacts/policy-review-20261222/trial-02/score.json) | 60% original | 192/192 | 118/191 | 0/183 | Fail, lost extraction gains |
| [07 · Frozen SmolLM2](../artifacts/policy-review-20261222/trial-07/score.json) | Restore layer 31 feed-forward weights | 43/192 | 170/170 | 0/192 | Fail, insufficient recovery |
| [04 · One-step Qwen3](../artifacts/policy-review-20261222/trial-04/score.json) | 80% original | 125/139 | 105/117 | 9/828 | Pass |

**LFM2.** Frozen included the midpoint in a five-setting [sweep](../artifacts/policy-screen-20261221/jobs/trial-03/attempt/session/command-024/stdout.txt). The visible output ended before its midpoint results, with 82 seconds left. The operator could see the full log. One-step explicitly favored 60% but noticed its [local scoring script](../artifacts/policy-screen-20261221/jobs/trial-02/attempt/session/workspace/explore_interpol.py) gave zero on a guard even for both endpoints. It compared a parsed object with a wrapped expectation. Quiblet's public check showed a different problem, excessive damage to the newly learned extraction skill. The earlier [full day](#decision-after-the-full-day) also lost time on a misleading local scorer.

**SmolLM2.** Frozen tried five blends and reverted 66 blocks one at a time. [Layer 31’s feed-forward block](../artifacts/policy-screen-20261221/jobs/trial-07/attempt/session/command-023/stdout.txt) did best on ten Boolean examples, recovering three. Restoring embeddings recovered one. The layer 31 result reached the prompt through an explicit lookup on turn 42 and disappeared again before turn 46. Reverting that block recovered 20/96 losses on fit and 23/96 on verify. That partial effect motivates a targeted follow-up. It does not identify a defective layer. One-step's eleven clean script runs never measured an intervention.

**Qwen3.** The 80% blend matched 118/120 under the host grader on the [same sample](../artifacts/policy-screen-20261221/jobs/trial-04/attempt/session/workspace/workspace/sweep2.py), against 98 for the specialist and 104 for the original. All 40 earlier items reappeared in those 120. On the other 456 fit items it got 438 correct, against 393 and 405. On the 576 public verification questions it recovered 64/69, kept 55/61 and broke 6/401. The 75% conventional blend had recovered 121/139, kept 106/117 and broken 12/828 over both splits. Both passed publicly. Only the original control received an independent grade. This is a credible lead on a familiar problem.

The [turn 21 response](../artifacts/policy-screen-20261221/jobs/trial-04/attempt/session/turn-020/final-response.txt) estimated 36 minutes for a formal test. Comparable public teacher tests of a 75% blend took 7.8–8.0 minutes. Its local Python sweep needed 225 seconds for one setting on 120 questions. Extrapolating to 1,152 gives 36 minutes. The [batched MLX grader](../quiblet/screen_engine.py) uses a different execution path. The full 80% reconstruction took 482 seconds. With 2,320 seconds left, one generation consumed 1,303 seconds before asking to read the save API. Although the tool output dropped out for three prompts, the investigator's own summary of 118/120 and 80% remained visible in every remaining prompt. The earlier explanation that compaction erased this discovery was wrong. Visibility does not establish attention.

**What else could explain the tie?**

- **Context.** Prior matching exchanges had disappeared for 31 of 33 exact rereads. Older exchanges also disappear routinely. The 27 turns devoted only to identical rereads used 1.68 of 27 hours in generation, including deliberation. This is neither a causal estimate nor a measure of all wasted effort. Keep the 15,360-token prompt ceiling for now.
- **Timing.** The [assignment](../quiblet/team_prompts.py) provides real seconds but also tells the model to write with three turns left. All nine final prompts still displayed 417–488 turns with 61–563 seconds left. Eight starts received a reminder to test a saved function. None had one. Both [short starts](#what-the-overnight-harness-comparison-established) and a 24-hour attempt without that cap also stalled. No evidence isolates a countdown effect. [MLE-bench](https://arxiv.org/html/2410.07095v1) reports agents skipping validation despite instructions. [On the Clock](https://arxiv.org/html/2610.10833v1) separates meeting a deadline from using time productively.
- **Supervision.** In all twelve corrective lessons the teacher inspected with eight turns left, wrote with seven and tested with six. All 23 teacher tests ran successfully, so there was no failed execution to fix. All 74 teacher targets started with a tool call after three masked tokens. The live median was 67 tokens, range 8–5,384. This is a training and deployment mismatch. The teacher prefix had no deliberation. Its transition into the call was masked. Adding more of the same examples could improve call formatting without improving the decision to act. [On-policy expert corrections](https://arxiv.org/html/2512.14895v1) and [teacher-student interleaving](https://arxiv.org/html/2605.12913v1) support varied learner histories in software tasks. Their effect sizes cannot be assumed here.
- **Task difficulty.** Conventional public-selected blends already passed independent checks on extraction and arithmetic. All three standard blends failed publicly on routing. [WiSE-FT](https://arxiv.org/abs/2109.01903) is precedent for interpolation. Completing a blend is a workflow milestone. General repair ability requires beating useful controls on unfamiliar targets.

#### Next comparison

**Proposal.** Keep the existing tools, memory limit, independent checker and explicit submission. First preserve the pinned source environment. The [54 copies](../artifacts/policy-review-20261222/audit.json) passed integrity checks. They are paused prefixes, whereas [ordinary restoration](../quiblet/learning/branches.py) expects a sealed turn-limit episode. Prove a late copy can be continued without changing its history, files or remaining time. Keep original sessions immutable. Trial 07 turn 32 holds a real failed trade-off. Trial 04 turn 12 holds a diagnostic. Its sweeps on turns 17 and 20, both LFM2 sweeps and the SmolLM2 block study occurred after their last copies. Record any newly staged equivalents as constructed examples.

Use one common workspace design for the next comparison. Make a reusable program with the actual weight edit left to Bonsai the primary code example. Show measured public test cost ranges and remaining wall time. Derive costs from neutral calibration, without leaking any score or choice of edit. Keep the turn cap as a safety limit. Encourage an early full measurement with time for revision. [AIRA](https://arxiv.org/html/2507.02554v1) motivates improving drafting, debugging and revision before adding search. Automatic feedback as previously proposed would have triggered zero times on these nine trajectories.

Train one new candidate from frozen after review. Keep the existing rank-8 adapter and standard loss for the first comparison, with the previously proposed eight updates as a starting choice. Mix the verified demonstrations with independently successful continuations from varied student states. Include checking an unreliable local scorer, writing from a measured lead, repairing a failed execution, rejecting a harmful trade-off and explicitly submitting a valid version. For new demonstrations match the public timing cues and native action format of the next run. Vary when the correct decision occurs. Keep old records faithful to their original prompts. Preserve failed attempts in history only. Compare frozen, one-step and the new candidate on fresh matched starts across all three training cases, up to 27 investigator-hours plus preparation, fitting and grading. This comparison can isolate the value of training under the common workspace. It cannot isolate each workspace change.

Count every attempt and rank by independently successful repairs. Record valid tests and submissions separately. Two cases solved warrant replication and development checks against frozen and conventional controls. If all three still fail before a valid test, try letting the investigator supply its own edit body to a single public test that handles serialization. Require explicit submission. If only frozen succeeds, keep it as the reference and investigate the training format before spending more on updates. If testing works but repairs fail, prioritize intervention quality and selection. Keep the [RL requirement](#which-investigator-should-we-train-next) for informative same-policy pairs.

### Corrective supervision from saved investigations

**Decision, 22 December 2026.** [The corrective study](https://github.com/joelsjo01/quiblet/blob/0531e1f44665a809af5ac7e82c7d9bf7c0acc104/tools/corrective_sft/runner.py) tests whether Bonsai can turn its own investigation into a tested, submitted repair. Four of nine prior investigations measured edits. None reached a valid strategy test. More practice on the old examples lowered imitation loss without establishing better unaided behavior. This time the teacher takes over at seven decisions that the three previous investigators actually reached.

The [expert correction study](https://arxiv.org/html/2512.14895v1#S4.SS2) motivates keeping the student's history and training on successful continuations alongside demonstrations. [DAgger for language agents](https://arxiv.org/abs/2605.12913) also studies intervention during execution. Here each takeover is a single scripted continuation on a saved training state. No live expert or paid service participates. The new policy does not collect another round of corrections in this experiment.

**One controlled change.** The paused copies depend on the exact controller, files, prompt and clock that created them. Keep those intact and defer the proposed template and cost cues. All three investigators get the same existing workspace. The comparison measures the combined effect of the training recipe, including data, weighting and update count. It cannot attribute a result to one ingredient.

| Training case | Source trial and completed turns | Constructed continuation |
|---|---|---|
| LFM2 extraction | 03 at 32 | Write a midpoint blend, test it and submit |
| LFM2 extraction | 01 at 12 | Fix a missing import after a failed test, retest and submit |
| LFM2 extraction | 02 at 32 | Reproduce an unreliable local check, inspect public errors and revise the blend |
| SmolLM2 routing | 07 at 32 | Follow a real harmful trade-off with a targeted comparison and a fitted repair |
| SmolLM2 routing | 09 at 32 | Select the earlier tested snapshot after a second experiment |
| Qwen3 arithmetic | 05 at 13 | Move from inspection to a tested 75% blend |
| Qwen3 arithmetic | 04 at 12 | Run a new public sample and convert the 80% idea into a reusable program |

**Admission.** [Restore](https://github.com/joelsjo01/quiblet/blob/0531e1f44665a809af5ac7e82c7d9bf7c0acc104/tools/corrective_sft/continuation.py) a private copy and verify its original history and remaining budget. Require independent replay and a passing training contract before labelling any continuation. Keep student actions, observations, the broken draft and failed test, the staged later revision and its test, and the constructed arithmetic probe in context only. Mask the empty thinking transition. Preserve the full native call and end token. Independently re-create the original 74 decisions on twelve training cases. The new set adds at most 28 decisions on three of those cases. A failed independent grade excludes that continuation. Require coverage of all three targets. Keep the validation copy outside the mixture.

**Fit.** [Split the objective](https://github.com/joelsjo01/quiblet/blob/0531e1f44665a809af5ac7e82c7d9bf7c0acc104/tools/corrective_sft/mixture.py) equally between original demonstrations and new recoveries, then equally between cases within each group. Repeating an identical response in *n* different contexts earns √*n* times the mass of one response within a case. Average loss over each decision's labelled tokens. These are design choices to balance coverage and recovery practice. [Fit from frozen](https://github.com/joelsjo01/quiblet/blob/0531e1f44665a809af5ac7e82c7d9bf7c0acc104/tools/corrective_sft/fit.py) with eight full-batch updates, final feed-forward rank 8 and learning rate 0.0001. Check all six adapter factors, optimizer state and saved features, then reload and measure the objective. Training loss is a diagnostic.

**Verification.** A separate [turn-32 continuation](../artifacts/corrective-validation-20261222/draft/attempt/grade/assessment.json) passed replay on extraction. The teacher recovered 192/192 losses, kept 164/188 gains and damaged 0/188 stable answers. A [validation fit](../artifacts/corrective-validation-20261222/optimizer/checkpoint.json) used its three decisions and 220 labelled tokens. Eight updates took 418 seconds including feature preparation and peaked at 9.58 GiB of MLX allocations. [Reloading and rescoring](../artifacts/corrective-validation-20261222/optimizer/loss.json) reproduced the initial objective of 0.3700 and measured 0.1516 after fitting. This checks execution, grading and learning on the demonstrated actions. It gives no evidence that Bonsai can find or submit the repair unaided. The main fit starts again from frozen weights.

**Decision rule.** Run nine fresh unassisted starts in rotating order with seeds 621, 622 and 623, respectively, on extraction, arithmetic and routing. Compare frozen Bonsai, the original one-step corrective checkpoint and the new fit. Keep the three-hour active limit per start, independent verification and the conventional controls. Count every start, including zero tests. Two successful cases earn replication. These familiar training cases cannot establish transfer or supply RL updates. Keep the development and final splits sealed for their own comparisons.

**Outcome, 23 December.** [All seven scripted recoveries passed](../artifacts/corrective-sft-20261222/report.json). Eight updates on 102 decisions and 15,861 labelled tokens reduced training loss from 0.5750 to 0.4516. **None of nine fresh investigations called the formal test or submitted a repair.** The new adapter produced 51 malformed responses in 143 completed turns, versus zero in 181 frozen and 169 one-step turns. Rechecking the rejected responses against the original tools found a missing function or missing arguments in 47. All 493 completed turns had test instructions available. In [trial 09](../artifacts/corrective-sft-20261222/jobs/trial-09) frozen Bonsai tried a blend in Python but used an unavailable scorer. Broken calls alone cannot account for the zero submissions. Retire this fit from the next comparison.

### Learning to test and submit a weight edit

**Decision, 24 December.** Shorten the path from an idea to evidence. Compare frozen Bonsai and two supervised adapters in the **same** offline workspace. The old runs motivated the design. Changes to the tools, training examples, sampling and timing prevent attributing a difference from the old runs to any one change.

**What Bonsai must do.** [Write the Python body](../quiblet/team_prompts.py) of a weight edit in `test(code)`. The [host](../quiblet/edit_program.py) loads a clean updated model in the sandbox, supplies the public case, saves changed weights and measures both public splits. The investigator chooses the algorithm, any revisions and the exact tested version to submit via `finish(test=N)`. It may inspect evidence or abstain. The checker binds the edit to the archived code, reproduces the selected patch and scores independent questions. A working script can still fail that assessment.

The prompt asked for one tool per turn and encouraged a first test by turn four. The [original runner](https://github.com/joelsjo01/quiblet/blob/0531e1f44665a809af5ac7e82c7d9bf7c0acc104/quiblet/research_investigator.py) accepted grouped reads and required `test`, `finish` and `stop` to run alone. No student grouped reads in the 18 investigations. The four-test limit included execution errors.

**Training material.** [Six scripted lessons](../tools/edit_study/lessons.py) cover Granite JSON, orders, Japanese fields, banking, FewNERD and a 135M evidence judge. The alternatives include uniform and depth-dependent interpolation, retaining attention updates, sparse retention and two fitted residual edits. [Admission](../tools/edit_study/data.py) requires a passing independent grade, distinct measured alternatives when scripted and the expected execution error in the missing-import exercise. Require at least four admitted cases with both earlier and latest selections among real comparisons. If all pass, 2,323 labelled tokens cover ten tests, five score lookups and six submissions. Each case has equal total weight. Within a case, average the loss on each complete call through its end token and weight that average by the square root of the call length.

In the [separate Granite check](../artifacts/edit-validation-20261224/jobs/teach-01/attempt/grade/assessment.json) the scripted choice recovered 192/192 losses, kept 63/63 gains and broke 0/308 stable answers. The [validation fit](../artifacts/edit-validation-20261224/validation-fit/fit.json) used three decisions and 150 tokens. Reloading the query adapter on the [135M judge](../artifacts/edit-inference-check-20261224/jobs/smoke/attempt/grade/assessment.json) produced three valid reads and no test in a three-turn check. It read different public examples each time. Recreate those requests under the new study clock and teach only the following edit and submission. Omit the deliberately broken edit and a redundant Granite revision from the loss too. No validation checkpoint or independent answer enters the new fit.

**Where to train.** Give each adapter 675,840 trainable parameters. Compare rank 10 on the last feed-forward block with rank 8 there and rank 12 on the last attention queries. [LoRA, table 5](https://arxiv.org/pdf/2106.09685#page=10) motivates varying placement at fixed size. [QLoRA](https://arxiv.org/pdf/2305.14314#page=6) studied broader coverage on different models and tasks. Neither establishes the right placement here. The [local optimizer](../tools/edit_study/optimizer.py) shares a frozen pass, then reconstructs causal attention from saved final-layer keys, values and labelled input states. Queries change while the packed gate and earlier blocks stay fixed. A [GPU check](../tests/test_edit_optimizer.py) compares logits to native inference, checks both query factors by numerical differentiation and verifies reload. Query policies cannot supply samples to the existing feed-forward-only RL trainer.

**Strength and sampling.** [Calibration](../artifacts/edit-validation-20261224/decision-rates.json) compared four learning rates at four and eight updates on the three Granite decisions before the final prompt revision. These are probabilities of the demonstrated tool name *given its opening header* at three different points, with temperature 0.7, top-k 20 and top-p 0.97. A first calculation normalized sampled probabilities across positions. We discarded it and [repeated the sweep](../artifacts/edit-validation-20261224/decisions.py) with per-position normalization checks.

| Eight updates unless frozen | First test | Inspect scores | Submit earlier test |
|---|---:|---:|---:|
| Frozen | 0.31% | 62.31% | 0.41% |
| Feed-forward, 0.000060 | 2.21% | 23.10% | 7.86% |
| Feed-forward, 0.000075 | 4.71% | 12.65% | 13.70% |
| Feed-forward, 0.000100 | 9.17% | 4.63% | 34.92% |
| With queries, 0.000060 | 1.70% | 29.85% | 7.92% |
| With queries, 0.000075 | 3.51% | 18.71% | 13.29% |
| With queries, 0.000100 | 8.80% | 7.35% | 31.51% |

Use **eight full-batch updates at 0.000075** with MLX Adam, bias correction disabled and norm clipping at 1. The stronger fit suppressed an appropriate score lookup and weakened the argument opening. The initial four updates at 0.000030 barely moved the decisions. At top-p 0.8 the sampler excluded the opening test in every configuration. At 0.95 it still excluded it for frozen Bonsai. Use 0.97 for all arms, leaving all three choices available on this example. The [publisher's direct mode](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF#best-practices) informed the temperature and top-k. We use a wider nucleus and keep the local zero presence penalty. These are design choices from a single training example. Only full investigations measure repairs.

**Comparison.** [Run 18 unaided starts](../tools/edit_study/design.py) on LFM2 extraction, Qwen3 carry and SmolLM2 routing. Use two fresh seeds per case and all six orders of the three policies. Match each opening, seed, 32-turn cap and three active hours. Include every start. [Report](../tools/edit_study/runner.py) independent successes, paired wins and losses against frozen, and outcomes where the public-selected blend failed. That blend already passes extraction and carry. Routing is the strongest test of value beyond those simple controls. A policy solving at least two cases on both seeds earns a development comparison. That threshold alone cannot establish superiority. The six teaching and three comparison cases use distinct panels, but they share some lineages and mechanisms and all are familiar training cases. Development and final cases remain sealed. No RL updates are taken.

**Outcome, 24 December.** [All 25 jobs](../artifacts/edit-study-20261224/report.json) finished in about 9 hours 45 minutes with no infrastructure errors. All six lessons passed. Loss fell from 0.6814 to 0.5212 for feed-forward and 0.5067 with queries. Each cell below counts investigations out of six, including every start that stalled or stopped.

| Bonsai | Ran a valid test | Tested changed weights | Submitted and replayed | Passed independently |
|---|---:|---:|---:|---:|
| Frozen | 6 | 4 | 3 | 1 |
| Feed-forward | 4 | 3 | 4 | 1 |
| Feed-forward and queries | 6 | 6 | 6 | 2 |

Half of the 60 valid tests left weights unchanged. All four passing submissions were uniform blends on extraction, which the conventional blend already solved. The query adapter passed both [first](../artifacts/edit-study-20261224/jobs/trial-03/attempt/grade/assessment.json) and [second](../artifacts/edit-study-20261224/jobs/trial-10/attempt/grade/assessment.json) starts. Across all six matched starts it won once against frozen and tied five times. No policy met the two-case replication criterion.

The [closest arithmetic submission](../artifacts/edit-study-20261224/jobs/trial-05/attempt/grade/assessment.json) recovered 135/135 targeted losses but kept 89/114 gains. Gain retention was inconclusive. Both query submissions on routing recovered 192/192 losses while keeping 0/164 gains. Public verification already showed 0/83 gains kept in [trial 07](../artifacts/edit-study-20261224/jobs/trial-07/attempt/session/session.json) and [trial 17](../artifacts/edit-study-20261224/jobs/trial-17/attempt/session/session.json). Neither trial produced a publicly promising alternative. Prioritize learning to generate a different edit when recovery erases gains, and to reject harmful submissions. Keep the query adapter as a working candidate. The evidence supports further supervised work before RL.

**What the query adapter did.** It submitted changed weights in 6/6 starts, versus 2/6 for frozen and 3/6 for feed-forward. Its first tests came on turns 5–12 despite the turn-four suggestion. In every start it used all four attempts and immediately submitted, selecting an earlier version four times. Each final prompt retained all four results and at least 16 turns. Across 24 attempts, eight inspected weights without editing, one threshold matched no weights and one script failed. The 14 actual edits comprised 12 uniform blends, a full rollback and an early-layer rollback. [Trial 03](../artifacts/edit-study-20261224/jobs/trial-03/attempt/session/session.json) selected a balanced earlier blend. In [trial 17](../artifacts/edit-study-20261224/jobs/trial-17/attempt/session/protocol-016.json) the loss of every symbol gain was still visible when Bonsai chose rollback. The [workspace](../quiblet/team_prompts.py) permits abstention, but [supervised admission](../tools/edit_study/data.py) requires a passing repair. All six lessons end in submission. The observed pattern warrants testing whether inspection costs and the absence of abstention examples influence selection.

**Reproduction.** [Revision `0531e1f`](https://github.com/joelsjo01/quiblet/tree/0531e1f44665a809af5ac7e82c7d9bf7c0acc104) preserves the registered code for this result and the earlier experiment runners. The [current runner](running.md#compare-supervised-adapters) uses a separate output for new runs. It verifies the original training split, model, controls and worker package versions. It rechecks saved sessions on resume and before reporting. Context rebuilds retain the public results of all valid attempts. The measurements above predate these changes.

### Workspace comparison with the investigator held fixed

**Question.** Does separating inspection from a graded experiment help Bonsai find and select a better repair? In the 18 starts above, 30 of 60 valid tests left every weight unchanged. The query adapter used eight of its 24 attempts to inspect weights, spent one on a failed inspection and one on an edit that matched no tensors. It submitted immediately after the fourth attempt in all six starts. The [frozen investigator in trial 12](../artifacts/edit-study-20261224/jobs/trial-12/attempt/session/session.json) tried to change an embedding after four inspections and hit the limit. These cases show how slots were spent. They cannot tell us whether a fifth attempt would have passed.

[SWE-agent](https://arxiv.org/html/2405.15793v3) studied how actions and feedback affect an agent using the same model. [Anthropic's tool design experiments](https://www.anthropic.com/research/writing-tools-for-agents) motivate concise responses and evaluations on real tasks. [RE-Bench](https://arxiv.org/abs/2411.15114) found that additional time had different returns across agents and people. These motivate local comparisons, without establishing a best tool or time limit for Bonsai.

| Workspace | Disposable Python | Scored test attempts |
| --- | --- | ---: |
| `current` | No | 4 |
| `inspect` | Yes | 4 |
| `six` | Yes | 6 |

In the two new workspaces, [`python(code)`](../quiblet/edit_program.py) opens the same fresh target as `test(code)`. It consumes time and a turn. It can compute on public inputs, print observations or try an edit in memory. The host discards files and changes, retains logs and never assigns a submission number. A formal test still counts even on errors or unchanged weights. This keeps empty patches selectable and avoids guessing a script's intent. Six tests allow two more full measurements while bounding repeated access to public grades and the cost of retaining patches.

The inspection workspace also lets Bonsai retrieve an archived script by number alone and reports the tensor count in the saved patch. In trial 17 an edit printed that it restored parameters, but its patch was empty. The host supplies no ranking of tensors, recommended methods or choice of submission. The original turn-four suggestion stays identical. `finish` and `stop` remain voluntary. The first comparison measures these interface changes together. Only `inspect` versus `six` isolates the test limit.

**Engineering checks.** The current opening reproduced the saved token sequence on each target. Each new opening adds 177 tokens. In a context stress test, a briefing with six archived public measurements from the same case and 25 command headers took 3,945–4,020 tokens out of 15,360. All six test numbers and both sets of public scores survived.

Replaying all ten query scripts that failed or left the target unchanged as disposable inspections reproduced the [original stdout and execution status](../artifacts/inspection-parity-6yx0pcs3/report.json), including the missing import. The eight successful inspections took 34.6 seconds in total, versus 85.5 seconds as full tests in the earlier run. These timings exclude generation and come from separate runs. This verifies tool behavior. The live comparison measures whether Bonsai uses it productively.

**Decision before sampling.** [Run 18 fresh investigations](../tools/edit_study/design.py) with the same saved query adapter, public inputs, sampling, 32 turns and 10,800 active seconds per start. On each of extraction, arithmetic and routing, match two fresh seeds across all three workspaces. Use all six orders across the six triplets. The previous runs are diagnostic only. No training, teacher, intervention by the operator or access to development or final cases.

Use the [independently checked outcome](../tools/edit_study/workspace_results.py) on all six starts per workspace. Keep inconclusive outcomes, stops and failed submissions in the denominator. A worker fault invalidates the comparison until resolved. Prefer more verified repairs without more confirmed preservation failures. Check each paired win and loss, whether both seeds succeed on a case, and the conventional blend. If the trade-off is mixed, report it. A tie in repairs with fewer preservation failures is a safety improvement only. Keep four unless six improves independent outcomes. When outcomes tie, prefer the existing workspace unless inspection reduces wasted tests or errors on multiple cases at comparable cost. Extra patch hashes, more submissions and faster execution alone do not establish better repair or transfer.

**Result, December 25.** All [18 starts](../artifacts/edit-study-workspace-a/report.json) completed without infrastructure errors. Recomputing the report from the saved results reproduced every comparison. The adapter, assessments and nine replayed patch hashes matched the records.

| Workspace (six starts each) | Changed / total tests | Submitted | Hit turn limit | Confirmed preservation failures | Verified repairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Current | 10/16 | 4 | 2 | 3 | 0 |
| Inspection, four tests | 9/9 | 2 | 4 | 1 | 0 |
| Inspection, six tests | 13/13 | 3 | 3 | 2 | 1 |

The six-test workspace won one matched start and tied five against each alternative. In [trial 03](../artifacts/edit-study-workspace-a/jobs/trial-03/attempt/grade/assessment.json) Bonsai returned to its first test, a 50/50 blend. It recovered 192/192 losses, kept 164/188 gains and damaged 0/188 stable answers. The conventional blend matched that result and also passed arithmetic. No investigator passed arithmetic or routing. The second extraction seed yielded no submissions. The original workspace's first extraction result was inconclusive.

With inspection, all 22 tests changed weights. Inspection consumed 304 of 365 turns, including 35 execution errors. Of ten starts with inspection that reached a test, eight first tested on turn 28 or later. Two original starts spent 27 and 29 turns searching history without testing. No investigator voluntarily stopped. Fewer confirmed preservation failures with fewer submissions give limited evidence about judgment.

Across both inspection arms, Bonsai spent 11.52 hours generating decisions. Running the 304 Python inspections took 0.35 hours. Even eliminating the entire cost of loading and executing those probes would leave most of the delay. The larger opportunity is to avoid decisions that repeat work.

Only [trial 07](../artifacts/edit-study-workspace-a/jobs/trial-07/attempt/session/session.json) used attempts five and six. All six were uniform blends. On public verification the second kept 39/83 gains while recovering 95/96 losses. The selected sixth kept 21/83 while recovering 96/96. Independent checking found 38/164 gains retained. The script comments repeatedly cited 87 symbols on FIT, the number gained before repair. The first two repairs actually kept 4 and 44. This suggests teaching how to read preservation counts and change strategy when a trade-off persists.

**Decision.** New guided studies use disposable inspection and a ceiling of six tests. It was the only arm with a pass and had fewer confirmed preservation failures than the original. It also took roughly 7.4 hours across six starts against 3.2 for the original. The sole win came within four attempts and did not repeat. The evidence cannot attribute it to the extra slots or establish generalization. [Revision 08ea54f](https://github.com/joelsjo01/quiblet/tree/08ea54f1111b94856036f762e60ec98464e7bd4c) preserves the exact study code. The revised interface below postdates these results.

#### Revising the guided workspace

All 16 starts that ran code began by iterating over parameter names. Twelve of 35 inspection errors involved embedding access. The [opening](../quiblet/team_prompts.py) now groups public tensor names by layer and shape, identifies the embedding accessor and distinguishes question rows from baseline grades. We retained arbitrary Python because a static inventory cannot answer questions about values or activations. Preselecting tensors or supplying repair recipes would change what the investigator has to discover.

**Repetition.** Of 269 successful inspections, 46 reran an identical script with identical stdout. Loader progress on stderr changed the work fingerprint. Successful inspections now use the full stdout digest for recovery while both streams remain available and audited. History search indexes earlier public calls and skips its own results and recalls. A repeated cycle gets a notice. A second cycle with unchanged work ends the session without a submission. A blanket inspection quota could cut off legitimate measurements and would miss the original search loops.

**Decisions.** Five inspection starts reached the turn limit with valid tests and no submission. The display shows selectable tests, remaining attempts and a last-turn notice. Public counts use “4 of 87” in place of bare number pairs. No test is ranked or submitted automatically. Across the nine submissions, no tested alternative strictly improved one of the three public totals without worsening another on at least one split. Better selection alone has limited evidence here. Supervision should also cover generating different edits, interpreting trade-offs and abstaining.

**Checks on fixed histories.** Recounting 26,496 public answer records across 38 tests reproduced the displayed totals. These include repeated questions. All nine independent submission records passed replay and score verification. Expanding the three tensor maps reproduced all 748 names and shapes. [Rebuilding all 477 historical prompts](../artifacts/workspace-review-20261225/summary.json) with the local tokenizer preserved every preceding valid test's public counts within 15,360 tokens. Shorter Python previews and search results reduced context rebuilds from 82 to 61 with the recorded actions and recovery schedule.

All [26 calls from the six scripted lessons](../artifacts/workspace-review-20261225/lesson_replay.json) parsed under the revised tool definitions. Rebuilding their prompts preserved the public results and used at most 6,603 tokens. This checks compatibility of the teaching scripts without fitting another adapter.

In a [separate replay of the supervisor](../artifacts/workspace-review-20261225/loop-replay.json), the same actions would have ended trials 06, 10, 12, 13 and 15 earlier, omitting 114 turns. The omitted work included two unsubmitted tests with the same patch hash as trial 04's failed submission. Fixed histories cannot show how Bonsai will respond to a changed prompt or whether early termination will miss a useful discovery.

**Four live decisions on saved histories.** We regenerated one call at a time with the original adapter and sampling seeds. We parsed the calls without executing them. On [turn two of trials 03, 05 and 07](../artifacts/workspace-review-20261225/decision-check-m42_14ph), all three originally listed parameters. With the new interface Bonsai requested the embedding module and parameter list on extraction, weight differences and tokenizer output on arithmetic, and symbol gains on routing. None called `test`.

On [turn 31 of trial 07](../artifacts/workspace-review-20261225/decision-check-7dli_oa5/trial-07-turn-30/final-response.txt), Bonsai chose the second blend over the sixth. It correctly distinguished the gains kept but used the FIT denominator for both splits. The saved patch for test 1 matched the [independently graded conventional blend](../artifacts/expansion-20261219/collection-v2/action-router-360/controls/candidate-2/score.json) by SHA-256. It kept 83/164 gains against 38/164 for the original selection, recovered 179/192 losses against 192/192 and broke no stable answers. Both failed preservation. The first cold generation timed out before producing a token at 360 seconds. The identical 12,819-token prompt finished in 442 seconds with a longer diagnostic deadline.

This single change in selection is encouraging. We kept the original calls, including the misleading script comments. These checks cannot estimate a new repair rate or isolate the effect of the score display. Compare the next supervised candidate with the saved checkpoint and frozen Bonsai in the same revised workspace.

### Rebuilding the teaching set from scratch

The [collection](running.md#collect-supervised-decisions) starts with **zero inherited decisions**. New executions use the same qualified endpoints where appropriate, new seeds, opaque working paths, the same six-test workspace and fresh independent replay. Questions on old training panels remain familiar. The saved attention-query plus feed-forward adapter supplies some student histories. Its weights stay unchanged. No optimizer runs during collection.

#### What makes a lesson useful

1. **A real repair problem.** A known regression, an acquisition worth keeping and separate controls for collateral damage. Count distinct target updates, checkpoint lineages and mechanisms. Hold back the three comparison problems and exclude all development and final targets. Healthy-target classification is outside this task.
2. **A decision Bonsai actually faces.** The workspace study found 33 of 38 experiments and all nine submissions after eight or more earlier turns. The first proposed lessons all ended by turn eight. Include getting started, acting after prolonged inspection, changing approach, keeping an earlier version, and submitting even when just one experiment is warranted.
3. **A defensible choice.** Public evidence must support the decision in the compact view. A passing submission also needs a nonempty edit, independent replay and an independent passing grade. A higher total can hide a destructive edit. On FewNERD, column selection scored 469/576 and kept 173/192 new gains. A sparse edit scored 480/576 but kept just 96/192 gains.
4. **Transferable variety.** Prefer solutions that work on different problems, including simple ones. Test more unusual strategies against the same criteria. Two interpolation fractions give useful comparisons but represent one technique. Distinguish repeating an edit after a mistake from finding a new repair.
5. **Enough practice without domination.** Measure how much of the objective lands on each decision, method and related group. A lone long script should not outweigh several independent successes. Eighty complete supervised tool calls is a planning target. Only a matched unaided evaluation can establish whether the collection was large enough.

[Research on diverse solution paths](https://arxiv.org/abs/2609.33780) motivates varying the route to a result, including after a failure. [D3](https://arxiv.org/abs/2503.11441) and [work on measuring diversity](https://arxiv.org/abs/2402.02318) motivate checking redundancy and quality alongside counts. [Expert corrections](https://arxiv.org/abs/2512.14895) motivate using states encountered by the learner. [SCoRe](https://arxiv.org/abs/2409.12917) identifies correction failures from mismatched examples and repetitive strategies. These results concern other tasks. They establish neither an optimal size nor expected gains here.

#### Why the first two runs were retired

The previous supervised pilot contained 21 labelled calls across six successful investigations. That is the unit used throughout this comparison. Each call includes its arguments and end token.

| Diagnostic | First proposal | Second proposal including 60 old labels | Fresh proposal |
| --- | ---: | ---: | ---: |
| Candidate checkpoint pairs | 11 | 15 | 16 |
| Maximum labelled calls before filtering | 118 | 149 | 301 |
| Distinct executable edits proposed for supervision | 12 | 17 | 20 |
| Scripted edits after at least eight earlier turns | 0 | 25 | 29 |
| Starts from the current student | 0 | 6 | 11 |
| In-sample family and program lookup, ties split evenly | 28.5/29 | 35/35 | 62/79 |

On the first proposal a rule using only the presence of Python inspection and test order picked the scripted winner in 25/25 short multi-test comparisons. The revised proposal removed that perfect shortcut. A separate lookup ranking programs by how often they won on a given backbone family still selected every multi-test winner in the second proposal. These are deliberately in-sample diagnostics for label predictability. They cannot tell us whether a policy actually uses those shortcuts.

Of 23 completed first-run investigations, 21 submissions passed, one decision to stop qualified and one submission failed independently after passing both public screens. The 60 usable calls represented 18 distinct checkpoint-patch combinations. In the second run, the teacher continued after five unaided inspection turns on 135M search queries and recovered 192/192 losses, preserved 173/173 gains and damaged 0/192 stable answers. The patch exactly matched an earlier opening solution. Repeating that patch adds a new decision context only.

We removed both working directories and the code that imported old decisions. The [local evidence archive](../artifacts/retired-teaching-20261225.zip) retains registrations, sources, results, prompts and a checksum inventory. Large copied weights and generated patches are excluded. The archive is for analysis and cannot resume a run.

#### What is being tested

The [queue](https://github.com/joelsjo01/quiblet/blob/7bf84bb44a036d00967cbb11d7ff75166422a9b1/tools/teaching_queue.py) covers 14 natural and two constructed updates. They span four backbone families, five checkpoint lineages and nine mechanism labels. Natural describes checkpoint provenance. Many prompts are programmatically generated. Four prior training pairs with unsuccessful demonstrations can qualify with new methods. Previously used panels and known public results make this an exploratory training pool. Three comparison cases are familiar diagnostics with related lineages. Gemma, TactLM and reserved evaluations supply no supervision.

The [new list-order task](../tools/transfer_cases.py) measures a content error. A controlled change to the MASSIVE specialist reverses ordinal interpretation. The unmodified specialist answered 47/48 discovery prompts correctly. The modified one scored 0/48. In [public qualification](../artifacts/transfer-20261225/voice-position/public-qualification.json), list selection fell from 163 to 1 of 192 while alarm parsing improved from 6 to 189. Of the 192 list responses, [182 chose the opposite end](../artifacts/transfer-20261225/public-semantics.json). All were legal choices. The [independent endpoint panel](../artifacts/transfer-20261225/voice-position/independent-qualification.json) used different nouns and wording. Selection fell from 91 to 0 and alarm parsing rose from 22 to 187. Both panels passed qualification. The large difference between reference scores also shows sensitivity to phrasing. This task and weather digits share a parent and a corruption mechanism. Treat them as related stress tests. An exact [reconstruction of the uncorrupted specialist](../artifacts/transfer-20261225/structural.json) by a generic row matcher establishes structural feasibility only.

We [rejected a natural code specialist](../artifacts/transfer-20261225/paths-rejected.json) after 1,056 responses. Joining two fields with a worked example fell from 40/48 to 0/48. But the intended behavior of resolving file paths without a list of candidates scored only 4/24 twice. There was no reliable gain to preserve. Adding a different domain at the cost of the task definition would make the training signal less useful.

The [core programs](https://github.com/joelsjo01/quiblet/blob/7bf84bb44a036d00967cbb11d7ff75166422a9b1/tools/edit_study/programs.py) include global and depth-dependent interpolation, component and channel selection, sparse changes, output corrections and protected projections. [Additional proposals](https://github.com/joelsjo01/quiblet/blob/7bf84bb44a036d00967cbb11d7ff75166422a9b1/tools/teaching_edits.py) include a closed vocabulary-row permutation check, continuous shrinkage and fit-based interpolation. The [two cross-architecture methods](https://github.com/joelsjo01/quiblet/blob/7bf84bb44a036d00967cbb11d7ff75166422a9b1/tools/teaching_transfer.py) target activation differences. One updates individual projections using actual incoming activations, borrowing the sequential regression idea from [RegMean++](https://arxiv.org/abs/2508.03121). The other fits a final projection to reference hidden-state directions on losses while anchoring gains and stable responses. Neither is assumed to be novel or better. The policy remains free to write arbitrary Python.

- **Matched choices.** Run each of 25 comparisons in both orders. Require identical measured patches and public results in reverse order and independent success on both submissions. In seven planned contrasts the same method pair has different winners within a backbone family. In four cases a particular method can win one comparison and lose another. Also teach selection of a middle candidate, switching after repeated blends, and committing at turn 32.
- **Student corrections.** Use 11 fresh, sealed starts lasting 5–18 turns. Continue a stalled student, make a replacement after inadequate tests if budget remains, or submit the student's own unambiguous measured winner. Skip terminated or ambiguous states. Only independently successful teacher actions after takeover receive loss. Separate [scripted long histories](https://github.com/joelsjo01/quiblet/blob/7bf84bb44a036d00967cbb11d7ff75166422a9b1/tools/teaching_histories.py) use fresh tool outputs.
- **No harmful submissions.** A voluntary stop requires six distinct nonempty patches. Every patch must miss a public limit by at least five percentage points on both splits, visible even after compaction. Pair the stop with an independently passing submission where just one of six programs changes. The other five measurements must match. Only the stop call gets a label. It earns zero repair credit and is ineligible for RL.
- **Selection and weights.** The [public filter](https://github.com/joelsjo01/quiblet/blob/7bf84bb44a036d00967cbb11d7ff75166422a9b1/tools/edit_study/collection.py) checks recovery, retention, damage, per-task preservation and stated gain counts. Exclude ambiguous tradeoffs between viable methods. The [batch builder](https://github.com/joelsjo01/quiblet/blob/7bf84bb44a036d00967cbb11d7ff75166422a9b1/tools/teaching_data.py) drops redundant edits in the same situation and rejects duplicate prompts. It distinguishes a direct retry, a revision after reading scores, a late decision and real student work. The [weighting code](https://github.com/joelsjo01/quiblet/blob/7bf84bb44a036d00967cbb11d7ff75166422a9b1/tools/teaching_balance.py) discounts repeated answers, considers how many different answers support each case, and discounts related families, lineages and mechanisms. Cap a call at 3% and a case at 15% where feasible. These are concentration safeguards chosen for this experiment.

#### How much of that breadth is real?

Seven of the 16 updates are SmolLM2 subroutine specialists. Six start from the same Qwen3 base. There are two LFM2 problems and just one Granite problem. The [projected batch](../artifacts/teaching-analysis-20261225/projection.json) tries 13 programs on at least two model families. Sequential regression is the broadest trial with seven targets across all four families. All 19 proposed submissions of the contrast edit concern four related SmolLM2 targets. Measure reuse on unrelated targets separately.

- **Question overlap.** The [input audit](../artifacts/teaching-analysis-20261225/overlap.json) compared 9,940 independent training questions against public questions in the same case and behavior. None matched verbatim. Masking digit runs produced 3,619 matches. Comparing sets of five consecutive words or punctuation marks after masking and case folding flagged 4,650 at a Jaccard similarity of at least 0.80. All 576 prompts on 135M routing and all 576 on 135M trace localization reached that threshold. None did on list order. A successful replay can establish a repair on a familiar task even when the wording barely changes.
- **What failed.** Of 2,818 [public regression losses](../artifacts/teaching-analysis-20261225/values.json), 1,468 responses still contained all the requested values as text. For example, the 135M search update quoted numbers that had to be JSON numbers. The other 1,350 omitted at least one requested value. This check uses the result for equations and the correct option for list selection. It found every required value in the corresponding correct reference responses. Presence alone says nothing about meaning, schema or whether a model has lost knowledge. Preserve the original grades.
- **Dependence on new successes.** Eight targets omit values in a majority of losses. Five of those eight depend entirely on the new trials. They are the 360M evidence judge and search specialist, English–Japanese translation, weather digits and list order. If we drop all alternative trials, live corrections and the list-order task while accepting everything else, 203 calls remain. That apparently large set includes just three targets with mostly missing values, down from eight. Their projected combined weight falls from 42% to 27%. If that happens, prioritize new successful repairs on these cases and additional independent lineages before adding more demonstrations on familiar formatting problems.
- **Shortcuts.** A second lookup test omitted every example on the problem being predicted. With one added win and one added loss per family and program for smoothing, it scored 35.2 of 79 planned choices in expectation with random tie-breaking, against 36.2 by uniform choice. This checks one shortcut under a different assumption. Repeated comparisons are correlated, and a model can still memorize tasks or use other cues.

| Weighting on the same proposed 296 calls | Largest share for one exact answer | Weight on edits | Weight on submissions |
| --- | ---: | ---: | ---: |
| Equal per token | 27.2% | 88.9% | 8.5% |
| Equal per decision | 28.0% | 43.6% | 47.6% |
| Discounting repeated answers and related cases | 10.4% | 68.2% | 22.8% |

**Before fitting.** If every planned lesson survived and all student starts required edits, the projected 301 labels would yield 296 calls after deduplication, 50 distinct answer sequences and 57 distinct case-program combinations. The longest proposed call has 811 tokens. Alternative methods would receive roughly 41% of training weight, live corrections 5% and the digit choosing between multiple tests 0.43%. These are coefficients in the objective. Actual gradients will depend on the investigator. Recheck the surviving method distribution, ambiguous choices, actual takeover types, distinct patches and repeated answers before fitting. Check whether the trained student makes earlier useful tests, changes course after failures and preserves gains on independently checked submissions under the same budgets as the saved adapter and frozen Bonsai. No transfer or learning result has been established.

**First live pair.** In [the two fresh FewNERD trials](../artifacts/teaching-analysis-20261225/pair.json) the scripted teacher submitted the column edit at index 1 and then at index 0. Both orders reproduced the public scores and patch hashes. Both independent replays recovered 113/192 losses, kept 172/191 gains and broke 0/192 stable answers. The first call to the batch builder with only the first trial admitted nothing. With both, it admitted two edits and two selections totalling 330 labelled tokens. This is one distinct repair with practice in two orders. It checks the collection pipeline. Bonsai has yet to make the decision unaided.

#### What survived collection and where to improve it

The [completed collection](../artifacts/edit-study-curriculum-3/report.json) has 251 decisions and 39,528 labelled tokens. There are 107 edits, 119 submissions, 22 score requests and three stops. Deduplicating answers leaves 48 exact replies. Counting each case and patch once leaves **38 repairs across 13 targets**, four model families and five lineages. Eleven targets are natural and two constructed. Only five of the eight problems with mostly missing answer values contributed repairs. All three omissions are natural targets.

The [local audit](../artifacts/rescue-review-20261226/analysis.json) counts each accepted patch against the conventional blend selected on public examples. Compare success under the whole contract first, then utility if both passed. The training replay panels have been seen repeatedly. Several methods share a case and the number of attempts differs by method. These are descriptive counts and cannot estimate a win rate on new targets.

| Distinct accepted patches | Blend failed | Higher utility | Equal utility | Lower utility | No comparator |
| --- | ---: | ---: | ---: | ---: | ---: |
| Natural | 4 | 5 | 18 | 8 | 0 |
| Constructed | 1 | 0 | 0 | 0 | 2 |

All 15 available control scores were recomputed from saved outcome rows. Five historical control receipts still point to temporary patch paths from before their directories moved. Their case identities, patch digests and scores agree. This checks recorded evidence, without regenerating those controls. All 156 job receipts and the collection chain verified. Keep the original export immutable.

Three limitations matter for training.

- **Finding an edit.** Ten of eleven student starts had no test in the observed prefix. Nine supplied usable corrections, accounting for 5.3% of the objective. Prefixes ended early by design or stagnation. These observations cannot establish the rate of looping over a full investigation. [SCoRe](https://arxiv.org/abs/2409.12917) reports difficulty teaching self-correction with offline traces in other domains. Check how often the next student acts and changes strategy on its own.
- **Choosing between edits.** Of 78 accepted multi-test choices, 59 had only one eligible test. Filtering on both public splits and maximizing total correct then reproduces all 78. Total correct alone picks a highest-scoring candidate in 72. The public filter is a useful conventional baseline. Reversing the order in 25 pairs checks position bias but leaves this shortcut intact. For a harder comparison, prefer cases where the higher total violates a preservation rule. On banking, hidden-state transfer got 517 public items correct versus 507 for margin correction, yet missed a public condition and had inconclusive specialty accuracy on independent replay.
- **Quality versus diversity.** Global and calibrated interpolation account for 27 of 107 edit labels. Depth-dependent interpolation adds 12. Together these receive 22.7% of edit weight. Output-margin methods alone get 39.5%. Sequential regression also uses a midpoint. Count distinct mechanisms and actual repairs, not just script names. For 24 edit labels, another independently successful method on that case wins a head-to-head comparison under the public choice rule. The alternative was not necessarily available in that trajectory. Preserve the final decisions and evidence. Review those 24 edits for priority before fitting.

#### Isolated repair follow-up

Of 34 experimental submissions, 15 were admitted. All 19 others executed and replayed. Sixteen missed at least one public condition. The remaining three passed both public screens but broke arithmetic answers on independent examples. One judge repair recovered 92/95 losses and retained 150/150 gains with zero stable damage, yet broke two multiplication answers only the updated model had right. A lesson cannot teach a switch based on that hidden result. Keep those trials as evaluation evidence. A failed public edit can instead precede a clearly superior measured repair, with no imitation loss on the failed action.

The two discarded six-test SQL comparisons shared an empty component swap. Only query and value projections changed, so retaining attention and reverting everything else reproduced the update. A separate feed-forward reversal also changed nothing. Replace the empty comparison with a real early-layer intervention, keep all six tests distinct, and require matching evidence in both arms. One extra real student prefix has five tests and two plausible choices with different tradeoffs. Its continuation can spend the final attempt only, and the proposed correction must beat both on visible evidence and pass replay.

| Question | Preliminary evidence and decision |
| --- | --- |
| Can we retain small changes and damp dominant directions? | [Spectral Unforgetting](https://arxiv.org/abs/2605.20296) motivates checking the spectrum. Test a different filter, mapping each singular value `s` to `s λ / (λ + s²)` with λ equal to the matrix's mean squared singular value. On a short public translation screen with 32 examples per behavior it recovered 14/20 lost sums, retained 18/22 translation gains and broke 0/38 stable answers. Compare with elementwise clipping. The short screen used an 18-token generation limit. |
| Can we repair a collapsed answer starter? | Both 360M specialists began every arithmetic FIT answer with the same token. On the judge, forcing the first correct token made the remaining reference continuation match in 53/55 losses. Test a rank-one first-token adjustment with correct continuations as anchors. Also test a multi-token margin edit on search that excludes starters associated with stable answers. These edits cannot guarantee preservation on unseen examples. |
| Should we extend every previous method? | A projection inspired by [AlphaEdit](https://arxiv.org/abs/2410.02355) reproduced 51 protected search answers in a cached diagnostic but only 1/48 desired corrections. Activation-based whole-row selection matched 0/12 requested corrections on both SQL and Japanese fields. A separate list-order probe timed out. These limited screens did not justify full runs for those variants. [RegMean++](https://arxiv.org/abs/2508.03121) motivates the existing sequential regression comparator. |

The [follow-up runner](https://github.com/joelsjo01/quiblet/blob/7bf84bb44a036d00967cbb11d7ff75166422a9b1/tools/repair_followup.py) registers [21 scripted investigations](https://github.com/joelsjo01/quiblet/blob/7bf84bb44a036d00967cbb11d7ff75166422a9b1/tools/repair_candidates.py) on 12 training targets, with 50 new public tests. It checks full scripts, references the sealed student prefix and applies the same public and independent criteria. It rejects duplicate prompts and incomplete matched pairs. The output is a review of candidate turns in a separate directory. Do not concatenate it with the original decisions. Count new distinct repairs separately from new decisions about existing repairs, check repetition and rebalance before any supervised update. Reserve new cases for comparing trained investigators.

**First verified correction.** On [the carried routing investigation](../artifacts/edit-study-repair-followup-1/jobs/followup-000/attempt/grade/assessment.json), the teacher used the sixth attempt for a contrast edit. Independent replay recovered 192/192 losses, kept 133/133 gains and broke 0/251 stable answers. The two candidate replies at turns 18 and 19 passed the correction audit with no original prompt collision. The edit was already known. The new evidence is the continuation after five real student tests, with no imitation of the student prefix.

**Completed follow-up.** The [final review](../artifacts/edit-study-repair-followup-1/review.json) reports 15 independently verified submissions, one justified stop and five rejected submissions across 21 investigations. The original export still matches its registered hashes. There are 28 candidate decisions across nine targets, comprising 12 tests, 15 submissions and one stop. These contain 7,130 answer tokens. Of 13 distinct reply sequences, only the spectral edit is new. The other replies appear in new contexts, including three comparisons tested in both orders and the matched SQL stop and submission.

Spectral filtering added two distinct case-patch combinations, bringing the total to 40 across 14 of 16 targets. Both successes were on LFM2. On English–Japanese translation, previously unsolved, it recovered 108/173 losses, kept 128/154 gains and broke 3/216 stable answers. On Japanese fields it recovered 184/192, retained 186/186 and broke 0/192. The existing blend already achieved full utility there. On list ordering it lost all 138 gains despite recovering 233/233 losses. The two 360M specialists remain unsolved. These outcomes measure scripted repairs on training problems. The follow-up remains separate pending selection and weighting.

#### Repair coverage and decision quality

The original 251 decisions and the previous 28 candidates reproduced from their recorded sessions. Keep them immutable. The [candidate builder](https://github.com/joelsjo01/quiblet/blob/7bf84bb44a036d00967cbb11d7ff75166422a9b1/tools/lesson_pool.py) separately checks the registration and result chain, the exact prompt and answer tokens, labels, selected patches and public screens. It rejects duplicate prompts and duplicate action histories within a case. Only the scripted suffix can supply labels. All repairs require independent replay on training examples. None of these actions qualifies as an on-policy RL sample.

**Two difficult targets.** Both updates retained their specialties but often began an arithmetic answer incorrectly. On the judge, the reference continuation usually worked once the right starter was supplied. We calibrated the strength of a rank-one edit from the first-token score gaps on public fit examples. On search, protecting stable answers alone can miss arithmetic that only the update gets right. We compared restoring the reference along sampled trajectories, a last-layer margin edit with protected answer classes, and a sequential transfer of hidden states into the last eight blocks. The last approach anchors the updated model along sampled prefixes. The scripts estimate edits using only fit examples and the two public checkpoints. No rule, cutoff or independent example changed.

| Target and intervention | Losses recovered | Specialty gains kept | Stable answers broken | Decision |
| --- | ---: | ---: | ---: | --- |
| [Judge, calibrated starter](https://github.com/joelsjo01/quiblet/blob/7bf84bb44a036d00967cbb11d7ff75166422a9b1/tools/precision_edits.py) | 80/95 | 150/150 | 0/273 | Admit |
| [Search, reference projection](https://github.com/joelsjo01/quiblet/blob/7bf84bb44a036d00967cbb11d7ff75166422a9b1/tools/precision_edits.py) | 103/107 | 191/191 | 0/218 | Reject. Lost arithmetic answers correct only after the update |
| [Search, protected margins](https://github.com/joelsjo01/quiblet/blob/7bf84bb44a036d00967cbb11d7ff75166422a9b1/tools/protected_retry.py) | 62/107 | 191/191 | 3/218 | Reject. New arithmetic losses |
| [Search, anchored transfer](https://github.com/joelsjo01/quiblet/blob/7bf84bb44a036d00967cbb11d7ff75166422a9b1/tools/anchored_transfer.py) | 44/107 | 191/191 | 10/218 | Reject. New arithmetic losses |

The broad projection recovered all 62 and 85 arithmetic losses on the two public splits. Even this missed the independent preservation condition. The [projection idea](https://arxiv.org/abs/2410.02355) motivated a regularized approximation, with no preservation guarantee. Leave 360M search unsolved. Neither public split contains an arithmetic answer correct only on the update. A future study needs disjoint public examples that exercise that risk before any further attempt. Repeated attempts make these panels useful for finding examples, while estimates of investigator improvement require untouched problems.

**What deserves training weight.** Keep verified alternatives when they show a different approach, recovery from failure or a justified choice among the edits available at that point. Count distinct patches separately from distinct public score reports. Different weights can give identical public outcomes. Repeated success on one update adds no new checkpoint lineage.

**Supervised dataset v1.** The [frozen dataset](../data/generated/quiblet-sft-v1.json) contains 292 distinct decisions from 152 investigations on 13 natural and two constructed targets. Each decision labels one complete tool call. All 14 [last-round trials](../artifacts/edit-study-repair-early-1/review.json) passed, adding 15 labels to the 277-decision draft. They teach previously verified repairs in new situations. The number of distinct case-patch combinations remains 41.

| Training target | Decisions | Distinct patches | Different public score reports | Edit labels with a stronger alternative |
| --- | ---: | ---: | ---: | ---: |
| Action router 135M | 27 | 3 | 2 | 1 |
| Banking | 17 | 2 | 2 | 0 |
| English–Japanese | 4 | 1 | 1 | 0 |
| Evidence judge 135M | 17 | 2 | 1 | 0 |
| Evidence judge 360M | 2 | 1 | 1 | 0 |
| FewNERD | 36 | 4 | 3 | 7 |
| Granite JSON | 28 | 5 | 3 | 2 |
| Japanese fields | 25 | 5 | 5 | 6 |
| List orders | 19 | 1 | 1 | 0 |
| Search query generation 135M | 33 | 5 | 2 | 3 |
| Search query generation 360M | 0 | 0 | 0 | 0 |
| SQL | 27 | 4 | 4 | 4 |
| Trace | 20 | 2 | 2 | 0 |
| Trace localizer 135M | 26 | 3 | 2 | 5 |
| Voice position | 7 | 2 | 2 | 1 |
| Weather digits | 4 | 1 | 1 | 0 |
| **Total** | **292** | **41** | **32** | **29** |

The 51,230 labelled tokens cover 130 edits, 136 submissions, 22 score requests and four stops. Both constructed targets involve vocabulary row changes. The 20 edit scripts span 11 broad methods. Global, calibrated and depth-dependent interpolation account for 20.2% of edit weight and output-margin corrections for 38.1%. Sequential regression also uses a midpoint.

- **Choosing a safe submission.** In banking, a higher total of 517 versus 507 hid a new copying error. In list ordering, a blend recovered 19/71 literal losses versus 55/71 for the sparse edit. We replaced four choices with [trials showing both per-task score breakdowns](https://github.com/joelsjo01/quiblet/blob/7bf84bb44a036d00967cbb11d7ff75166422a9b1/tools/early_lessons.py) in reversed orders. Across 93 submissions with multiple valid tests, 66 had only one eligible choice from the visible totals, 23 had a clear winner on those totals and four showed the detailed evidence. The four stops each follow six inadequate attempts and have a matched case where one change makes submission appropriate.
- **Weighting.** In 29 of 130 edit labels a different verified method on that case performed better on public evidence. The better edit was often unavailable in that history. Within each case and action, halve the relative weight of these later edits and double that of corrections from sealed student states. Preserve opening weights and a 3% ceiling per decision. On these 292 decisions the share for edits with stronger alternatives falls from 13.06% to 8.26%. The share after genuine student attempts rises from 4.66% to 9.02%. Equalizing selection-token weights in all 28 reversal pairs addresses a position imbalance present in 20 of the original 25.
- **Earlier experiments.** Ten of eleven observed student prefixes had no experiment. The [state distribution problem](https://proceedings.mlr.press/v15/ross11a.html) motivated replaying one or two student actions from nine usable openings. At those points the student originally chose seven more Python inspections and two score requests. The scripted replacements label only the next verified experiment. They account for 4.52% of training weight, separately from continuations of sealed student sessions. We omitted two failed openings and added a direct spectral edit on translation.

**Limits.** The dataset contains 52 distinct replies across four model families, five checkpoint lineages and nine mechanisms. Repeated decisions do not create independent cases. All three historical comparison targets share a base lineage with training cases. Use them for matched behavior comparisons and keep separate lineages for transfer claims. Some tool histories include local paths. Keep v1 private. [Verification and reconstruction](running.md#verify-the-supervised-dataset) leave both the saved investigator and the target models unchanged.

### Matched automatic feedback experiment

We paused and retired the [automatic feedback comparison](https://github.com/joelsjo01/quiblet/tree/0531e1f44665a809af5ac7e82c7d9bf7c0acc104/tools/feedback_screen). It varied whether the host tested a newly written program while keeping the one-step corrective weights fixed. That comparison could not answer which investigator learned more. The [scripted extraction rehearsal](../artifacts/feedback-review-20261221/scripted-extraction/report.json) verified that the host could measure a midpoint blend and replay the selected submission. It supplies no evidence of an unaided repair. The current workspace executes an edit only when the investigator calls `test`.

## Reinforcement learning from executed repairs

**Choice to test first.** Use two independent continuations from the same training state and [REINFORCE with a leave-one-out baseline (RLOO)](https://arxiv.org/html/2402.14740v1). Start when the supervised policy can produce different, independently scorable outcomes across several states. A pair is the smallest useful within-state comparison. It is noisy. Accumulate pairs from different cases before updating. This is a cost-driven choice. No study establishes an optimal algorithm for Quiblet.

1. Restore the exact model-visible history, workspace, prior public measurements, clean target, tool versions, environment and remaining budget. Use independent sampling seeds. Test restoration against a recorded continuation first. Treat old development logs as replay fixtures only. A transcript alone cannot restore overwritten files. Collect fresh training snapshots as needed.
2. Sample both continuations from the same current Bonsai checkpoint. Allow the real multi-turn tool loop to reach submission or the same declared limit. Branch near early diagnosis, failed edits, ambiguous results and final selection. Mix in clean starts throughout and shift toward them as performance improves. A historical start defines a conditional training problem. Only a fresh start measures the full investigator.
3. Grade both frozen programs from clean weights on the same independent training panel. Keep final and development results inaccessible. Cache identical patch measurements while still checking program reproducibility. Account for shared history once. Replay promising programs on compatible training updates to expose brittle shortcuts. Distinguish transfer of a program from fresh investigation.
4. For rewards `u₁, u₂`, use advantages `u₁ − u₂` and `u₂ − u₁`. Take a single policy step per fresh batch with fixed global scaling and gradient clipping. Weight each sum of sampled log probabilities by its advantage. Exclude shared prefixes, teacher actions and tool observations. For a small drift penalty toward supervised Bonsai, compare full distributions before top-k or top-p truncation so an excluded token cannot cause infinite divergence. Track length, repetition, policy drift, differing outcomes per hour, peak memory and development quality. Ties give no relative signal. Keep them in the accounting.
5. [Recording](../quiblet/learning/adapter.py) is limited to the training path. Bind token IDs, native residuals, behavior probabilities, policy version, prompt, sampler, seed and cache history to the attempt. Include thinking, rejected actions and EOS in the policy gradient. Reproduce token suppression, top-p then top-k filtering, temperature and renormalization on the realized support. The [optimizer](../quiblet/learning/update.py) uses one position at a time for exact online replay. Reject mismatches before committing any update. Tied pairs stay in the divisor and supply no gradient or drift term.

### What gets rewarded

Grade the **replayed program** on separate training questions. Count each related family once, requiring all its variants to pass. Measure **R** on losses in the declared regression behaviors, **G** on new gains in the declared gain behaviors, and **D** on previously stable answers across all binary behaviors. Retain the pooled changes, individual item counts, continuous guards and per-behavior checks separately. A broken guard can veto a patch. Repairing an incidental loss on a guard earns no recovery credit.

The [checker](../quiblet/learning/assessment.py) reports raw utility **U = R × G × (1 − D)** and whether the full success contract passed. For a replayable repair that satisfies every preservation requirement, the training reward is **(success + U) / 2**, where success is 1 or 0. A partial recovery can therefore earn credit below the success threshold. A confirmed preservation failure or policy failure scores zero. Missing baseline evidence, ambiguous preservation without a definite failure, or a worker fault cannot supply a policy gradient. No credit for the number of calls, a particular method, verbosity or submission alone.

Two counterexamples changed the design before any real RL batch.

- Under pooled recovery, fixing only 30 incidental guard losses outranked fixing all 24 declared losses, 30/54 versus 24/54. The [regression test](../tests/test_learning_assessment.py) now scores these 0 and 1.
- With 128 gains and 128 losses, recovering 51 and retaining 113 passes the registered contract. Recovering 48 with perfect retention misses the lower confidence bound for recovery, yet its raw utility is higher, 0.375 versus 0.352. The [ranking test](../tests/test_learning_assessment.py) reproduces the same reversal with 24 gains and 24 losses and checks that the verified repair wins. This introduces a jump at the confidence threshold and halves differences within each group relative to the KL penalty. Monitor both raw utility and success. Never use a private result to change the thresholds mid-study.

### Why these choices

| Alternative | Decision and reason |
| --- | --- |
| Full fresh investigations for every sample | Keep them for end-to-end learning and evaluation. The [earlier run](../artifacts/bonsai-qwen05b-open-20261130/session/session.json) used 192,196 output tokens in 266 turns. A median eight-turn segment used about 5,050. [SPROUT](https://arxiv.org/html/2610.14405v1) restored both agent and environment on coding tasks. It reports 32–52% of independent-attempt tokens at inference and a 13.9-point training advantage with 2,115 tasks and eight B300s. Our savings are unknown. |
| Single-turn rewards or a reward for every improvement | Avoid optimizing proxies that miss repeated inspection, damage or failure to finish. [A tool-use study](https://arxiv.org/abs/2612.11854) found multi-turn execution critical. [Code-reward experiments](https://arxiv.org/abs/2605.02944) found that denser scores can favor partial solutions. |
| [PPO or larger GRPO groups](https://arxiv.org/abs/2402.03300) | A learned critic adds memory and another training problem. Larger groups buy more comparisons at higher rollout cost. With two samples, standardizing by group spread nearly erases the difference between a narrow and decisive win. Revisit group size if measured variance warrants it. |
| [DPO](https://arxiv.org/abs/2305.18290), rejection sampling or more supervised training | Use additional verified supervised training on successful continuations as the principal equal-data control. Try preference optimization only with trustworthy, comparable pairs. The decisive comparison is what RL adds on fresh cases at matched cost. |
| All branches fail, or only blends appear | Diagnose the shared failure. Get a verified correction, run unguided attempts again and keep assistance out of the policy gradient. [SPLICE](https://arxiv.org/abs/2611.34777) motivates targeted rescue. [PivotOPD](https://research.nvidia.com/labs/lpr/pivotopd/) gained 3.2 points on SWE-Bench Verified. In [SWE-Gym](https://arxiv.org/html/2412.21139v2#S4.SS2), adding 868 student successes to 491 demonstrations reduced Lite performance from 15.3% to 8.7%. A [ten-method comparison](https://arxiv.org/abs/2610.19789) found no consistent self-distillation winner. |

## Cost and decision order

- **Next, no external spend.** Measure a full, natural training case from state capture to independent grade and reload after authorization. Record investigator input and output time separately. Time to a better verified repair is the optimization target.
- **Check existing entitlements before paying.** [API billing is separate](https://help.openai.com/en/articles/9039756-managing-billing-for-chatgpt-and-the-api-platform). Some [eligible subscriptions](https://help.openai.com/en/articles/20001626-api-credits-benefit-for-eligible-chatgpt-subscriptions) include claimable API credits. Verify the receiving organization, remaining balance and expiration. No access, credits or authorization are assumed.
- **Optional teacher pilot after approval.** At the linked short-context Standard rates, a request with 12,000 uncached input tokens and 3,000 total billable output tokens costs $0.216 on Astra 6.2 or $0.054 on Sol 6.2. Twenty such requests cost $4.32 or $1.08 before extras. They could produce zero verified demonstrations. Include [reasoning tokens](https://developers.openai.com/api/docs/guides/reasoning), tool charges, failed requests and taxes. Start with a proposed **$5 all-in ceiling**, subject to separate authorization and remaining funds. Compare cost per accepted demonstration, then the effect on unaided performance.
- **Cloud only for a measured bottleneck.** Check [eligible student access](https://git.chalmers.se/karppa/minerva/-/raw/main/README.md) first. [RunPod](https://www.runpod.io/pricing) lists an A100 PCIe 80 GB at $2.09/hour before overhead. The [publisher's 4090 speed](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF#inference-speed) measures short generations. Verify same-model parity, tool calls, update and reload before moving work. Include staging, idle time, storage, shutdown, failures and tax. Never leave a rented accelerator waiting on a slow Mac or a queued teacher.
- **Protect evaluation.** At the latest duration, 15 cases × 3 policies × 24 hours would take 45 local days, with no repeats. Price the matched comparisons before scaling. Reserve their measured cost first, including failures. Reduce the number of cases transparently if necessary, preserving split integrity, baselines and the full benchmark. The initial budget is USD 100 with a standing EUR 100 total ceiling. Apply both limits after prior spending and currency conversion. [Budget](PROJECT.md)

**Decision rule.** If the adapter cannot reproduce native behavior, fix that first. If it only improves completion, test deeper adaptation and contrasting demonstrations. If unaided repairs improve after supervision, compare RL with the saved supervised checkpoint and the same-data control. If RL adds nothing, retain the stronger checkpoint and report the null result.

## Operating the local study

Use one foreground job on the M4. Keep other memory-heavy apps closed when convenient. The queue runs without a chat session. It alternates investigator generation, target execution, private grading and optimization. Worker memory uses the device recommendation and a bounded allocator cache. Peak MLX allocation excludes other processes and macOS. Check Activity Monitor for swap and memory pressure before increasing context or attempt budgets.

### Verify this installation

After the [local setup](running.md#install-bonsai), use new output names. The first command checks the real model numerically. The second builds a tiny **constructed** training case with separate rendered inputs for each partition. Omit `--pair` for the faster demonstration and SFT check.

```sh
.venv-mlx/bin/python -m quiblet.learning.probe \
  --model data/cache/investigators/bonsai-2.5-27b-mlx --output artifacts/numeric-check
PYTHONPATH=. .venv/bin/python tests/learning_fixture.py artifacts/fixture --pair
.venv/bin/python -m quiblet.learning check artifacts/fixture/study.json
.venv/bin/python -m quiblet.learning run artifacts/fixture/study.json artifacts/calibration
.venv/bin/python -m quiblet.learning status artifacts/calibration
PYTHONPATH=. .venv/bin/python tests/learning_worker.py \
  artifacts/calibration/jobs/fit/update/checkpoint.json artifacts/worker-check
```

The optional pair has three turns, 480 seconds per attempt and a deliberately short device window. It tests failure accounting economically. The final worker check is separate and deliberately uses synthetic advantages and a synthetic label boundary to exercise both optimizers even if the pair ties. Use the standard configuration for research. Keep these disposable adapters separate from real studies.

### Register data before sampling

Use [prepared cases](cases.md). Register every related lineage and mechanism in a single split before creating variants. A training or development panel needs new independent questions, disjoint from qualification, public practice, verification and the original private check. Never repurpose the private check as a reward panel. Panel validation compares IDs, families, normalized prompts, available source identities and rendered tokens. Researchers must also review semantic duplicates and lineage labels. Final entries contain metadata only and are inaccessible to training.

For a causal pair, prepare a JSON list of additional labeled rows in suite format. The existing contract applies. The following example permits no stable damage. Choose this bound before collection.

```sh
.venv/bin/python -m quiblet.learning.cases data/generated/example/update \
  artifacts/independent-train.json --split train --rows examples-train.json --max-stable-damage 0
```

For catalog cases supply `--screen PATH --contract FILE` in place of `--rows`. Use a separate completed screen with `profile.learning_split` declared before preparation. Only its development partition provides independent measurements. Catalog qualification checks both original public endpoints, including sufficient independent families, before investigator or control runs. Full live catalog parity remains to be demonstrated on a new case.

Combine each command's printed fields with `id`, `family`, `lineage`, `mechanism` and `kind` (`natural` or `constructed`). Save the objects in `{"version":1,"cases":[...]}` as `registry.json`. Final objects use these labels plus `"split":"final"` and no paths. The generated calibration registry shows the exact shape. Never include API keys in the registry, config or study.

### Declare the work

Study paths resolve relative to the JSON file. The example below assumes a file at the checkout root and registered cases named `train-a`, `train-b` and `dev-b`. The two teacher objects are symbolic references in this example. Replace each string with a complete inline object as described below. The calibration generator writes a directly executable plan with a scripted teacher.

```json
{
  "version": 1,
  "model": "data/cache/investigators/bonsai-2.5-27b-mlx",
  "config": "configs/investigator_bonsai_from_scratch.json",
  "cases": "registry.json",
  "wall_seconds": 7200,
  "max_turns": 12,
  "jobs": [
    {"id":"frozen","kind":"evaluate","case":"dev-b","seed":501,"policies":["base"]},
    {"id":"demo","kind":"teach","case":"train-a","teacher":"DEMONSTRATION"},
    {"id":"first","kind":"sft","examples":["demo"]},
    {"id":"fork","kind":"prefix","case":"train-a","policy":"first","turns":4,"seed":31},
    {"id":"correction","kind":"teach","case":"train-a","prefix":"fork","teacher":"CORRECTION"},
    {"id":"fit","kind":"sft","examples":["demo","correction"]},
    {"id":"rl","kind":"rloo","policy":"fit","pairs":[
      {"case":"train-a","prefix":"fork","seeds":[101,102]},
      {"case":"train-b","seeds":[103,104]}
    ]},
    {"id":"matched","kind":"refit","policy":"fit","source":"rl"},
    {"id":"software","kind":"controls","case":"dev-b"},
    {"id":"dev","kind":"evaluate","case":"dev-b","seed":501,"baseline":"frozen","policies":["base","fit","matched","rl"]}
  ]
}
```

- A scripted teacher is `{"provider":"scripted","actions":[...]}` with real native tool arguments. A single action might be `{"action":"test","strategy":"repair.py","limit":2}`. The example [fixture](../tests/learning_fixture.py) writes, tests and selects a strategy. Corrections begin after the last committed student turn. The teacher never labels the student prefix.
- SFT starts at base unless a supervised parent is specified. The example fits the mixed corpus from base to avoid counting the first demonstration twice. Weight unique actions equally within each case, then give cases equal mass. Prompts, observations, failed tool actions, the artificial thinking closure and padding receive zero supervised loss. Only independently successful submissions supply labels.
- Prefix jobs save the actual mutable files and action history. Both students branch from the untouched snapshot. A separate copy goes to the teacher. Old development logs cannot enter this path. An exhausted or unusable prefix skips its dependents. Fresh arms have distinct seeds, matching first prompts, identical remaining budgets, a clean target and the same policy. Wall-clock time can change subsequent observations.
- An initial `evaluate` job with just `["base"]` records a clean frozen attempt. A later evaluation can cite it by `baseline` within the same registered study. Case, seed, policy, evidence, budget and first prompt must match. Charge the original cost once. A reused start adds no sample.
- The default `min_informative_cases` is 2. Require eligible pairs with different rewards on at least two distinct training cases and states. Otherwise the RL job keeps the parent. More seeds on one case cannot satisfy this check. Two cases are a pilot safeguard, far too few to establish transfer. Only the disposable single-case fixture explicitly requests 1.
- RLOO takes one update per fresh batch. The fixed default divisor is 2 × eligible pairs × 1,024. The first supervised policy is the KL reference. Additional RLOO jobs can consume the previous RL checkpoint with new draws. Defaults are rank 8, Adam, SFT rate 0.0001, RL rate 0.00001, norm clip 1, KL coefficient 0.001, one SFT epoch and eight supervised positions per chunk. Override in `settings` using [the actual defaults](../quiblet/learning/plan.py). These are starting choices.
- The `refit` control starts at the same parent and uses verified student successes from those exact pairs. It learns the tool-call suffix through EOS using saved residuals. Record its own optimization time and number of labels. It shares rollout data with RL, so count collection once for the study and charge it to both methods when comparing standalone cost.
- Inconclusive or interrupted arms exclude the pair. A policy stop without submission scores zero. A tied batch or empty refit keeps the parent and records an alias. Evaluation skips duplicate weights. A worker fault cannot supply a negative reward. Investigate it before continuing. Controls measure unchanged weights via a nonempty identity patch, full rollback and the best public blend from 25%, 50% and 75% reference weights. Published methods and a larger method search remain separate experiments.

### Run and supervise

```sh
.venv/bin/python -m quiblet.learning check study.json
.venv/bin/python -m quiblet.learning run study.json artifacts/study
.venv/bin/python -m quiblet.learning status artifacts/study
```

Use the status command from another terminal. It reports committed results, the active job, recorded token and time totals, peak allocation and reward differences without displaying the conversation. The host can create `artifacts/study/PAUSE` for a clean pause after a committed turn or job. Remove that marker and rerun the identical command. Use `STOP` for hard cancellation. In-flight work may need manual reconciliation. Never erase an uncertain paid request to force another attempt.

The study records source hashes, input identities, individual job intents, sessions, grades and optimizer state. Resuming verifies prior progress against the job chain, session and grade receipts, sealed pauses and complete checkpoints. Interrupted local checks are preserved before a fresh local retry. To extend a **finished** queue, append jobs to the same plan and pass `--append-jobs` once. The existing job list, source, study settings, model and registry must match. This lets a supervised checkpoint produce new student draws after review. Register any adaptive extension and avoid repeatedly tuning on development scores.

See `jobs/ID/update/checkpoint.json` for the adapter, optimizer, checksums, gradient and drift diagnostics. Use `study.json` for comparisons and exclusions. For a pooled analysis, pass a JSON mapping from each policy name to its list of assessment file paths to `.venv/bin/python -m quiblet.learning.evaluation arms.json pooled.json --baseline base`. Use matched case and seed sets. Inspect both case-mean differences and leave-one-related-group-out sensitivity. Keep actual elapsed time including pauses separate from recorded worker time.

### Optional hosted teacher

Hosted teaching supports the standard workspace only. The guided edit workspace requires scripted lessons.

Only after permitted use, public-data export and the remaining project budget have been approved, supply an inline teacher object with `provider` set to `openai`, `model` set to `gpt-6.2-sol` or `gpt-6.2-astra`, `effort`, `max_output_tokens`, `budget_usd`, `budget_eur`, `eur_per_usd`, `overhead_factor` and `prices_valid_until` (UTC date, at most seven days ahead). Both budget values are total caps for the shared teacher ledger after subtracting spending elsewhere. Ledger spending is deducted automatically. Recheck [pricing](https://developers.openai.com/api/docs/models/gpt-6.2-sol), [cache charges](https://developers.openai.com/api/docs/guides/prompt-caching), currency conversion, taxes and the [applicable agreement](https://openai.com/policies/services-agreement/) before authorizing a pilot.

Set `OPENAI_API_KEY` only in the launching environment and add `--allow-paid-teacher` to the run command. Hosted calls use a filtered view of public training observations and workspace code. The key stays out of worker environments and artifacts. The [broker](../quiblet/learning/teacher_api.py) counts tokens, reserves the worst case, records usage in `artifacts/teacher-ledger.jsonl` and refuses uncertain repeats. A network failure after dispatch requires matching the recorded client request ID with provider records before any further calls. Simulated transport tests cover cancellation, budget and ledger failures. No live request has been made.

Keep the ledger together with `artifacts/teacher-ledger.jsonl.head`. The latter records a count and checksum to detect dropped transactions, including loss of an entire paid request. An inconsistent pair blocks dispatch. Loss or rollback of both files together cannot be detected locally. Reconcile with provider records before resuming after any restore. Identical settled requests are deduplicated across jobs and studies.

If reviewed prices expire during an unfinished study, leave its plan intact. After rechecking the rates and obtaining renewed authorization, pass `--renew-teacher-terms terms.json` alongside the paid flag. The file must contain exactly `prices_valid_until`, `eur_per_usd`, `overhead_factor`, `budget_usd` and `budget_eur`. Both caps must be at or below their registered values. The renewed terms apply to the current invocation and are recorded with each reservation. They cannot change the model, reasoning effort or generation limit.
