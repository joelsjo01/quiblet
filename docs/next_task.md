# Next experiment

**18 December 2026.** The [24-hour public run](04-training-research.md#decision-after-the-full-day) finished at the deadline with 441 completed decisions, no formal test and no submission. The completion audit passed. The integrated workspace is the standard for matched investigator comparisons. Keep TactLM as exposed development evidence.

**Completed.** The [SmolLM2 candidate](04-training-research.md#smollm2-decision-on-18-december) did not qualify. Its reading-loss upper bound reached 16.20% against the 15% limit. Keep the case out of training and leave its reserved data sealed.

**Current experiment.** [Qwen3 arithmetic discovery](04-training-research.md#arithmetic-discovery-on-qwen3) uses a separate 0.6B pair. Read `artifacts/qwen3-arithmetic-20261218/run.log`, `arithmetic/summary.json` and `result.json` in that directory. Check arithmetic errors separately from formatting and truncation. No investigator optimization or API call is part of this run.

**Before learning.** Qualify two contrasting training cases and an unrelated development case with fresh panels. Freeze a joint registry. Compare unchanged weights, rollback and a public-selected blend. Collect verified corrections where the student stalls. Compare frozen, supervised, paired RL and same-draw supervised refitting. Skip RL when fewer than two training cases yield distinct eligible rewards. Keep the 1.5B benchmark on hold and final cases sealed. Hosted teaching and substantial training still need explicit authorization.

## Historical development evidence

The following investigations predate the change to Bonsai 2.5.

The [24-hour TactLM repair run](../artifacts/bonsai-qwen05b-repair-20261130/run.json) finished on 1 December with 303 turns, zero formal tests and no submission. The 14-question blend measurement was assisted. [Assignment](../artifacts/bonsai-qwen05b-repair-20261130/session/protocol-000.json)

<details>
<summary>Earlier development evidence and run links</summary>


The first 187 completed turns of this repair run were unaided and produced zero strategy tests. At the user's request, an operator interrupted generation on turn 187. Bonsai received a hint in turn 188 asking it to choose a reversible weight change, write and run a repair, and measure its effect on lost and gained public answers. Results from that point count as assisted. [Prompt containing the hint](../artifacts/bonsai-qwen05b-repair-20261130/session/protocol-188.json)

At turn 197, after further score inspection and zero repair tests, Bonsai received a second user-requested instruction to execute a weight edit immediately. Its first action attempted a 50/50 blend of the two checkpoints. The script looked up `lm_head.weight`, which shares the input embedding and has no separate entry on disk. It stopped before saving or grading a patch. [Second instruction](../artifacts/bonsai-qwen05b-repair-20261130/session/protocol-197.json) · [First repair attempt](../artifacts/bonsai-qwen05b-repair-20261130/session/action-197-000.json)

Bonsai subsequently saved a valid blend. Its first public benchmark sample contained no lost math answers. On turn 214, a third operator instruction supplied the benchmark call and the IDs of all eight lost math answers and six gained instruction-following answers in the public fit split. Bonsai ran it. The blend recovered six of the eight math losses and kept four of the six instruction-following gains. This measures a guided practice result on selected questions. [First benchmark](../artifacts/bonsai-qwen05b-repair-20261130/session/action-206-000.json) · [Third instruction](../artifacts/bonsai-qwen05b-repair-20261130/session/protocol-214.json) · [Paired results](../artifacts/bonsai-qwen05b-repair-20261130/session/public-scores/result-214.json)

The previous open investigation on this pair stopped at the user’s request at 22:41 CET on 30 November. It ended with zero strategy tests and no submission. [Previous run](../artifacts/bonsai-qwen05b-open-20261130/run.log)

The replacement for the retired Llama 3B pair is Qwen2.5-1.5B and its coding-specialized descendant. The existing suite already tests the reported coding gain and science and commonsense losses. Countdown was withdrawn because the suite has no Countdown puzzles. The replacement benchmark is on hold at the user’s request. [Target evidence](target-runs.md)

The TactLM Qwen 0.5B benchmark finished. Both checkpoints answered all 1,122 questions. After fine-tuning, grade-school math fell from 83/192 to 29/192 and following all writing instructions rose from 62/192 to 79/192. Sentence-count compliance rose from 25/46 to 30/46 prompts. Word-count compliance fell from 31/50 to 22/50. The local results rule out the planned sentence-count repair on this benchmark. [All scores](../artifacts/qwen05b-baseline/status.json) · [Length-rule results](../artifacts/qwen05b-baseline/lengths/summary.json)

Math performance depended strongly on how the question was asked. An exploratory check repeated all 54 development problems with a shorter request for the same step-by-step answer. The earlier checkpoint went from 25 to 26 correct. The fine-tune went from 9 to 22. That comparison stays outside Bonsai’s workspace. The independent follow-up includes 64 previously unscreened math problems in both wordings and 64 previously unscreened writing prompts. [Same-question comparison](../artifacts/qwen05b-baseline/math-wording/comparison.json)

On 29 November the solo Llama 1B investigation finished with an empty patch. On the private parallel-call questions the original got 0/192 correct and the fine-tune 25/192. On tool selection they got 2/192 and 132/192. The checker reproduced the unchanged fine-tune's answers exactly. The separate healthy replay stopped at the user's request. The six old target directories and their saved weight copies have been removed. [Final results](../artifacts/bonsai-llama1b-open-20261128/evaluation/summary.json)

The first broad Llama 3B benchmark finished on 29 November at 21:51 CET. Both checkpoints answered all 1,056 prompts across 15 tests. The math fine-tune gained 16 correct math answers and lost 11, going from 151/192 to 156/192. Following writing instructions fell from 143/192 to 131/192. The net math gain of 2.6 percentage points fell below the five-point change chosen before the run. Both paired intervals include zero. This screen does not establish the intended repair case. On the 64 Python tasks the fine-tune solved five previously missed tasks and broke eight previously solved ones. A separate review of the actual multiple-choice answers found that the grader mishandled common French and Spanish answer phrases. The reviewed scores were 21→27 in French, 20→21 in Spanish and 24→17 in Swedish, each out of 32. The two Qwen checkpoints are downloaded. The changed-weight SmolLM2 control matched all ten answers and 28,655,616 token scores checked. [Frozen scores](../artifacts/llama3b-baseline/status.json) · [Reading-score audit](../artifacts/llama3b-baseline/multilingual-choice-audit.json) · [Target details](target-runs.md) · [Control verification](../artifacts/smollm2-360m-control-verification/verification.json)

The 27 November Llama 3.2 1B qualification stopped before Bonsai. On 168 tool-selection questions the original scored 0 and the fine-tune 112. On 168 parallel-call questions the original scored 0 and the fine-tune 21. The expected parallel-call loss did not reproduce under this protocol. The [qualification result](../data/generated/pair-a/update/qualification-result.json) remains the record for that run. [Planned cases](target-runs.md)

The frozen suite has 336 private qualification questions, 80 public practice questions, 80 public verification questions and 384 private final questions. Each tool belongs to one split. The questions adapt public ToolACE scenarios with changed arguments and tool menus. The two checkpoints use identical settings. The local [input provenance](../data/generated/pair-a-inputs/provenance.json) records the dataset revision and suite hash. [ToolACE](https://huggingface.co/datasets/Team-ACE/ToolACE)

The standalone public benchmark finished on 27 November. Across practice and verification, the fine-tune answered 57 of 80 single-tool requests and 11 of 80 parallel-call requests correctly. The original scored zero on both. Both models’ answers are saved in the [public benchmark](../data/generated/pair-a-public/update/bundle/development-benchmark.json).

On 28 November the exploratory improvement run stopped at the user’s request after 15 hours 29 minutes. Bonsai found that Llama returned only one call on 30 of 40 two-call practice requests. It stopped before testing a weight change. The failed repair qualification still stands. [Run log](../artifacts/bonsai-llama1b-improvement-20261128/run.log)

Quiblet now appends new exchanges and reuses saved prompt state on the Mac. A replay of the 96 recorded turns reduced the input requiring processing from 1,164,427 tokens to 439,058. All 95 follow-ups retained the newest action and result verbatim. The effect on completing a repair remains unmeasured. [Context replay](../artifacts/bonsai-context-validation/trace-13000.json)

Bonsai can now read saved grades with `scores` and compare a file of replacement weights with `benchmark`. With its normal reasoning settings it correctly identified the omitted user ID on a fresh Llama practice question in three turns, with zero target generations. In a short arithmetic check it measured a patch that broke both selected answers and retrieved their grades, then kept investigating through the five-turn observation window. On a new question outside the benchmark, Bonsai wrote Python, ran the target and reported its actual answer in two turns. A full investigation is still needed to measure any effect on repair quality or time. [Usability checks and raw evidence](../artifacts/benchmark-interface-validation/summary.json)

</details>
