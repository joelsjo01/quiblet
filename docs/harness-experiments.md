# Testing the harness before training Bonsai

**15 December 2026 · Development protocol.** Can frozen Bonsai design, test and submit better repair programs if we change its working environment? The [research and evidence](04-training-research.md#harness-engineering-for-a-frozen-bonsai) explain why this comes first. This document sets the order, budgets and decisions. No training, hosted teachers or final evaluations are part of the pilot.

[Read the standalone study as a PDF](../artifacts/output/pdf/Quiblet-Harness-Engineering.pdf)

## Calendar for the 16 GB M4

Allow 7 to 10 days, subject to qualifying enough cases. Run one investigator at a time in the foreground. Budget about 45 to 60 investigation hours if most tests are needed. Completing every block at its upper limit would take 65.5 hours. Preparation, implementation, calibration, independent grading and repeats add time. Skip tests when their proposed mechanism is absent.

| Day | Decision | Local investigation budget |
| --- | --- | ---: |
| 1 | Verify the runner, checker, clocks and clean resets. Start qualifying fresh cases. | 1–2 h |
| 2 | Compare the current assignment with an earlier introduction to executable experiments. | 7.5 h |
| 3 | Isolate the first decision Bonsai cannot complete. | Up to 7.5 h |
| 4 | Test what survives a context rebuild. | 3–6 h |
| 5 | Compare medium and xhigh reasoning. | 5–7.5 h |
| 6 | Combine provisional winners and remove one change at a time. | Up to 5 h |
| 7–9 | Compare the frozen candidate with the original on fresh development cases. | 15–30 h |
| 10 | Review failures, remove unhelpful changes and decide what needs teaching. | Analysis only |

## Day 1 · Calibrate before sampling

Keep the training comparison's distinct-policy checks. A separate harness comparison fixes the model and permits only declared changes to its environment. Register versions, exact inputs, seeds, action and time limits before running. Start with equivalent cold caches, empty workspaces and clean target weights. Check that the same configuration given identical actions and clocks reconstructs identical inputs.

Use a constructed case to distinguish a known selective repair, unchanged weights, rollback, a blend, an executable but ineffective edit, a harmful accuracy improvement and a failed submission. Verify that a healthy case requires a replayable empty patch. Exercise interruptions, stale selections, changed inputs, invalid tool calls and missing evidence. A scripted solution checks the measurement system only.

## Day 2 · First live comparison

Use the existing TactLM Qwen 0.5B public case. A0 keeps the current opening. A1 brings the reusable program interface forward and asks which experiment could disprove the investigator's idea. Preserve the same public data, native tools, free Python, xhigh reasoning, explicit testing and selection. Provide no diagnosis or repair recipe.

Run three matched seeds. Alternate which arm goes first. Cap each attempt at **eight decisions and 75 minutes**, six attempts in total. Record every failure. Earlier short trials followed a supervised update and cannot serve as this baseline. TactLM is exploratory. Its public scores can locate completion failures but cannot establish independent repair quality.

| First failure | Follow-up |
| --- | --- |
| Neither arm authors a runnable method | Isolate design, code and execution separately. |
| Source exists but remains untested | Check remaining time, failed writes and the cost of testing. |
| Experiments run but selection fails | Check version identity and evidence after context rebuilds. |
| Submissions improve but useful gains disappear | Reject the apparent improvement and examine candidate choice. |
| Both arms already finish reliably | Prioritize independent quality and cost. |

## Days 3–5 · Isolate the limiting decision

**Capability ladder.** Begin near the end. Supply measured candidates for selection, a runnable program for revision, a specified intervention for implementation, then a measured regression for design. Compare against a fresh autonomous start. Concentrate repeats at the transition where performance falls. Label all supplied states as assisted diagnostics and exclude them from autonomous results and training comparisons.

**Context reconstruction.** Hold an investigation state fixed with a failed experiment, a promising candidate, a damaging alternative, modified source and unresolved uncertainty. Force reconstruction. Compare current memory, compact measured outcomes and fuller relevant history that fits. Check exact measurements, stale source recognition, justified retesting and the next decision. Continue isolated copies from the same state on equal budgets. A post-test memory change must leave earlier prompts identical under recorded clocks.

**Reasoning effort.** Start fresh runs with medium and xhigh, with thinking enabled and equal wall budgets. Give both a common generous turn ceiling. Compare outcomes per hour and progress at equal decision counts. Separate loading, prompt processing, cache restoration, generation, reconstruction and tool time where observed. Do not equate time to first token with pure prefill.

## Days 6–10 · Challenge and freeze the candidate

Combine only useful changes. Remove one at a time to expose interactions. Challenge the combination with interrupted work, bad paths, failed Python, stale test numbers, context loss after discovery, insufficient evidence and attractive but damaging edits. Keep the simpler version on a tie.

Freeze the candidate before testing two natural regressions, two constructed regressions with distinct mechanisms and two healthy updates. Use two seeds, two harnesses and 75 minutes per attempt. Twelve matched pairs cost up to 30 hours. One seed per case is an interim diagnostic only. Qualify gain and regression first. Use separate families for qualification, practice, public verification and independent checking. Assign lineages and mechanisms before making variants. Keep the 1.5B benchmark on hold and all final panels sealed.

Use the same neutral wording on healthy and matched regression starts. Report blind discovery separately from guided repair. Compare unchanged weights, rollback, public-selected interpolation and applicable conventional selective restoration under equivalent total budgets. Replay the selected source from clean inputs. Report natural and constructed outcomes separately, clustered by independent lineage. Six cases support a provisional decision at most.

## Scorecard and adoption

The primary measure is **independently verified selective repairs per assigned start** under registered preservation, recovery, damage, critical-item and resource limits. Report correct abstention separately. Keep timeouts in the denominator and identify infrastructure failures. Missing evidence is inconclusive. An increase in submissions cannot excuse more damage.

Track time to source, valid execution, first test and selected version, distinct measured edits, repeated unchanged reads, errors, rebuilds, tokens, cache reuse, memory and elapsed cost including failures. These measurements carry no reward. Exploratory targets are 30% earlier executable strategies, 50% fewer unproductive repeated observations and twice as many formal tests when the baseline permits a ratio. Compare absolute differences at zero.

Retain a candidate only with credible independent improvements on multiple unrelated updates, no new healthy-control failures, preserved limits and acceptable cost. Otherwise keep the baseline and record what remains uncertain. Use the resulting failures to decide which skills warrant supervised examples. Defer automated harness search, continuous reviewers, parallel investigators and substantial reinforcement learning until a reliable single investigation is established.
