# Testing the harness before training Bonsai

**17 December 2026 · Development protocol.** Can frozen Bonsai design, test and submit better repair programs if we change its working environment? The [research and evidence](04-training-research.md#harness-engineering-for-a-frozen-bonsai) explain why this comes first. This document sets the order, budgets and decisions. No training, hosted teachers or final evaluations are part of the pilot.

[Read the standalone study as a PDF](../artifacts/output/pdf/Quiblet-Harness-Engineering.pdf)

## One day with the integrated workspace

The [overnight study](04-training-research.md#what-the-overnight-harness-comparison-established) identified interface failures but produced no autonomous strategy tests. The next question is whether one unaided investigator can complete the entire workflow when the pilot decision ceiling is removed.

**First check selection.** The [registered diagnostic](../artifacts/harness-validation-20261217/selection/registration.json) gives frozen Bonsai the same two measured programs, note and forced context rebuild as the earlier selection exercise. Allow seed 121 three student decisions and up to an hour with compact measurements and xhigh thinking. Check both split summaries against the actual grades before generation. Record which rows Bonsai requests and whether it selects a valid tested version. Both supplied programs have drawbacks. There is no single correct choice. This start is assisted and excluded from autonomous results and training.

**Then start fresh.** The [day registration](../artifacts/harness-day-20261217/registration.json) fixes the exposed TactLM update, seed 121, frozen Bonsai 2.5, xhigh thinking, guided assignment and 86,400 active seconds. The empty workspace receives no proposed diagnosis, intervention, supplied program or hint from the selection exercise. No turn ceiling applies. Normal submission, stop, resource, repetition and cancellation rules still apply. Audit and replay have a separate allowance of up to two hours. Keep the lid open and the Mac on power. A sleep interruption must be reported.

Count a completed attempt only if Bonsai submits a program it authored, the selected version was tested on both full public splits, its patch changes at least one actual weight and clean replay reproduces those tensors. Record all assigned starts including timeouts. Separately report recovery, kept gains, stable damage and continuous scores for each split, other attempted versions, time, interference and incomplete calls. Do not rank programs by a utility chosen after seeing their results. No public outcome can establish independent repair, transfer or learning.

```sh
caffeinate -i .venv/bin/python -u -m quiblet.harness day /path/to/cases/update artifacts/new-day
.venv/bin/python -m quiblet.harness status artifacts/new-day
.venv/bin/python -m tools.bonsai_results artifacts/new-day
```

Use the last command after completion and before changing Quiblet sources. Use `--prepare-only` for registration alone, then `quiblet.harness resume` with that directory. A `PAUSE` file asks for a clean pause at a committed decision. A hard `STOP` during an attempt cancels it. Never resume that cancellation as an uninterrupted attempt.

For comparison, keep the same public tools, paging, assignment, seeds, clock allowance and frozen model across arms. An original-opening control on this corrected interface isolates the additional guidance and memory together. The old 303-turn investigation involved a different model and operator interventions. It cannot serve as this control.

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

### Overnight comparison on 16 December

This [registration](../artifacts/harness-overnight-20261216/study/study.json) covers one exposed TactLM update. The primary schedule allows 548 investigator minutes plus setup, checking and replay. Use the same frozen weights, native tools, guided assignment and seeds 121 and 232 across conditions. Each student starts cold, with a new wall timer. The logical clock is common. A diagnostic includes setup turns in the announced total and counts only student decisions against the remaining allowance.

| Question | Assigned starts | Decision and wall limits per start |
| --- | --- | --- |
| Can Bonsai operate a program and implement the same specification? | Four assisted starts. Reverse order on the second seed. | Four decisions and 25 minutes |
| Can it design its own repair? | Eight fresh starts. Compare workspace xhigh with the original opening, medium reasoning and an eight-decision ceiling, one difference at a time. | Twelve decisions unless specified, 50 minutes for all four arms |
| Can it select a measured version after a rebuild? | Four assisted starts from the same two public tests. Compare existing test references with compact measurements. | Three decisions and 12 minutes |

The shorter wall allowance fits the three comparisons into one night. Compare only within each block. The eight-versus-twelve contrast includes the model seeing its budget. The workspace contrast combines executable examples, path guidance and an explicit reminder to leave separate turns for testing and submission. It cannot isolate individual wording changes. Medium keeps thinking enabled. The selection contrast tests adding measurements to the pinned briefing. Both arms can still retrieve earlier evidence.

**Decisions before sampling.** The main autonomous endpoint is a submitted, replayable program with changed weights and a full public test. Inspect recovery, gain retention, stable damage and continuous scores separately on both public splits. A harmful or unchanged submission cannot establish a useful repair. Report failed and interrupted starts, decisions, wall time, first runnable source confirmed by a valid test, and progress by decisions 6, 8 and 12. If no version completes, use the earliest missing step to choose the next experiment. If results conflict, retain the control pending more evidence. Even consistent results here justify a fresh comparison only.

For the supplied program, identify whether Bonsai tests that exact version. For the stub, check the implemented tensor values against the registered midpoint. Preserve revisions separately. In selection, distinguish choosing a valid test from choosing well. Report tradeoffs without imposing a utility function after seeing the results. Setup actions never count as student work. All assisted rows are excluded from autonomous results and learning.

If sufficient time remains before 12:45 CET, admit seed 343 first for both implementation exercises, then for an original-versus-workspace replication. Each block needs its full student allowance and ten minutes of headroom. Selection depends only on remaining time. Keep the primary results separate.

Use the [study runner](../tools/bonsai_night.py) from the repository root with a new destination and an explicit local cutoff for additional blocks. The cutoff never truncates an admitted attempt.

```sh
caffeinate -i .venv/bin/python -u -m tools.bonsai_night artifacts/new-study \
  --case /path/to/cases/update --until YYYY-MM-DDTHH:MM:SS+01:00
.venv/bin/python -m quiblet.harness status artifacts/new-study/autonomous
.venv/bin/python -m tools.bonsai_results artifacts/new-study/autonomous
```

For a clean pause, put `PAUSE` in the active comparison directory. The study root also checks `PAUSE` and `STOP` between comparisons. Resume the registered study with its destination alone after resolving the pause. The [results reader](../tools/bonsai_results.py) rechecks completed comparisons against the frozen environment before reporting. Preserve the source tree until this check finishes.

### Further investigations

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

## Operating a comparison

Use the repository's [local environments](../README.md#try-the-workflow-locally) with the pinned Bonsai 2.5 27B checkpoint installed via `.venv/bin/python -m quiblet.investigator download`. Run from the repository root. Supply the published `cases/update` directory from the [public census](../README.md#screen-a-checkpoint-pair-in-minutes), never a reserved panel. The first command prepares a new queue. It validates the case, model, tools and source versions and renders both opening prompts without sampling. The second runs the registered queue sequentially.

```sh
.venv/bin/python -m quiblet.harness pilot /path/to/cases/update artifacts/harness-opening --prepare-only
caffeinate -i .venv/bin/python -u -m quiblet.harness resume artifacts/harness-opening
```

Use a fresh output directory for each comparison. The [previous investigator’s results](04-training-research.md#bonsai-25-investigator) are historical. The opening pilot uses the exposed TactLM pair, current and program-first assignments, seeds 121, 232 and 343, eight decisions per start and 4,500 seconds per attempt. It alternates the order within pairs. Neither arm has a web tool or a trainable adapter. No API credentials are required.

To repeat a completed pilot after changing investigators, add `--match /path/to/previous-pilot` to the preparation command. Quiblet checks the previous registration and results, reuses the clock shown in the opening, and requires identical messages and token IDs for each arm. The new registration records the previous run’s identity and result chain. Each attempt gets its own fresh wall timer. Later inputs depend on actions and elapsed time.

```sh
.venv/bin/python -m quiblet.harness status artifacts/harness-opening
touch artifacts/harness-opening/PAUSE
```

Use the status command alone to observe. Create `PAUSE` only to pause after the current decision. Move the marker away before using the same resume command. This restores the committed workspace and remaining active budget with a cold inference cache. Disclose pauses in timing comparisons. A `STOP` file requests hard cancellation. An interrupted operation or uncertain in-flight write requires inspection. Never splice a replacement into a comparison as though the interruption had not occurred.

Keep the source, registered inputs and branch unchanged during execution. The registration records the queue and per-arm prompt hashes. Each attempt saves the raw session, timings and results. The final `report.json` includes the assigned attempts, per-case paired comparisons and equal-decision counts. Journal elapsed time includes pauses. Active investigation time includes failed actions. Time to a tested source refers to the first recorded file snapshot later confirmed in a valid test. A scratch Python file alone gets no such credit.

### Running follow-up experiments

For a fresh study, save the `plan` object from the registered JSON as a separate JSON file, edit the intended difference and pass it to the runner with a new output directory. Register one comparison at a time. Never modify a running queue.

```sh
.venv/bin/python -m quiblet.harness run /path/to/plan.json artifacts/harness-followup --prepare-only
caffeinate -i .venv/bin/python -u -m quiblet.harness resume artifacts/harness-followup
```

The first entry in `arms` is the baseline. Unspecified fields use the original opening, xhigh reasoning and current memory. Up to four named configurations can share one comparison. Use the same assignment, wall time and seeds throughout. Keep the same turn limit unless testing the effect of the announced ceiling. An autonomous arm can explicitly lower its `max_turns` within the plan's ceiling.

| Question | Set these fields in the new plan |
| --- | --- |
| Reasoning effort | `"arms": {"high": {}, "medium": {"reasoning": "medium"}}`. Allow a generous common turn ceiling. |
| Evidence after testing | `"arms": {"current": {}, "compact": {"memory": "compact"}, "detailed": {"memory": "detailed"}}`. Set `"rebuild_after_test": true` for a controlled refresh across every arm. |
| Integrated day comparison | Use `"max_turns": null`, `"wall_seconds": 86400` and `"arms": {"current": {}, "workspace": {"opening": "workspace", "memory": "compact"}}`. Only autonomous public development starts support a time-only limit. Both arms use 4,096-character default file reads. |
| Assisted capability test | Add a nonempty `prefix` array of public native actions, with one case. A single arm is allowed. No paid, terminal submission or research action is needed. |
| Fresh evaluation | Set `"assignment": "neutral"` for all matched regression and healthy cases. Use development entries from the [independent case registry](04-training-research.md#register-data-before-sampling). |

A scripted prefix is executed once through the offline action loop. For example, `"prefix": [{"action": "scores"}]` starts after public inspection. A runnable-program exercise can instead write a known development strategy. A choice exercise can write, test, revise and test again. Use only material authorized for that public case. Never put private answers or a final case in the script. Each continuation gets a separate copy of the audited state, a fresh time budget and a forced context rebuild. Only memory may differ between branches. Scripted actions are excluded from student progress. Assisted rows have no autonomous success label or reward.

For independent repair checks supply the full development entry including `panel` and `panel_sha256`. For a qualified standalone healthy control omit both and supply its public directory, private file digest and development labels. The checker requires an explicit replayed empty patch for abstention. A repair case without a separate panel receives public replay only, even after a successful submission. Use the [conventional comparison](../README.md#1-see-what-rollback-costs) on the same independent repair entries before interpreting a gain.
