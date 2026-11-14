# RL for executable neural-model investigations

## Goal

Train a small pretrained LLM with RL to become a capable neural-model researcher:
identify recurring problems, choose investigative approaches, research and build
reusable tools, and verify useful repairs to unwanted learned behavior. Measure whether
training improves this capability, whether it transfers to unfamiliar failure
mechanisms and model lineages, and whether the complete system earns its cost
against strong conventional methods.

This is an ambitious engineering and post-training project. Actual model
improvement, concrete metrics and a distinctive contribution matter. Established
architectures and training methods are appropriate. Generic fine-tuning, agent
orchestration or weight editing alone would not establish the contribution.
Originality and complete-budget feasibility remain to be established.

Pursue originality through a specific useful capability and an experiment that
distinguishes it from the closest existing methods. Use the coding agent to build
substantial, complete milestones. Research should inform design and execution;
its depth should match the decision, and progress should be judged by working
behavior and meaningful results.

## Target capability and current evidence

The scope is unwanted **learned behavior** and useful changes to target weights.
Model-update regressions are the first development cases. Runtime/inference
software bugs are outside the clarified direction. Mechanistic explanations
matter when their predictions can be checked and improve intervention decisions;
an influential layer is not automatically defective.

The investigator should identify recurring problems, choose its approach,
research existing methods and create reusable tools when useful. Its research
method remains open; independently checked recovery and preservation define the
outcome. Established editors, optimization and gradients are valid starting
points and strong conventional comparisons, not a mandatory workflow.

The completed studies built real target loading, intervention, checking and
replay, and measured conventional repairs on text and vision targets. Some direct
weight repairs pass the development checks; others recover errors but cause new
ones. Fixed-pool example selection is no longer the main RL objective. Those
narrow comparisons do not evaluate the broader researcher. Full evidence,
failures, data-overlap corrections and costs remain in
[stage 2](02-cases-and-environment-research.md).

The completed engineering milestone is an open Python research workspace: actual
target weights, ordinary numerical libraries, self-authored reusable code,
public-source research and iterative execution. A tested strategy produces
parameter data that the model must explicitly select before independent checking.
The local Qwen runtime is integrated and tested. Its supervised development
episode ended without a tested strategy after repeated non-updating computation.
The new full-visible-pool conventional patches recovered errors but failed
independent preservation checks; the unchanged control abstained. Fresh replays
and the corrected artifact audit pass. Earlier
investigator trials, host-selected artifact results and interface corrections
remain in [stage 3](03-model-research.md). No investigator is selected for training,
no SFT/RL has run, and current cases are exposed development material rather than
protected final evaluation.

Open research agents and reusable tools already exist. The candidate contribution
is a small trained investigator that learns useful research decisions, transfers
them to unfamiliar failures and model lineages, and earns its complete cost
against strong software and frozen/SFT investigators. Compare trained and frozen
weights with the same tools and external library to separate parameter learning
from accumulated code or notes. The closest work, alternatives and distinguishing
experiment are in [stage 1, section 15](01-capability-research.md#15-open-neural-model-research-workspace).
Originality, a suitable training population and learning feasibility remain
unproved; an untrained investigator need not already beat every baseline.

The user prefers capable local models used sequentially; paid inference must
justify its added capability. The earlier four-request 35B/397B comparison was
approved up to $1 and then deferred, with no key configured or requests sent.
Keep that approval recorded but do not reactivate the paid comparison for the
current milestone. Paid charges remain $0; substantial training is unauthorized.

## System

There are two distinct roles:

- The **investigator** is the pretrained model whose experimental strategies we
  would improve through SFT/RL.
- The **targets** are models being investigated. Reference and changed checkpoints
  may be available when appropriate. An investigation may produce a repaired
  target, independently of improvements to the investigator itself.

The investigator receives the outcome contract, permitted model/checkpoint
information, development examples and a small toolbox. Its Python workspace
supports inspecting and changing target weights, creating experiments and tools,
consulting sources, and choosing later work from observations. Ordinary numerical
libraries and existing repair methods are available starting points, not a menu
of the only allowed methods. Self-authored code can be saved and reused across
investigations. Execution permissions and resource limits constrain the workspace;
the scientific approach remains the investigator's choice.

Assess the intended complete investigation loop: the investigator can execute a
program, receive errors and permitted experimental observations, inspect them,
revise its work and choose a final strategy. A one-shot code-generation failure
does not establish inability to investigate with feedback. Prioritize demonstrated
capability; report inference time and memory separately instead of imposing an
arbitrary equal generation quota. Stop clear repetitive loops promptly, preserve
failed work, and keep independent CHECK results outside all revision feedback.

Conventional software loads targets, runs experiments, applies interventions,
enforces limits, resets state and preserves replayable results. Keep execution
and checking separate from investigator training and final evaluation. The
investigator cannot modify the checker or access hidden causes, known oracle
reproductions or reserved answers. Submit immutable parameter data for independent
reload and checking through the original target architecture. Research code must
not execute inside the final checker or redefine its outcome measurements.

An independent checker evaluates the declared outcome on separate examples.
For selective repair, success requires recovery of the affected capability,
preservation of useful adaptation, and satisfaction of specified side-effect
and resource constraints. Reverting all adaptation is an essential baseline;
it is not a useful selective repair when it discards the required gains.

For diagnosis or explanation testing, define success through independently
checkable predictions, discriminating experiments or reproductions. A convincing
description, activation correlation or influential-layer ranking alone does not
establish a correct explanation. Include healthy controls, justified abstention
and cases without an acceptable repair.

## Learning, comparisons and coordination

Select the investigator through actual development-case competence and complete
cost measurements. Choose the training method after establishing reliable rewards,
consequential choices, an adequate case population and feasible complete costs.
A pretrained investigator need not already outperform conventional software.
An SFT interface warm-up may help and must remain a separate
comparison. Small probes are feasibility checks; the intended result is a complete
system with demonstrated learning and a rigorous evaluation.

The proposed learning loop samples strategies, executes investigations, scores
independently verified outcomes and costs, and updates the investigator's weights.
A run's research, tool creation and revision change its working strategy; RL across
runs changes the investigator's parameters. Persistent code and notes provide
another learning channel. Version them separately and compare frozen and trained
weights using the same library before attributing improvement to RL.
A repair reward must enforce preservation constraints. Rewards must not favor
plausible narratives, arbitrary tensor-corruption labels or discarded adaptation.

Compare strong task-appropriate conventional methods with frozen, SFT-only and
RL-trained investigators. Candidate conventional baselines include systematic
differential tests, attribution-guided investigation, interpolation/rollback,
greedy or Bayesian search, established repair methods and simple learned
controllers. Select and tune the relevant methods fairly. Match information and
total budgets, including training, inference, target execution and tuning. Give
conventional methods the search budget saved by avoiding model overhead.

Later, workers using one shared trained investigator could share hypotheses,
evidence and execution checkpoints. Compare coordination with equally many
independent workers at the same aggregate cost. Coordination is a separate
question; more workers can multiply target GPU costs.

## Evidence, generalization and resources

- Define success criteria, permitted interventions, observation access, resets,
  replay and execution bounds before scoring investigations.
- Measure useful verified outcomes per total cost, investigator learning,
  reproducibility, false positives and transfer. Report target recovery and
  retained adaptation separately when repair is part of the task.
- Split mechanisms, task families and checkpoint/training lineages before creating
  related variants. Preserve a final evaluation set; freeze methods and main
  comparisons before access. Renamed copies do not establish transfer.
- Use natural failures and constructed cases with clear provenance and separate
  reporting. Do not manufacture an AI advantage through weak comparisons, extra
  compute, memorized cases or artificial fault labels.
- Preserve exact configurations, seeds, versions, data/checkpoint identities,
  interventions and raw outcomes. Report null results and limits honestly.
- The initial budget is USD 100 total, subject to the standing EUR 100 total
  ceiling, including evaluation, overhead and failures. Paid resources and
  substantial training require explicit authorization. Profile complete episodes
  and training workloads first; target experiments may require GPU compute too.

Stages 1–3 currently inform each other. The working investigation/checking system
and exposed development cases establish integration and limited repair evidence;
they do not establish investigator learning or transfer. Build an adequate case
population with separated model/training lineages before committing to training
and reserved evaluation. Historical inference-branch results cannot substitute
for weight repair or investigator learning.

## Six-stage plan

1. **Choose the target capability.** Investigate the actual problems, broad versus
   specialized investigation, related work and possible contribution. Compare
   learned behavioral repair and mechanistic explanation testing. The earlier
   inference-diagnosis alternative is outside the clarified scope.
   Define useful outcomes, why learning might help, strong alternatives and
   distinguishing experiments. Stage document: docs/01-capability-research.md.

2. **Find reproducible cases and practical interfaces.** Identify suitable target
   models/checkpoints, genuine failures, healthy controls and independently
   checkable outcomes. Establish permitted observations, interventions, resets,
   replay and affordable execution. Prepare training/validation/reserved groups
   early. Case evidence may revise stage 1. Stage document:
   docs/02-cases-and-environment-research.md.

3. **Select a capable, affordable investigator.** Compare pretrained candidates
   on development investigations and measure complete inference and training
   costs. Select the model and stack through evidence; the smallest model is
   not necessarily cheapest per useful result. Stage document:
   docs/03-model-research.md.

4. **Train and evaluate the investigator.** Research the reward, curriculum,
   data and algorithm, then complete execution/checking and conventional baselines.
   Establish a tiny learning probe before a bounded RL study. Compare frozen,
   SFT-only and RL investigators using validation cases. Stage document:
   docs/04-training-research.md.

5. **Build and evaluate coordinated investigation.** Research useful work division,
   evidence sharing and checkpoint reuse, then compare coordinated and independent
   workers under the same total cost. Stage document:
   docs/05-coordination-research.md.

6. **Run reserved final evaluation.** Freeze selection rules, methods and main
   comparisons, then evaluate on reserved unfamiliar mechanisms and model lineages.
   Report verified outcomes, learning, transfer, costs and failures. Stage document:
   docs/06-evaluation-research.md.

## Documentation workflow

When a stage starts, create its numbered research document directly inside /docs.
Research the important questions deeply before committing to implementation.
Record alternatives, primary sources, evidence, decisions, uncertainty and the
proposed experiment. Then implement and verify where appropriate, recording
material results in the same document.

Stages 1 and 2 can inform each other. Small investigative probes and a minimal
execution interface may be needed before training. Keep the end-to-end objective
in view: isolated component successes are not the final achievement.

Once the initial capability and cases are supported, the first engineering
milestone should connect target loading, an adaptive investigation, permitted
interventions, independent checking, recorded outcomes and a conventional baseline
in one working flow. Use the resulting evidence to improve and extend the system.
Small probes feed this milestone; they do not each need a separate planning cycle
or report. Research and implementation can progress together within a stage.

Read the closest relevant literature to resolve concrete choices and assess the
proposed contribution. When an implementation or experiment would answer the
remaining question better, carry it through. Broaden the review when findings
materially change the design. Keep documentation focused on decisions, evidence
and results; additional process must justify the work it enables.

Keep the plan here and a brief, flexible status in docs/next_task.md. Create no
future-stage placeholders, duplicate reports or routine diaries. Revise decisions
when evidence warrants; keep designs minimal and the scientific contract intact.
