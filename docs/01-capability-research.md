# Stage 1: capability and contribution

Research date: 2026-11-11; evidence update: 2026-11-14. The original stage 1
decision below is retained. Stage 2 has since implemented and measured conventional
investigations across three updates. Its contrast-transfer comparison rejects
ordering verification of an already fitted repair portfolio as the primary RL
objective for those cases: no successful checked repair and no useful advantage
over cheap conventional verification. This reopens the capability choice before
investigator selection; learning earlier experiment/candidate construction remains
untested. See [the stage 2 decision](02-cases-and-environment-research.md#decision-and-next-substantive-work).
The inference direction in section 13 is superseded by the user's clarification:
the intended problem is unwanted **learned behavior**, repaired by changing the
target's weights. Section 14 records the subsequent repair studies. The user's
latest clarification restores the broader investigator objective: learning to
identify recurring problems, choose approaches, research and create reusable
tools. The current direction and distinguishing experiment are in
[section 15](#15-open-neural-model-research-workspace).

## 1. Decision and intended contribution

Select **adaptive investigation and selective repair of behavioral regressions
introduced by model updates** as the primary capability for case development.
The investigator should construct executable experiments, use observations to
choose subsequent tests and interventions, and return a repair only when it has
evidence that the repair preserves the update's required benefits. It may also
return a supported diagnosis or report that it found no acceptable repair within
its budget.

The research question is:

> Can reinforcement learning teach a small pretrained language model to generate
> reusable, observation-dependent investigation programs that achieve more
> independently verified selective repairs on unfamiliar update failures per
> total cost than strong conventional repair methods and equally resourced
> frozen or supervised investigators?

This is a capability choice and a falsifiable research proposal. It is **not yet
an originality claim, an affordability result, or evidence that RL will work**.
At this original decision, no target or investigator experiments had been run.
Stage 2 must establish
reproducible cases, useful conventional-baseline headroom and complete execution
costs before this choice becomes a training commitment.

The proposed contribution has three connected parts:

1. A trained investigator that learns experimental decisions across cases:
   which behavioral contrasts to construct, which internal measurements are
   worth their cost, which intervention family to pursue, and when to stop.
2. Executable procedures that remain useful when frozen and reused with fresh
   observations, including on unfamiliar mechanisms and checkpoint lineages.
3. Evidence that this learned investigation produces better useful outcomes
   than direct numerical optimization, fixed procedures and simpler learned
   controllers under matched information and complete costs.

Each part needs evidence. A successful target edit alone establishes none of
the investigator-learning, strategy-transfer or economic claims. Conversely,
investigator improvement that produces no useful target outcome falls short of
the system objective.

Use mechanistic explanation testing as a separately checked component of these
investigations: require testable intervention predictions when an explanation
is claimed. Retain silent inference diagnosis as a serious alternative if
repair cases prove unsuitable. Begin with a specialized task contract and a
general-purpose program interface; do not simultaneously build three benchmark
families or assume broad autonomous neural science.

The practical case-acquisition preference is supervised model updates with
deterministic labels and meaningful retained/new behavior, initially examining
compact text classifiers and available vision checkpoint pairs. Exact targets,
failure mechanisms, investigator, language and training algorithm remain open.
Generative LLM targets are an extension to justify through cost and case evidence,
not a prerequisite for demonstrating trained investigation of neural models.

## 2. Evidence and review boundaries

This review examined primary papers, author reports and official repositories
across neural repair, compatible model updates, model editing/merging, automated
interpretability, inference debugging, learned testing, and executable agent
policies. Separate research branches examined each capability; the synthesis
also searched the overlap between RL, program generation and investigation.
Searches included recent work through the research date and backward references
to established methods. Central overlaps were checked against methods and
evaluation sections, rather than inferred from titles.

Paper findings below are **author-reported literature evidence**. Official
repositories establish advertised artifacts and protocols, not successful local
reproduction. New preprints and project blogs carry less evidential weight than
replicated results, but still matter when assessing priority and overlap.
Absence from this review cannot establish that no relevant prior work exists.

For close comparisons, inspected full HTML included NeuRecover, BCWI, WeightLoop,
MAttr, RPL, Fisher-R1, Ekka, MechRL and the interpretability sources below. The
rendered RPL page 7 and MAttr page 8 were checked to confirm table structure and
the distinction between investigator training and target-mask optimization.
Reading software used existing macOS PDF support; no dependencies were installed.

The review is decision-focused. Sources are included where they change the
capability choice, the novelty claim, the experiment or the candidate case route.
This document separates those findings from the proposed Quiblet design. It is
not a claim to have reproduced the literature or completed a systematic review
of every publication.

## 3. Comparison of the three capabilities

| Consideration | Selective regression repair | Silent inference diagnosis | Mechanistic explanation testing |
| --- | --- | --- | --- |
| Useful outcome | Restore specified lost behavior while retaining required update gains | Reproduce an execution failure, distinguish its cause, and verify a remedy | Resolve competing explanations through correct new intervention predictions |
| Independent checking | Labeled behavioral tests plus preservation/resource constraints | Reference execution and exact invariants, with calibrated numerical tolerance | Held-out predictions under interventions; complete natural-model ground truth often unavailable |
| Potential role of learning | Allocate experiments and choose repair/search procedures across heterogeneous updates | Choose diagnostic tests and inspections across unfamiliar failure mechanisms | Choose inputs and interventions that distinguish hypotheses efficiently |
| Closest direct threats | NeuRecover, BCWI, MAttr, learned editors, WeightLoop | Ekka, GRIEF, KVGuard, DL fuzzers and RL fuzzers | MAIA, HyVE, MechRL, learned interpretability assistants |
| Main scientific risk | Cheap numerical search already suffices; useful changes and regressions may be inseparable | Ordinary numerical variation mislabeled as failure; task becomes generic software debugging | Plausible explanations or benchmark circuit labels mistaken for causal understanding |
| Main resource risk | Investigator inference plus many target searches and case construction | Reconstructing software versions and production GPU execution | Target instrumentation, circuit search, and reliable checker construction |
| Decision | Primary capability for stage 2 | Fallback requiring its own concrete gap | Checked subcapability; possible alternative flagship |

### Selective regression repair

The practical problem is an update that improves one required behavior while
degrading another. A user cannot simply discard the update, and aggregate accuracy
may conceal the loss. BCWI and MUSCLE provide direct evidence that prediction
regressions during updates are a substantive problem, while also supplying
strong solutions. [BCWI](https://aclanthology.org/2024.eacl-long.174/),
[MUSCLE](https://arxiv.org/html/2407.09435v1).

This setting connects an investigation to an outcome that conventional software
can check. It also exposes a serious alternative hypothesis: a tuned interpolation,
repair optimizer or learned numerical controller may solve the problem more
cheaply. That is a productive scientific comparison. The chosen task should not
be artificially made difficult for those alternatives.

The application contract must specify why preserving both behaviors matters.
Expected compression trade-offs, statistical variation and arbitrary tensor
corruptions do not automatically constitute regressions worth repairing. A
large activation difference does not show that a component is defective.

### Silent inference diagnosis

Here the target's execution violates its intended computation while continuing
to produce outputs. **Ekka is already a direct investigation system**: it maps
corresponding components, generates and validates activation-alignment code, and
localizes divergences across inference frameworks. Its v2 evaluates 17 real bug
cases and reports roughly USD 30 in LLM cost per diagnosis, excluding target
execution. Its authors explicitly discuss smaller backbones as future work.
Replacing the backbone would need substantial learning and transfer evidence to
be a compelling contribution. [Ekka, v2](https://arxiv.org/html/2606.04594v2).

Stateful serving failures also have strong alternatives. GRIEF fuzzes timed
request sequences with replay checks; KVGuard instruments cache ownership and
initialization invariants. These are specialized baselines whose cheap direct
signals may dominate a learned investigator.
[GRIEF](https://arxiv.org/html/2605.11202v1),
[KVGuard](https://arxiv.org/html/2611.06138v1).

A defensible fallback would learn reusable procedures that produce fresh-input
failure witnesses, distinguish explanations, and verify bounded remedies on new
implementation/root-cause families. Cached versus full-prefix execution,
batch/order invariance, boundary tests and controlled precision changes form a
strong conventional suite. Disabling all optimization is a baseline whose
latency and memory consequences count. Numerical discrepancies require a
declared tolerance and healthy controls; mathematically equivalent computations
need not be bitwise identical.
[PyTorch numerical-accuracy documentation](https://docs.pytorch.org/docs/main/notes/numerical_accuracy.html).

This branch has clearer computational specifications in some cases, but its
production environment and direct novelty overlap make it a weaker initial
choice under the current budget. A compact authentic cache failure can establish
feasibility, but cannot stand in for a diverse investigation task.

### Mechanistic explanation testing

The valuable capability is choosing experiments that separate predictions made
by competing explanations. For example, a component might track item identity
or position; ordinary examples may confound them, while carefully constructed
contrasts distinguish them. This is an illustrative task, not a Quiblet result.

MAIA already performs iterative experiments and useful interventions. HyVE
already combines observation, hypotheses, executable causal tests and explanation
on localized circuits. MechRL already learns an intervention-selection policy
using RL, albeit over single-head ablations in one target architecture.
[MAIA](https://arxiv.org/abs/2404.14394),
[HyVE / AgenticInterpBench](https://arxiv.org/html/2606.24026v1),
[MechRL](https://arxiv.org/html/2605.26343v1).

The remaining opportunity would require learned procedures that make valid
interventional predictions across unfamiliar mechanisms and lineages. The
checker should permit unresolved equivalence classes: two explanations may be
indistinguishable under the allowed observations. It must not require guessing
a designer's hidden label. Published circuit labels and language-model judgments
are not substitutes for outcome checking.

This is scientifically attractive but harder to validate on natural models than
repair. Patching choices affect conclusions, and commonly studied circuits need
not satisfy every desired sufficiency, necessity or minimality property.
[Activation-patching best practices](https://arxiv.org/abs/2309.16042),
[Hypothesis Testing the Circuit Hypothesis](https://arxiv.org/html/2410.13032v1).
Linking explanation tests to useful selective repairs gives the investigation
a practical objective without asserting that a successful repair proves a
complete explanation.

## 4. What prior work already covers

The following overlaps determine which claims are unavailable or insufficient.
The proposed distinctions are research questions, not statements that the
adjacent work is deficient on its own objectives.

| Primary work | Relevant established approach | Consequence for the proposed contribution |
| --- | --- | --- |
| [NeuRecover (2022)](https://arxiv.org/html/2203.00191) | Uses checkpoint history, regressed/improved examples and weight-impact information to guide numerical repair while suppressing regressions | Selective recovery and retained improvements are already explicit objectives. Compare a faithful, appropriately scoped implementation. |
| [BCWI (EACL 2024)](https://aclanthology.org/2024.eacl-long.174/) | Old/new weight interpolation, including Fisher-weighted and model-averaging variants | Compare the tuned recovery/preservation frontier, not one arbitrarily chosen interpolation coefficient. |
| [MUSCLE (EMNLP 2024)](https://arxiv.org/html/2407.09435v1) | Learns compatibility adapters for model updates | Learned regression reduction is prior art; architectural changes also affect which repair interfaces are valid. |
| [CARE (ICSE 2022)](https://arxiv.org/html/2204.09274) | Intervention-based localization and parameter optimization for neural properties | Causal localization followed by repair is established. |
| [MEND (ICLR 2022)](https://arxiv.org/html/2110.11309) | Learns gradient transformations producing local edits while addressing locality and generalization | Training one model to edit another is established; investigation decisions must add value beyond the editor. |
| [SERAC (2022)](https://arxiv.org/abs/2206.06520) | Learns the scope of stored edits and routes inputs to a counterfactual model | Wrappers and memory-based methods are real alternatives when the application permits them. |
| [PAINT (NeurIPS 2022)](https://arxiv.org/html/2208.05592), [task arithmetic (ICLR 2023)](https://arxiv.org/abs/2212.04089), [TIES (NeurIPS 2023)](https://arxiv.org/html/2306.01708) | Patch-task adaptation with preservation; arithmetic over updates; reducing merging interference | Checkpoint manipulation and preserving multiple tasks are established numerical capabilities. |
| [Sparks of Weight-Space Programming (Nov 2, 2026)](https://rikiyat.github.io/blog/weight-space-programming/), [WSP scope study (Nov 6)](https://arxiv.org/html/2611.09382v1) | Frontier LLMs inspect/edit neural models; subsequent study includes development-only feedback, held-out checks and retained originals when edits fail | Broad LLM investigation and repair, including no-op outcomes, are already demonstrated in preliminary reports. |
| [WeightLoop (Nov 5, 2026)](https://arxiv.org/html/2611.07319v1) | A fixed frontier LLM writes a reusable program that validates and applies feedback-dependent parameter edits without further LLM calls; neural example searches 128 output weights | Reusable adaptive editing programs alone are already covered. Quiblet must demonstrate learned program generation, broader experimental decisions and useful transfer. |
| [Matryoshka Attribution / MAttr (Sep 2026)](https://arxiv.org/html/2609.25518v1) | Learns component rankings and parameter-delta masks; uses RL for parameter attribution. Appendix J studies retaining on-target adaptation while removing off-target effects, with task-dependent entanglement | RL-based selective intervention and separation of update effects are already covered. Here mask scores are optimized; Quiblet proposes an investigator trained across cases. |
| [RESCUE (Sep 2026)](https://arxiv.org/html/2609.36813v1) | Optimizes target mask logits with supervised and RL signals, then tunes target weights in the selected circuit | Relevant generative-repair competitor. It does not train a program-generating investigator; reported constructed repair-set accuracy includes full-set reporting and must not be relabeled held-out accuracy. |
| [FORGE (Oct 2026)](https://arxiv.org/html/2610.05190v1) | Fixed localization, constrained weight editing and regeneration-based commit/rollback | Separating diagnosis, editing and verification is established. Its per-sample certificates do not prove held-out behavioral preservation. |
| [State-Conditioned Support Control / DIR-R (Oct 2026 revision)](https://arxiv.org/html/2609.37858v2) | Uses calibrated short probes and candidate continuations to revise editable parameter support during unlearning | Evidence-dependent intervention selection is also conventional prior art. Include an adaptive numerical portfolio, not only static methods. |
| [MAIA (2024)](https://arxiv.org/abs/2404.14394), [SAGE (2025)](https://arxiv.org/html/2511.20820v1), [InterpAgent (2026)](https://arxiv.org/html/2605.01555v1), [HyVE (2026)](https://arxiv.org/html/2606.24026v1) | Tool-using interpretability agents construct tests and revise explanations | An investigation loop, hypothesis list or code-executing scaffold is insufficient novelty. |
| [MechRL (2026)](https://arxiv.org/html/2605.26343v1) | PPO learns which attention-head ablations to select; tests task transfer on the same GPT-2 target | RL for neural investigation and some transfer are already covered; program synthesis and unfamiliar target lineages require separate evidence. |
| [Circuit Detective (public training artifact)](https://github.com/ehsaaniqbal/circuit_detective) | SFT/GRPO trains a small pretrained LLM on inspect/ablate/submit tasks, with public training code and evaluation records | Small LLM training for interpretability tool use is already implemented. The inspected synthetic task supplies the required procedure and answer, limiting its evidence for learned experimental judgment. |
| [Mechatron (author report, May 2026)](https://m4ysh.github.io/blog/log-001.html), [environment](https://huggingface.co/spaces/nebiuz/mechatron-env/tree/main) | Reports small-LLM GRPO training; provides a numerical transformer environment, planted circuits and training notebooks | Relevant prior implementation/report, but the inspected artifacts do not establish held-out mechanism/lineage transfer or independently reproduced training gains. |
| [Predictive Concept Decoders (2025/2026)](https://arxiv.org/html/2512.15712v1), [CHIVE (2026)](https://alignment.anthropic.com/2026/chive/) | Learned interpretation with behavior prediction; agent-generated counterfactual tests and outcome-based prediction evaluation | Learning an interpretability assistant and testing explanations through behavior are established. |
| [Fisher-R1 (Aug 2026)](https://arxiv.org/html/2608.07437v1) | SFT and RL train a code-using statistical investigator on executable tasks with checked outcomes | Small/open investigators learning scientific procedure from execution rewards are already an adjacent contribution. Canonical-analysis matching does not settle Quiblet's neural causal checker. |
| [Retrieval Program Learning / RPL (Oct 2026)](https://arxiv.org/html/2610.24854v1) | RL trains LMs to compose executable procedures with local state/control flow; program mutation supplies additional supervised experience; tests task transfer | Learned executable strategies, context savings and transfer are established outside neural repair. Quiblet must isolate its domain capability and account for all sources of training improvement. |

Adjacent testing work closes another easy route to novelty. NNSmith and NeuRI
provide strong neural-system test generation; WhiteFox and FUEL use LLM analysis
and execution feedback. CovRL and R1-Fuzz train language-model fuzzers with RL.
MetaMut and Mut4All generate reusable mutation programs, amortizing model calls.
Therefore, "small LLM + RL + executable tests" and "generate once, reuse many
times" are established ingredients.
[NNSmith](https://arxiv.org/html/2207.13066),
[NeuRI](https://arxiv.org/html/2302.02261),
[WhiteFox](https://arxiv.org/abs/2310.15991),
[FUEL](https://arxiv.org/html/2506.17642),
[CovRL](https://arxiv.org/html/2402.12222),
[R1-Fuzz](https://arxiv.org/html/2509.20384),
[MetaMut](https://connglli.github.io/pdfs/metamut_asplos24.pdf),
[Mut4All](https://arxiv.org/html/2507.19275).

Learning itself must earn its cost. GEPA demonstrates that optimizing prompts
from execution feedback can be a competitive alternative to weight updates in
its studied tasks. TTT-Discover demonstrates RL during search for individual
scientific problems, with a different objective from cross-case investigator
transfer and reported costs of hundreds of dollars per problem. Neither result
predicts Quiblet's outcome, but both prevent assuming that RL or a frozen-model
baseline has only one reasonable implementation.
[GEPA](https://arxiv.org/html/2507.19457v1),
[TTT-Discover](https://arxiv.org/html/2601.16175v2).

Source inspection matters for the interpretation of training claims. At Circuit
Detective commit `19dd2b9c4197a1080ec6a7168866a4b371a6884d`, the planted-lite
backend simulates intervention deltas and the environment supplies next-tool
arguments and the submission answer. Thus its success can reflect following
instructions rather than selecting experiments; this is an inference from the
[backend](https://github.com/ehsaaniqbal/circuit_detective/blob/19dd2b9c4197a1080ec6a7168866a4b371a6884d/server/backend.py)
and [environment](https://github.com/ehsaaniqbal/circuit_detective/blob/19dd2b9c4197a1080ec6a7168866a4b371a6884d/server/circuit_detective_environment.py),
not a reproduction. Mechatron's inspected task definitions use fixed circuit
answers, and its training notebook has no executed outputs establishing the
reported gain. Treat the blog's number as an author report and the code as an
implemented environment, without merging those evidence levels.
[Task definitions](https://huggingface.co/spaces/nebiuz/mechatron-env/blob/main/server/tasks.py),
[training notebook](https://huggingface.co/spaces/nebiuz/mechatron-env/blob/main/training/Unsloth_grpo.ipynb).

## 5. The gap to test, and what would count as originality

The candidate gap is **learning economical experimental procedures for
preservation-constrained repair across heterogeneous updates**, rather than
optimizing a particular target's mask or patch. The generated procedure should
respond to evidence that changes which experiment or repair is sensible. It
should discover when a simple conventional method suffices, when more targeted
testing is justified, and when evidence is insufficient.

The technical hypothesis is that pretrained code and semantic knowledge can
combine with outcome feedback to learn compositional investigation routines.
Programs can express loops over components, compare behavior slices, create
valid contrasts and condition later interventions on measured results. Their
generation cost may be amortized through numerical execution and reuse. This
could make a trained investigator useful where a single fixed repair recipe
does not fit all cases.

There are equally plausible alternatives: a fixed expert program could encode
the useful routine; numerical optimization could exploit gradients more
efficiently; a compact controller could learn tool selection without expensive
language generation; the LLM could mainly learn formatting; or the case mixture
could accidentally reward memorized recipes. The experiment must discriminate
these explanations rather than assuming the proposed mechanism.

The desired result is a joint claim supported by separate measurements:

| Claim | Required evidence | Finding that defeats or narrows it |
| --- | --- | --- |
| RL improves investigator capability | RL versus frozen and SFT-only at common interfaces, with strong frozen search and further-SFT controls | SFT or extra sampling accounts for the gain |
| Investigation uses evidence usefully | Competitive adaptive/nonadaptive comparisons and controlled observation interventions | Fixed schedules perform equally well or gains come solely from a stronger numerical primitive |
| Programs are reusable | Identical frozen program bytes, independent resets and new inputs/cases without rewriting | Performance requires regeneration for each case |
| Learned behavior transfers | Unseen mechanisms and checkpoint/training lineages with family-level uncertainty | Only new seeds, names or prompts from known lineages work |
| Repairs are useful | Recovery, retained adaptation, control behavior and deployment constraints all pass | Full rollback, broad degradation or unacceptable resource overhead explains recovery |
| The system earns its cost | Complete cost curves, including setup/training/tuning and realistic reuse counts | Cheap search or a simpler learned controller dominates |

A novel result need not use a new architecture or RL algorithm. It does need a
substantive advance over the closest approaches on a meaningful task. Combining
existing ingredients and attaching stricter evaluation does not automatically
meet that standard. If results support only a narrow empirical finding, report
that finding; do not convert it into a claim of general mechanistic reasoning.

## 6. Proposed task and checking contract

### Episode inputs and outputs

For an eligible update, let `M0` be a reference target, `M1` the updated target,
and `M*` a proposed repaired target. The investigator receives:

- The application behavior contract, including required new gains and retained
  capabilities, permitted observations/interventions and resource limits.
- Permitted checkpoint metadata and model structure, plus development examples
  exposing the reported regression and useful adaptation. Metadata must not
  encode the hidden mechanism or known remedy.
- A bounded execution interface for behavior tests, numerical summaries,
  permitted internal observations and controlled temporary interventions.

It returns an executable strategy and its recorded decisions, a precise final
intervention or abstention, and optional machine-checkable predictive claims.
The final artifact must be reloadable and replayable. An intervention can be a
parameter change or another explicitly allowed remedy; its deployed cost is
part of the contract.

The initial empirical scope should keep the update's task semantics stable
enough that recovery and retained gain are meaningful. If an update deliberately
changes the correct answer, disagreement with `M0` is not regression evidence.
If architectures differ, direct weight rollback may be invalid; those cases
require a separately declared interface and must not be silently pooled.

### Observation and intervention design

Expose numerical arrays through ordinary computation and bounded summaries,
rather than forcing raw tensors into the investigator's text context. Candidate
primitives include behavioral evaluation, paired-input comparison, checkpoint
delta summaries, gradient/attribution measurements, temporary activation
substitution, blockwise interpolation, constrained parameter updates and reset.
These are interface candidates, not a commitment to implement every tool.

Provide enough flexibility to compose experiments and conditional search. Avoid
an API such as `repair_known_fault(type)` that embeds the intended solution.
Conversely, allowing a proven numerical optimizer as a primitive is reasonable:
the conventional comparison must receive that same optimizer and budget.
An LLM's choice to run it is not by itself an investigation advance.

Generated behavioral contrasts need an independently valid specification:
externally labeled examples, validated label-preserving transformations, or
another declared oracle. A text edit may change the correct class. Investigator-
generated labels do not become checker truth. Charge any labeling/oracle access
to the budget and make equivalent access available to baselines.

Do not require gradient-free edits or tiny patches merely to make the method
look distinctive. Gradients, calibration, fine-tuning, routing and wrappers are
legitimate competitors when allowed by the application. Any exclusion needs a
resource or deployment rationale established before evaluation. Use a matched
intervention comparison to isolate strategy quality and a practical comparison
against the best admissible remedy to assess usefulness.

Each experiment must start from the declared checkpoint/state, unless its
record explicitly composes interventions. Reset weights, hooks, caches,
randomness and mutable runtime state. Candidate evaluation must not inherit a
previous candidate's patch accidentally. Record component identifiers, values,
inputs, seeds, versions and costs; replay the selected intervention in a clean
process. Checker code and reserved data remain outside generated code's access.

### Behavioral success

Use three independently sampled evaluation groups, with slices defined from the
application contract and pre-repair checkpoints:

- **Recovery:** the affected behavior that the reference performed better.
- **Adaptation:** the new behavior for which the update is needed.
- **Preservation:** useful stable behavior and declared side effects, including
  relevant minority slices.

For classification, old-correct/new-wrong examples describe negative flips;
old-wrong/new-correct examples describe gains. Track these transitions as well
as whole-distribution and semantic-slice scores. Do not select slices after
seeing which ones a repair improves. A checker may identify transitions on its
own held-out data; those labels and outcomes are never exposed to the policy.

Where the denominators are positive and reliably estimated, useful descriptive
metrics are:

```text
recovery_fraction = (score_R(M*) - score_R(M1)) /
                    (score_R(M0) - score_R(M1))

retained_gain     = (score_A(M*) - score_A(M0)) /
                    (score_A(M1) - score_A(M0))
```

Report raw scores alongside these ratios; unstable/small denominators make
ratios misleading, and values need not lie in [0, 1]. Healthy or zero-gain cases
use their own absolute criteria rather than artificial denominators.

Verified selective repair requires a predeclared useful recovery threshold,
minimum retained adaptation, bounded degradation on preservation slices, and
compliance with investigation and deployment costs. A weighted mean that trades
away a required capability is insufficient. Set numerical thresholds using
development cases, application relevance and uncertainty before final access;
do not choose them from final performance. Check enough independent examples to
distinguish the declared effect from noise, and report an inconclusive outcome
when that precision is unavailable.

**Illustration only:** a classifier update improves a new customer-intent group
but starts confusing two previously reliable intents. A useful strategy might
first check whether the regression is a calibration effect, then compare
representation changes on contrastive examples, and choose between calibration,
blockwise rollback and constrained refitting. The final checker tests fresh old
intents, fresh new intents and unrelated intents. These are proposed choices;
no such Quiblet case has yet been measured.

### Healthy cases, no repair, and explanations

Include healthy updates, reports not reproduced on independent data, weak or
ambiguous effects, and updates for which the allowed search finds no acceptable
repair. Do not restrict the population to examples known to admit a localized
patch. "No acceptable repair found within budget" is a valid outcome; it is not
proof that no repair exists. Label infeasibility only where independently
established, such as exhaustive search in a finite declared intervention space.

Report false intervention rates and false claims separately from repair success.
Always abstaining must not win through a mixed average dominated by healthy
cases. Report coverage and conditional success, and retain a no-op baseline.

Repair success shows that an intervention helped under the checked conditions.
To claim a mechanistic explanation, require predictions registered before the
corresponding tests: directions or magnitudes of effects on fresh contrasts,
intervention combinations and controls. The checker executes these tests from
fresh state. Include alternatives that could falsify the claim. Scores should
reflect prediction accuracy/calibration at comparable coverage, not prose
quality or agreement with a hidden cause name. Some mechanisms remain
observationally indistinguishable; allow uncertainty.

Evaluate predictions on a predeclared, independently selected distribution of
discriminating contrasts and interventions, or on matched accepted test sets.
Precommitting only easy or no-change predictions must not inflate explanation
scores. Compare both coverage and prediction difficulty across methods.

## 7. What RL trains, and what reusable means

Keep the learning levels explicit:

```text
investigator weights phi
    -> generated program p
    -> experiments on target checkpoints and development examples
    -> exact target intervention (or abstention)
    -> separate checker outcomes and measured costs
    -> training reward updates phi
```

The investigator is the pretrained language model being trained. Target changes
are episode outcomes. Learning a mask for one target, updating a target by
gradient descent, or improving a prompt does not constitute weight improvement
of the investigator, though all can be useful comparison methods.

The primary representation proposal is a bounded program containing local
state, conditional decisions and numerical computation. Conventional software
executes it without requiring an LLM call at every experiment. This is attractive
for cost and replay, but has a difficult exploration problem: the model may need
to generate several coordinated operations before receiving useful reward.
RPL provides adjacent evidence for both the promise and exploration difficulty
of this representation; it does not establish feasibility here.
[RPL, methods and analysis](https://arxiv.org/html/2610.24854v1).

Compare three sensible alternatives before fixing the interface in stage 3:

| Representation | Advantage | Risk / required comparison |
| --- | --- | --- |
| Whole adaptive program | Batches numerical work; explicit reusable artifact; fewer model turns | Long-program validity and sparse credit; compare fixed scripts and direct search |
| Interactive code/tool policy | Can revise its procedure after unexpected observations | More inference/context cost; may be a better competence baseline |
| Compact controller over operations | Cheap learning and execution | Less flexible composition; strong test of whether language/code generation is needed |

Two different transfer claims must remain separate. **Investigator transfer**
means a frozen trained model generates useful new strategies for unfamiliar
cases. **Program reuse** means the exact generated program is frozen and run on
additional eligible cases, with fresh runtime inputs and observations but no
editing or LLM reentry. Reusing a library while writing new case-specific code
is an intermediate condition, not identical-artifact reuse.

For reuse evaluation, choose a program on development information, hash it and
fix its supported interface and selection rule before running new cases. If a
library is used, include the selector's cost and prevent outcome-based oracle
selection. Programs may adapt parameter indices and control flow from legitimate
runtime metadata. A program containing hidden case-ID lookup tables fails the
intended transfer claim.

Record the exact synthesis context, including any development-case observations
used to generate the program. New cases supply only the declared runtime inputs.
Report repaired-checkpoint generalization to new examples separately from both
investigator transfer and program reuse; these are three different achievements.

RL should reward independently checked useful outcomes, with preservation
constraints enforced and resource use measured. Auxiliary validity feedback
may help a warm-up, but formatting or verbosity must not dominate the objective.
Keep SFT initialization and subsequent RL as separate comparisons. Dense
shaping, if introduced, needs an ablation showing that it does not reward a
misleading proxy such as large activation changes or invasive edits.

Training-check examples are separate from the policy's development observations,
but repeated optimization can still overfit them. Resample training examples
where valid, restrict checker feedback to its intended training role and reserve
entire case groups for validation/final evaluation. The final checker is never
available as an adaptive search oracle. Choose the RL algorithm only after
reward reliability, competence, success variance and full costs are measured.

For the proposed whole-program loop, a strategy submits one selected candidate
per case to the training checker. Its aggregate training reward goes to the
optimizer, not back into the executing program as extra experimental evidence.
Development checks may be queried within budget. Any later design that exposes
intermediate checker feedback must explicitly change the information contract
and match that access for baselines; final acceptance data remain inaccessible.

## 8. Case routes and provenance

| Candidate resource | What was verified in stage 1 | Appropriate role and remaining uncertainty |
| --- | --- | --- |
| [BCWI official code](https://github.com/amazon-science/regression-constraint-model-upgrade/tree/main/nlp) | Documents add-data/add-classes scenarios on MASSIVE, Banking77 and AG News; includes plain/Fisher/Soup methods and baseline groups; asks users to train old/new models | Strong text-update starting point. Ready checkpoint downloads were not established. Adaptation training and full search costs remain unmeasured. |
| [Task arithmetic official code](https://github.com/mlfoundations/task_vectors) | Advertises CLIP ViT-B/32, B/16 and L/14 checkpoints fine-tuned on eight tasks | Potentially avoids some target training. Download endpoint and local compatibility were not tested. Shared pretrained ancestry limits independence. |
| [PAINT official code](https://github.com/mlfoundations/patching) | Provides patching workflow and task data | Useful preservation-sensitive vision cases; actual regression prevalence and execution cost must be established. |
| NeuRecover-style trajectories | Published compact classifier/CNN and VGG update cases | Potentially affordable independent trajectories; downloadable complete case collection not verified. Avoid deliberately weak targets that ordinary training trivially improves. |
| Published WSP behavior | Public author report and known edit | Useful development reproduction; the known remedy and published component choices make it unsuitable as protected discovery evidence. |
| [Inference bug inventory](https://github.com/infbug/bugs-in-LLM-inference-engines) | Metadata for an empirical study of 929 reports across five engines | Mining source, not 929 runnable independent cases. [Study](https://arxiv.org/html/2506.09713). |
| [Ekka official artifact](https://github.com/amazon-science/automated-diagnosis-of-silent-errors-in-llm-inference) | Case configurations and diagnosis resources; Linux/NVIDIA requirements, with multi-GPU cases | Real failure source, but expensive reconstruction and severe leakage risk from issue descriptions/oracle mappings. |
| [Transformers cache issue 37574](https://github.com/huggingface/transformers/issues/37574), [corrective fix 38046](https://github.com/huggingface/transformers/pull/38046), [later refactor/tests 37972](https://github.com/huggingface/transformers/pull/37972) | Historical sliding-window cache bug with a small tensor reproduction; the corrective PR also repairs an erroneous earlier fix in #37873. Stage-2 source audit identified the exact adjacent buggy/fixed commits. | Authentic inexpensive fallback seed, not a diverse investigation dataset or unseen mechanism; conventional boundary tests are a strong cheap baseline. |
| [InterpBench](https://github.com/FlyingPumba/InterpBench), [paper](https://arxiv.org/html/2407.14494v1) | Semi-synthetic transformers and known circuit structures | Good correctness/development resource; very small, generally single-circuit models do not establish broad natural-model transfer. |
| [MIB](https://github.com/aaronmueller/MIB), [paper](https://arxiv.org/html/2504.13151v1) | Standardized circuit/causal-variable tasks and evaluation resources | Source of checking methods and conventional baselines; not itself an adaptive-investigation benchmark. |
| [Pando](https://github.com/AR-FORUM/Pando), [paper](https://arxiv.org/html/2604.11061v1) | Pretrained model organisms and behavioral-prediction tasks | Useful black-box control. Adding active sampling changes its protocol; one underlying target family limits transfer claims. |

Keep three provenance strata separate:

1. Naturally reported failures with authentic checkpoints/software versions and
   an independently validated contract.
2. Research-constructed updates on real data, such as adding a domain or classes,
   where regressions arise through ordinary learning rather than injected damage.
3. Deliberately constructed mechanisms or tensor faults, useful for execution
   checks and controlled causal tests but insufficient as sole practical evidence.

The primary case routes currently support the second stratum most directly.
They do **not yet establish a collection of natural deployment regressions**.
Record this limitation rather than renaming constructed updates as natural
failures. Model-organism construction can itself change auditability, so preserve
construction recipes and compare behavior/naturalness rather than assuming
every implanted mechanism is representative.
[How to Train Your Model Organism](https://arxiv.org/html/2610.10203v1).

Stage 2 should inspect update families such as changed data distributions,
sequential task adaptation and interference among learned updates. These are
candidate sources, not verified hidden mechanisms. Different hyperparameters or
severity settings of one recipe do not automatically constitute distinct
mechanisms. For natural cases without known causes, evaluate predictive and
repair outcomes without inventing causal labels.

Eligibility must depend on the behavioral contract, measurable update gains,
reproducibility and observation/intervention availability, not on whether
Quiblet succeeds. Record all screened cases and rejection reasons in the stage-2
case artifacts. Include easy cases that interpolation solves and difficult ones
where no method finds an acceptable patch. Excluding either group would distort
the practical success rate.

## 9. Distinguishing experiment

### Main comparison

Train on multiple update/case families, select methods and checkpoints using
validation groups, then freeze them. Evaluate frozen, SFT-only and RL-trained
investigators against the strongest admissible conventional methods on reserved
cases. The main unit is an independently constructed or obtained update lineage;
prompts and repeated rollouts are nested observations, not independent models.

The primary repair endpoint is the fraction of independently confirmed regressed
updates with required adaptation gains achieving **verified selective repair at
a declared investigation budget**, including updates for which no method finds
an acceptable repair. Healthy updates and unconfirmed reports contribute to
separate false-intervention, false-claim, coverage and abstention endpoints.
Also report the success-cost frontier and full amortized study costs, rather
than a single arbitrary episode budget. Recovery and retained adaptation stay
separate in all result tables.

### Baselines that could defeat the proposed approach

| Baseline family | Required implementation/selection principle |
| --- | --- |
| Unchanged update and full rollback | Establish the recovery/preservation endpoints and no-op behavior |
| Interpolation | Tune scalar and blockwise interpolation; use BCWI/Fisher variants where inputs allow; include PAINT/task-update methods where applicable |
| Attribution-guided repair | A faithful NeuRecover/CARE-style method or task-appropriate modern alternative; avoid substituting an untuned saliency ranking |
| Direct numerical search | Random, greedy and a suitable Bayesian/evolutionary search over the same admissible interventions, with budget allocated to useful search |
| Constrained gradient or mask optimization | Directly optimize recovery with preservation constraints; use MAttr-style delta masks where checkpoint correspondence permits |
| Simple learned controller | Learn operation/parameter selection from the same training cases and observation access; count its training/tuning costs |
| Adaptive numerical portfolio | Tune a procedure that first tries inexpensive methods, uses diagnostic results to allocate further search, and can abstain; compare against the best portfolio, not only its isolated components |
| Fixed reusable strategies | Human-authored expert routine and frozen-model-generated program chosen on development cases; give both the same primitives |
| Frozen investigator with search | Strong prompting and repeated candidates/selection within budget; a feedback-optimized prompt or program library is a serious alternative |
| SFT-only and further SFT | Same warm-up, training data provenance and interfaces; compare additional supervised learning or verified-trajectory self-training to RL |
| RL investigator | Same external runner/checker; all additional sampling, filtering and auxiliary learning costs recorded |

This is a selection framework, not a requirement to implement every historical
system. Stage 2 must identify the strongest methods for the actual task and
stage 4 must freeze a defensible compact suite. If an exact published baseline
cannot run, document the adaptation and validate it on development examples;
do not present a materially weaker substitute as a reproduction.

Start stage 2 with unchanged/full rollback, tuned interpolation and one strong
task-appropriate constrained-repair/search method. Add the adaptive portfolio and
learning comparisons as the case population and contribution require them.
This keeps early work focused without dropping decisive final comparisons.

Match information, admissible interventions and actual computational resources.
If the investigator has gradients, paired checkpoints, semantic task descriptions
or a diagnostic summary, provide that information to the relevant alternatives.
A baseline requiring extra target training or additional checkpoints pays for
them. A conventional optimizer may spend saved LLM inference cost on more target
experiments. A "tool call" is not a meaningful budget unit if one method batches
thousands of target evaluations into a single call.

### Tests that isolate the contribution

1. **Learning:** evaluate frozen, SFT-only and RL checkpoints with the same
   runner and decoding/selection rules. Add a competitive allocation of extra
   frozen sampling and additional supervised learning. Record executable-program
   validity separately from task success so interface learning is visible.
2. **Adaptive investigation:** compare against a tuned fixed schedule or
   nonadaptive policy with the same action vocabulary and total cost. Controlled
   observation masking or branch freezing is a diagnostic ablation; it must not
   be the only comparison because it can create an intentionally broken program.
3. **Information value:** compare behavior-only access with permitted internal
   observations using an information-matched baseline for each condition. If
   internals do not improve outcomes, narrow the mechanism claim accordingly.
4. **Primitive versus strategy:** give the strongest numerical subroutines used
   by generated programs to direct-search and compact-controller baselines. This
   tests whether the contribution lies in experimental organization or simply
   in supplying a better repair operator.
5. **Reuse:** freeze programs and their selection rule, then execute on multiple
   eligible unseen cases. Report per-case generation, library reuse and identical
   program reuse separately, including all synthesis/selection costs.
6. **Explanation:** register predictions before new intervention outcomes are
   revealed, evaluate accuracy and coverage on independent tests, and test whether
   using this information improves repair relative to direct optimization. Include
   no-change, empirical-response and simple surrogate predictors so weak
   predictions cannot masquerade as mechanistic understanding.
7. **Reward reliability:** independently replay selected and failed interventions;
   check that preservation cannot be traded away for reward and that no-op or
   invalid submissions cannot exploit the score.

Use common decoding/selection rules for the comparison that isolates changes
in investigator weights. Separately compare each method's best validation-tuned
use of an equal total budget, allowing different candidate counts, decoding
settings and search allocation. Freeze both protocols before final evaluation;
one common decoding configuration need not be optimal for every method.

Do not treat correlations between trace features and success as proof of the
policy's reasoning. Causal claims about the learned procedure require controlled
comparisons. If it learns a useful fixed heuristic, that is a legitimate narrower
result and should be reported as such.

A particularly informative diagnostic is a pair of cases with similar initial
symptoms but different measured responses to interventions. Test whether the
same frozen program chooses different, useful continuations after observing
those responses. Use naturally occurring pairs where available, and report
deliberately constructed pairs separately. Such pairs test adaptation directly;
they must not replace a representative case population or give the investigator
information withheld from the numerical portfolio.

### Generalization and protected evaluation

Assign groups before generating variants. Track at least mechanism/update recipe,
task family, base-checkpoint ancestry, adaptation/training run, and implementation
lineage where relevant. Keep all close variants and descendants in their assigned
partition. If every target descends from one base checkpoint, report that fact;
different fine-tuning seeds do not establish transfer across pretrained lineages.

Evaluate distinct levels of transfer separately:

- New examples within known update families: in-distribution competence.
- New independently trained update lineages within known families.
- Held-out update mechanisms with familiar interfaces.
- Held-out base-model/architecture lineages.
- The joint holdout, if enough independent cases exist to measure it credibly.

A study supporting the intended transfer claim needs genuinely held-out
mechanisms and lineages, not only renamed tasks. Stage 2 must count the available
independent groups before committing to sample sizes. If there are too few,
state the narrower claim and reconsider whether it meets the project ambition;
do not manufacture sample size through related variants.

Reserve final cases before policy/baseline tuning. Keep hidden causes, original
repair scripts, reference causal programs, known solution component IDs and
checker answers outside policy inputs. Public historical cases may be present
in pretraining; use them transparently for development or retrospective results,
and distinguish that evidence from stronger unfamiliar-case evaluation.

For case-level success differences, use paired comparisons on the same cases
and uncertainty clustered by independent family/lineage. Report between-training-
seed variability as well as rollout variability. Set the smallest practically
useful improvement and false-intervention tolerance on development evidence,
then estimate the required independent case count. A large number of examples
from one model cannot resolve uncertainty about transfer to other models.

Use preservation/noninferiority margins and uncertainty on the checked metrics;
if testing many preservation slices, account for that multiplicity. Freeze
selection rules, main comparisons and thresholds before final access. One-time
final evaluation must not become iterative tuning. Null and adverse findings,
timeouts and failed runs stay in the denominator under declared rules.

## 10. Resource feasibility and cost accounting

The authorized resource position has not changed: USD 100 initial total and a
standing EUR 100 total ceiling, including failures and overhead. No paid compute
or substantial training has been authorized. Research used document retrieval
and local document inspection only; no target/investigator workload was run.

**Complete feasibility is unresolved.** Availability of a small target or public
checkpoint does not establish that the case construction, investigator training,
baseline tuning and reserved evaluation all fit. A competitive small investigator
may cost more per useful result than a larger one; selecting it requires measured
competence and complete workloads in stage 3.

Track these quantities separately:

```text
C_study = C_cases + C_environment + C_teacher_or_trajectory_data
        + C_investigator_training + C_baseline_training_and_tuning
        + C_validation + C_coordination_comparison + C_final_evaluation
        + C_failed_runs + C_storage_transfer

C_episode = C_program_generation + C_target_experiments
          + C_instrumentation + C_candidate_search + C_independent_checking
          + C_reset_reload
```

Record actual billed expenditure, device time, tokens/examples, target
forward/backward work, instrumentation overhead and peak memory. Record local
compute time too; it is not computationally free because no rental invoice
arrives. Research-agent tool usage is distinct from the future investigator's
inference/training costs and should not be confused with a measured experiment.

Illustrative budget arithmetic, **not a forecast or spending authorization**:
if USD 20 were reserved for final evaluation and USD 15 for overhead/failures,
only USD 65 would remain for every case-construction, training and tuning cost.
If USD 25 of that remainder were available for executed training strategies,
5,000 strategies would require an average cost at most USD 0.005 each before any
unallocated costs. Whether this is remotely attainable depends on measured
token lengths, target executions, group sizes and reuse. Count every sampled
strategy, not only accepted trajectories or optimizer steps.

When a quote is needed, verify current all-in prices and applicable currency
conversion then; use whichever budget ceiling is tighter and retain contingency.
No current GPU price or exchange-rate assumption is needed to make the stage-1
capability choice.

The ceiling covers the six-stage project, including the later coordination
comparison. An initial single-investigator study cannot silently consume funds
needed for that work and protected evaluation. The eventual authorized
allocation must cover the intended milestones or explicitly revise their scope.

Report both marginal deployment costs and full amortized costs. For an
investigator with fixed preparation cost `C_R` and per-case cost `c_R`, versus a
baseline with `C_B` and `c_B`, the cost at `N` investigations is:

```text
investigator_total(N) = C_R + N * c_R
baseline_total(N)     = C_B + N * c_B
```

If useful-outcome quality is comparable and `c_R < c_B`, the fixed-cost break-even
is `(C_R - C_B) / (c_B - c_R)` when the numerator is positive. If quality differs,
compare cost per verified useful outcome and the full success-cost frontier
instead. Program-generation amortization is a second level: reuse of one program
does not automatically amortize training an investigator. Show actual observed
reuse counts and plausible deployment ranges, not only an enormous hypothetical
`N` that makes RL look economical.

The immediate feasibility measurements needed in later stages are one complete
target investigation/check/replay, case-construction cost, a strong baseline's
cost-success curve, investigator generation validity/latency, and a tiny learning
workload after authorization. Profile failures and reloads as well as successful
episodes. Do not spend the evaluation reserve to rescue an unsuccessful training
run without a revised, explicitly authorized plan.

## 11. Failure modes and decision rules

| Risk | Evidence to seek | Consequence |
| --- | --- | --- |
| Existing methods already solve the cases | Tuned interpolation and constrained numerical repair on representative development cases | Reject the proposed headroom claim; improve case representativeness or reconsider capability |
| Numeric controller dominates | Same observations/primitives and full costs for a compact learned controller | Do not claim language/code synthesis is necessary; report narrower learning finding |
| Small investigator cannot compose valid useful programs | Development competence and success diversity before RL | Reconsider interface/model within budget; do not assume RL creates missing competence cheaply |
| Sparse reward provides no learning signal | Complete rollout success/variance and validity diagnostics | Revise warm-up/curriculum using training data, or stop before scaling |
| Cases encode the intended remedy | Metadata audit, case-family splits, fixed-program reuse and no-oracle inputs | Repair the dataset; invalidate affected evidence |
| Updates lack separable useful repair | Baseline frontier and preservation checks, including no-repair cases | Preserve these cases; do not weaken the contract or select only easy patches |
| Claimed explanation is only influential-component ranking | Precommitted predictions on independent contrasts/interventions | Narrow to localization or repair unless stronger predictions hold |
| Training gain disappears off lineage | Separate mechanism, lineage and joint holdouts | Restrict the claim; investigate whether broader useful transfer is feasible |
| Study exceeds the ceiling | Full projected costs including required comparisons and reserved evaluation | Reduce redundant work or revise scope explicitly; do not remove decisive controls silently |
| Advantage exists only on constructed faults | Separate provenance strata and independently reported failures | Make a constructed-case claim; natural-usefulness claim remains unsupported |

A null result can still resolve whether learning investigation is worthwhile,
but it does not fulfill the intended positive capability claim. Retain failed
strategies and unsuccessful training runs so revisions remain interpretable.
Reconsider this direction if achieving headroom requires artificial fault labels,
unfair information access or excluding admissible conventional methods.

## 12. Next substantive work

The initial milestone described below is now implemented. The current next step
is the open research workspace in [section 15](#15-open-neural-model-research-workspace).
The following paragraphs preserve the original stage-2 proposal; they are not
instructions to repeat the completed case studies or restart investigator selection.

Stage 2 should turn the selected capability into a credible case population and
working experimental contract. Inspect the BCWI and public checkpoint routes,
verify licenses/artifact availability, identify meaningful regressions and gains,
define admissible interventions, group lineages before generating variants, and
measure a complete execution/checking workload. Bring a strong conventional
baseline into that work immediately; it is how we determine both headroom and
cost, not an addition after training.

The first engineering milestone, once cases and authorized resources support it,
is a connected flow: load paired targets, execute an adaptive investigation,
apply/reset a permitted intervention, independently check recovery and
preservation, replay the result, and compare a conventional baseline while
recording complete costs. Its outputs should directly support investigator
selection and training, rather than become a separate toy subsystem.

Stage 1 deliberately leaves exact target models, failure families, programming
language and RL algorithm undecided. It resolves the capability to pursue, the
claims already covered by prior art, the candidate contribution, the decisive
comparison and the evidence needed to continue. Stage 2 evidence may revise
the choice. No future-stage research document is created before that stage starts.

## 13. Revised experimental judgment after the negative comparison

**Historical proposal, superseded by the user's scope clarification in section 14.**
The inference-software direction below is no longer active.

Evidence update, 2026-11-12. The post-fit contrast-transfer study narrows the
original proposal: learning the order of tests for our fixed portfolio has no
supported downstream value. It does not test construction of the portfolio or
of the experiments themselves. The revised research target is **learning to
construct discriminating experiments and use their results to justify an
intervention**, with computational inference failures as the next development
case. This is a provisional capability revision, not an originality or learning
result. Behavioral weight repair remains an alternative with a different burden
of evidence.

### Additional close work changes the originality claim

The renewed review followed concrete alternatives, not an unrestricted survey.
The following primary sources rule out several otherwise tempting claims.
Author-reported results below have not been reproduced by Quiblet.

| Work | Direct overlap | Consequence |
| --- | --- | --- |
| [HarnessLLM](https://arxiv.org/html/2511.01104), [released implementation](https://github.com/UCSB-NLP-Chang/HarnessLLM) | SFT/RL trains 3B/4B models to write input generators and executable validators, rewarding tests that pass a reference and expose buggy programs. | RL-generated reusable tests and healthy-reference checking are already established. Include detection-only harness training as a close comparator. |
| [SEAL](https://arxiv.org/html/2506.10943v1) | Learns generated update data/directives from downstream model performance; explicitly discusses a separate teacher/student variant. | Separating investigator and target, or rewarding edits to another model, is necessary design discipline rather than novelty. |
| [ASTRA](https://arxiv.org/html/2610.05277v1) | Uses semantic token contrasts, patch-carrier selection and joint closed-form repair for executable API-change tasks. | Contrastive localization plus a tailored low-rank edit is insufficient distinction. Usable official task artifacts were not established in this focused audit. |
| [CrispEdit](https://arxiv.org/html/2602.15823v1) | Capability-preserving edits through low-curvature constrained projections. | Preservation-aware numerical editing is a serious shared operator/baseline, not a new investigator capability by itself. |
| [SAEScientist-Bench](https://arxiv.org/html/2609.09113) | Agents author contrasts, search SAE features and undergo activation/steering checks on Gemma-2-9B-IT. | Probe generation, hypothesis rejection and feature steering are already evaluated; a smaller backbone alone does not establish a contribution. |
| [Unexpected intervention side effects](https://arxiv.org/html/2605.05090) | Generates behavioral hypotheses from paired outputs and validates differences on held-out distributions. | Discovering and validating side effects is prior work; linguistic validation is not a substitute for our executable outcome checker. |
| [ATLAS](https://arxiv.org/html/2606.12386) | Generates mechanistic model ensembles and optimizes experiments for disagreement. | Compare numerical experimental design, not merely random tests. A finite hypothesis menu may already be solved effectively without language generation. |
| [Adaptive Metamorphic Testing](https://arxiv.org/html/1910.00262) | Contextual bandits learn which input transformation reveals a failure. | Learning to choose a known test transformation is established and needs a strong inexpensive comparator. |
| [Causal scrubbing](https://www.alignmentforum.org/s/h95ayYYwMebGEYN5y/p/JvZhhzycHu2Yd57RN), [distributed alignment search](https://arxiv.org/html/2303.02536v1) | Test or align causal abstractions using controlled activation interventions. | Executable causal hypotheses and counterfactual validation themselves are established; learned experimental construction must add measured value. |

Ekka remains the closest neural-inference diagnosis system; GRIEF and KVGuard
are important specialized competitors. They make neither manual diagnostic steps
nor detecting cache inconsistencies distinctive on their own. The hypothesis
must concern what a trained investigator learns beyond these procedures, not
exclude them to create an advantage.
[Ekka](https://arxiv.org/html/2606.04594v2),
[GRIEF](https://arxiv.org/html/2605.11202v1),
[KVGuard](https://arxiv.org/html/2611.06138v1).

### Three concrete routes, and the current choice

| Route | Proposed learned decision | Useful independent outcome | Main objection / disposition |
| --- | --- | --- | --- |
| Evidence acquisition before behavioral repair | Construct recovery examples and preservation contrasts before a shared constrained solver fits an edit. | More separately preserved repairs at complete cost. | Promising but unmeasured; a richer numerical solver, margin/gradient-conflict acquisition or feature reweighting may suffice. Existing cases provide no demonstrated repair reward. Retain, do not merely add operators and call the result learned investigation. |
| Conditional inference diagnosis | Construct input/state/configuration contrasts; predict when a failure appears and which local intervention removes it. | Reproducible computational violation, correct prospective intervention predictions and restored computation on fresh inputs with declared resource requirements. | Strong cheap invariants may dominate; source-version reconstruction and numerical tolerances must be exact. Select for concrete development because genuine cases and independent computational checks are available. |
| Mechanistic hypothesis discrimination | Construct input and internal interventions separating competing causal abstractions. | Correct new interventional predictions, allowing unresolved alternatives. | MAIA/HyVE/CHIVE, causal scrubbing and causal abstraction cover much of the procedure; natural mechanisms may lack unique ground truth. Retain as an alternative rather than score agreement with planted labels. |

The choice is based on checkability and reproducible case evidence, not a
presumption that inference diagnosis will need AI. It changes the immediate
outcome from repairing learned behavioral regressions to restoring intended
model execution. The previous repair results and preservation contract remain
unchanged; an execution repair cannot be counted as success on those cases.

### Proposed method: learn programs that make and test conditional predictions

The proposed investigator produces a bounded executable program with four
connected responsibilities:

1. Construct a valid failure witness and a matched control. The contrast can vary
   inputs, state reuse, operation ordering, precision or a permitted internal
   intervention, while preserving the declared task semantics.
2. State executable predictions before observing the next measurements: which
   configurations should fail, which should remain healthy, and how a candidate
   remedy should change the outcomes. Predictions may remain uncertain.
3. Choose subsequent experiments from results, including experiments that could
   reject its current explanation. A fixed list of already solved test IDs is
   not the intended action space; programs can construct new combinations and
   reusable input/state transformations.
4. Submit a bounded remedy, a regression-test generator and the scope of the
   supported claim, or abstain. The independent checker validates fresh cases;
   the submitted generator and prose do not define correctness.

For example, incorrect continuation with a reused prefix could reflect an
incorrect attention mask, positions, or duplicated cached content. A program
can compare fresh/reused state crossed with chunked/unchunked execution, inspect
token accounting, and predict the excess cache length as prefix length varies.
A remedy must restore positions, masks and output distributions as well as token
accounting, while retaining both reuse and chunking when required. Merely slicing
off the prefix can fix the cache length while leaving positional computation
wrong. These effects can be checked on new text and schedules. This is an
illustration of the desired behavior. A straightforward expert program can do
it for the known bug; the example is not evidence of learned judgment.

The proposed learning contribution is **joint improvement in constructing these
experiments, adapting them to evidence, and making reliable intervention
predictions across unfamiliar failure mechanisms**, at competitive full cost.
The design combines established ideas; the review does not establish that the
combination or objective is new. Originality requires the distinguishing result,
and a broader related-work check before any publication claim. Do not describe
finite empirical checks as formal certificates or unique causal identification.

### The experiment that could support or defeat the proposal

First assemble reproducible development cases and healthy controls from distinct
root causes, separating exact historical reproduction from a source-ported
mechanism reconstruction. A useful local remedy must exist in at least some
cases. Do not invent tensor damage merely to create a reward, count different
prompts as new failures, or require interpreting benign floating-point drift as
a bug. Keep original reports, fixes and reserved answers outside policy inputs.
Permitted implementation source is legitimate evidence and must also be available
to conventional methods.

Compare a fixed expert diagnostic suite, boundary/pairwise configuration testing,
randomized structured testing with minimization, direct state/checkpoint
invariants, and an adaptive numerical selector. Add a frozen code investigator
and a HarnessLLM-style detection objective when model comparison begins. The
proposed training comparison must include frozen, interface-SFT, further-SFT and
RL policies with the same tools and full budget. No model is chosen here.

To isolate the contribution, compare detection-only rewards with rewards for
independent prospective predictions and useful remedies. Keep detection,
false-positive rate, predictive accuracy, remedy correctness, retained
optimization and total cost as separate metrics. Validity and healthy-control
constraints gate reward; a plausible explanation or a smaller numerical error
alone does not qualify. Prediction scoring needs a fixed independently sampled
population, including controls, so a program cannot win by selecting only easy
claims. Unknown or observationally equivalent causes must permit abstention.

Two ablations are especially consequential. Replace each learned program's
observation-dependent choices with a schedule frozen before observing the
evaluated case, for example using development cases; this tests the value of
adaptation. Replaying that case's already discovered adaptive schedule would
retain the information and is not a valid no-feedback ablation. Share its
generated experiments with a conventional selector
and shared remedy operator; this distinguishes better experiments from better
selection and prevents crediting a stronger primitive to RL. Charge construction
and acquisition in both comparisons. Neither ablation permits access to checker
answers. Preserve exact program bytes when measuring reuse.

Before generating variants, split root-cause/patch families and model lineages;
all direct ports of one bug belong together. Public historical cases may be
memorized, so familiar-source variants alone cannot support unfamiliar-mechanism
claims. Include mechanism and lineage holdouts and a protected final population
once feasible. Generated program validity, reusable code, natural-case usefulness
and cross-case learning each require separate evidence.

Reject or narrow this formulation if fixed invariants solve the available cases
at lower complete cost, if predictions do not improve intervention decisions, if
remedies collapse to disabling every optimization, or if gains disappear on new
root causes. Keep disabling optimizations as a legitimate measured fallback;
retaining them matters only when declared by the application contract, not
because excluding an easy solution would benefit an LLM. The current single-case
reproduction can establish an executable substrate, not RL headroom or the
complete USD 100 / EUR 100 training/evaluation feasibility.

## 14. Return to learned behavior and direct weight repair

### What we are trying to improve

The user clarified the intended scope on November 12: investigate a neural
network's unwanted learned behavior and change its weights to repair it. The
runtime/cache experiment in section 13 addressed a different problem. Preserve
its records, but stop extending that branch. Its successful software fix is not
evidence for this project's intended capability.

The working objective is now:

> Train a small pretrained LLM to write investigations that discover which
> weight changes correct a model's mistakes without spoiling its useful behavior.

The investigator learns how to investigate. The target receives the repair.
The primary submitted artifact is a weight patch that survives checkpoint reload
and works through the target's ordinary forward pass. A runtime hook, prompt,
two-model router or answer override is not that artifact, although each can be a
useful comparison. Diagnostic activation interventions remain permitted.
Gradients and established numerical solvers are legitimate tools and baselines;
there is no scientific reason to ban them to favor an LLM.

Test **mistaken reliance on a cue or rule in the wrong context** as a candidate family:
for example, confusing a quoted attack with an endorsed attack, accepting an
incorrect suggestion despite knowing the answer, or relying on background instead
of object identity. These examples motivate experiments; they are not diagnoses
of our cached targets. A generic accuracy error does not establish a shortcut,
and removing an obstacle to an existing ability differs from teaching a missing
ability. Updates with harmful side effects remain a particularly useful case
because both recovered behavior and retained gains can be measured.

The earlier negative comparison remains valid for its fixed interpolation,
rollback, threshold and routing portfolio. It did not fit arbitrary new weight
values to failure examples, test constrained head repair or optimize internal
weights beyond the interpolation family. It therefore cannot establish that the
learned failures are irreparable,
or that an investigator cannot improve repair construction.

### Closest work and the claims it rules out

This revision checks methods and artifacts, not just paper titles. The table
records the overlaps that materially change the proposal; it supplements the
earlier review. Literature results are author reports, not local reproductions.

| Work | Consequence for Quiblet |
| --- | --- |
| [MEND](https://arxiv.org/html/2110.11309), [MALMEN](https://arxiv.org/html/2311.04661) | Learned gradient transformations and jointly fitted weight edits already exist. Training an editor, using locality examples or solving a small linear system is not new. |
| [ROME](https://rome.baulab.info/), [MEMIT](https://memit.baulab.info/) | Direct factual editing is established. A requested replacement of a correct fact is not automatically a natural model failure; distinguish knowledge updates from behavioral repair. |
| [RLEdit](https://arxiv.org/html/2502.05759), [HiEdit](https://arxiv.org/html/2604.11214v1) | RL already trains weight editors; HiEdit also learns per-edit layer selection. Its policies are hypernetworks, so the remaining question concerns a pretrained LLM learning useful experimental programs, not merely where and how to edit. |
| [AlphaEdit](https://arxiv.org/html/2410.02355), [CrispEdit](https://arxiv.org/html/2602.15823v1) | Nullspace and capability-sensitive curvature constraints are strong existing preservation methods. Their sampled or approximate constraints must not be promoted into guarantees about all unseen behavior. |
| [NeuRecover](https://arxiv.org/html/2203.00191), [BCWI](https://aclanthology.org/2024.eacl-long.174/), [MAttr](https://arxiv.org/html/2609.25518v1) | Repairing regressions while retaining improvements, including selective removal of finetuning deltas, is established. Scalar interpolation alone does not exhaust these alternatives. |
| [FORGE](https://arxiv.org/html/2610.05190v1), [ASTRA](https://arxiv.org/html/2610.05277v1) | Counterexample-driven constraint revision, contrastive patch-carrier selection and tailored direct updates already exist. A diagnose–edit–check loop is insufficient novelty. |
| [RESCUE](https://arxiv.org/html/2609.36813v1) | Error/correction and clean examples, RL-refined target masks and subsequent weight tuning are a close generative-repair alternative. This trains target intervention parameters, not a program-generating investigator. |
| [DFR](https://arxiv.org/html/2204.02937v2), [editing prediction rules](https://arxiv.org/abs/2112.01008) | Some unwanted reliance can be repaired cheaply by reweighting existing features; direct feature-rule editing also predates this project. Test these before assuming a costly investigator is needed. |
| [LADDER](https://aclanthology.org/2025.findings-acl.1177/), [HiBug2](https://proceedings.iclr.cc/paper_files/paper/2025/hash/fe96ca55e42f8087c4f2e3a06efc7ed1-Abstract-Conference.html) | Language-generated hypotheses, error-slice discovery and subsequent classifier repair are already combined. An LLM identifying a bias and retraining a head is not the contribution. |
| [ThinkEdit](https://arxiv.org/abs/2503.22048), [Steer2Edit](https://arxiv.org/html/2602.09870v1), [SWEET](https://arxiv.org/html/2611.10974v1) | Behavioral directions, input-dependent rank-one weight edits, and counterfactual contrasts for suppressing harmful reasoning features already exist. SWEET includes shared-prefix token contrasts and separate calibration/evaluation; do not describe these ingredients as our invention. |
| [Weight-space programming](https://rikiyat.github.io/blog/weight-space-programming/), [WSP scope study](https://arxiv.org/html/2611.09382v1), [WeightLoop](https://arxiv.org/html/2611.07319v1), [IWIBench](https://arxiv.org/html/2611.08647v1) | Frontier agents already inspect and modify weights, produce reusable editors, and undergo separate preservation checks. IWIBench includes resistance to false suggestions. Smaller models, Python output or a new harness alone would be inadequate. |
| [SEAL](https://arxiv.org/html/2506.10943v1) | RL on generated data/update instructions, including separate teacher/student roles, is established. We need evidence for the particular investigation capability and its retained-behavior contract. |

Two findings change the experimental design. First, causal localization does not
automatically identify the best place to edit; conversely, a successful edit does
not establish that the edited location uniquely contained the failure.
[Localization versus editing](https://arxiv.org/html/2301.04213v2),
[editing versus localization](https://arxiv.org/html/2502.11447v1).
Accordingly, explanations must make new intervention predictions, and localization
must improve repair compared with fixed, random and numerically selected locations.

Second, the November 9 [linear-program follow-up](https://nathan.rs/posts/weight-space-lp/)
reports a much cheaper construction for the Qwen looping repair, including a
heuristic behavioral direction. It inherits the original agent's layer choice,
and studies one model, so it is not a complete replacement for investigation.
It nevertheless shows why we must compare numerical repair construction, not
only random edits. A repeated edit that works globally can also resemble constant
activation steering; check whether claimed conditional behavior is actually
needed. These reports are recent primary work, not independently reproduced here.

### Candidate contribution: learn which experiments a repair needs

The most defensible research hypothesis is upstream of the numerical optimizer:
**learn to turn a failure witness into the right correction and preservation
constraints, using experiments that change which weight repair is justified.**
This is a proposal, not a verified novelty claim. Existing counterexample-guided
repair and language-guided slice discovery overlap substantially.

For example, a false positive on a sentence mentioning an identity does not tell
us whether the problem is the identity cue, quotation, negation or their interaction.
Blindly suppressing the identity direction may harm detection of genuine attacks.
A useful investigation distinguishes those alternatives and tests contexts where
the same cue should still matter. The resulting evidence must improve a permanent
weight repair; a plausible explanation or a larger test collection is insufficient.

A concrete candidate program would:

1. Read failure witnesses, the task's trusted labeling rules and a development
   pool. Construct competing predictions about the failure's scope.
2. Retrieve or construct paired tests that separate those predictions. Obtain
   labels from the permitted trusted source, never from the investigator itself.
3. Inspect selected activations and try bounded, reversible weight changes.
   Record which proposed changes help the failures and harm nearby correct cases.
4. Choose correction examples, protection examples and a weight-update basis.
   Fit the patch with a shared established solver, then execute it in the model.
5. Challenge the patch on new development contrasts, revise or abstain, and
   submit its actual parameter values for separate checking.

The LLM's possible advantage is constructing useful semantic tests when numerical
summaries alone do not specify the behavioral boundary. If labels and a sufficient
example pool are already supplied, a conventional solver may make the investigator
unnecessary. We must measure that possibility rather than conceal the pool or
inflate query costs. Full permitted-data fitting is an essential comparator.

An additional hypothesis asks whether **predictions of actual weight-edit effects**
are more useful than ranking influential components. Before an experiment, the
program predicts how a candidate patch will affect both a failure and a matched
correct use. Evaluate those forecasts on a common independent panel, and test
whether they improve repair decisions. Do not reward self-selected easy forecasts
or substitute forecast accuracy for successful repair. This is an ablation within
the repair system, not a second project.

There is a concrete reason to test realizability. A diagnostic activation patch
can prescribe a different correction for each input. A permanent linear weight
change must supply all of them through the same matrix. If two inputs have the
same input activation `h` but the proposed patches demand different corrections,
one shared `ΔW` cannot implement both. More generally, stack sampled activations
in `K` and desired activation changes in `D`, including zero changes for exact
protection constraints. The equation `ΔW K = D` has an exact solution only when
`D = D K⁺ K`; when it does, `D K⁺` is a minimum-Frobenius-norm solution.
For two different keys, any exact solution also satisfies
`||ΔW|| ≥ ||d₁ − d₂|| / ||h₁ − h₂||` in compatible operator/vector norms.
These are ordinary linear-algebra facts, not a new editing algorithm.
They suggest testing whether informative contrasts expose a conflict before
expensive editing. They do not establish a whole-model impossibility result:
task-level decisions may survive many different activation changes, protection
need not require identical activations, and another editable site may suffice.
A numerical method can compute these diagnostics too; the proposed learned
advantage must concern which valid contrasts reveal a consequential conflict.

### A concrete repair construction and its limits

Start with the missing conventional baseline on our existing targets. For the
binary RoBERTa output layer, write the augmented feature as `z = [h; 1]` and its
original class-1-minus-class-0 margin as `m = vᵀz`. A correction `δ` changes the
margin to `(v + δ)ᵀz`. For signed label `s ∈ {-1, +1}`, a desired margin gives
the exact affine constraint `s zᵀδ ≥ τ − s m`.

Minimize `||δ||² / 2` subject to repair constraints and protection constraints on
currently correct fitting examples. The intercept participates in this declared
metric. Apply half the correction to class 1 and subtract half from class 0,
including their biases. This changes existing target weights, retains the shared
logit direction, and needs no extra deployed component. Fit both a joint repair
and one candidate per fitting regression: failure of the all-at-once problem
would not rule out a useful subset repair.

This is conventional constrained optimization, not an original editor. Solver
convergence and numerical residuals must be recorded. A time limit or failure to
converge is not proof of infeasibility. Even a valid impossibility certificate
would concern only the specified finite constraints and allowed head update.
Exact preservation of sampled logits is stronger than preservation of decisions;
a full-rank preservation matrix does not prove that decision-preserving repair
is impossible. Final execution must use the real edited model, not just cached
features, and independent examples determine whether the patch generalizes.

For later internal edits, the same evidence could support `ΔW = U Vᵀ` updates.
One possible construction learns which input-feature directions distinguish
harmful uses from valid uses of a feature, while restricting output changes to
directions supported by correction evidence. Steer2Edit, AlphaEdit, MALMEN, ASTRA
and SWEET already cover much of this algebra. Any proposed difference must be
the learned acquisition of useful constraints or experimentally justified choice
of update basis. Test the real nonlinear model after every accepted patch;
linearized preservation is only a local approximation.

### The distinguishing experiment

Factor the comparison so an optimizer improvement cannot masquerade as investigator
learning. First keep the repair operator fixed and vary evidence acquisition.
Then keep evidence fixed and compare operator/localization choices. Finally compare
complete systems at their full costs.

| Comparison | Question answered |
| --- | --- |
| All permitted data + tuned head/constrained/low-rank repair | Is investigation needed when a conventional optimizer sees the available evidence? |
| Random, group-balanced, margin, uncertainty, feature-coverage and gradient-conflict acquisition | Does semantic experiment construction improve on inexpensive numerical selection? |
| Expert-written contrasts + fixed counterexample-refinement loop | Does learned program construction improve on a strong reusable handwritten investigation? |
| Appropriate DFR/projection/contrastive editor; small numerical learned selector | Does a language investigator add value beyond established repair and learned control? |
| Frozen, SFT, further-SFT and RL investigators with identical tools | Does RL improve experimental decisions beyond interface familiarity and extra supervised training? |
| Generated evidence replayed through the same conventional solver | Is the benefit evidence construction, optimization, or both? Charge evidence generation even when shared. |
| Fixed/random/edit-response/causal-influence locations with matched optimization | Does the proposed diagnosis actually help choose a useful repair? |

Freeze an open-loop schedule before the evaluated case's observations; do not
replay that case's successful adaptive schedule as the non-adaptive comparison.
Allow the conventional methods to use compute saved by avoiding LLM inference.
For applicable released learned editors, account for their pretrained advantage
and training cost; do not pretend a new minimal hypernetwork reproduces HiEdit.

An RL episode samples an investigation program, executes its tests and weight
changes, and scores the submitted patch on unseen episode examples. The reward
must distinguish valid repair, harmful edit and abstention, with useful-behavior
preservation gating repair credit. Report recovery, retained gains, new errors,
abstention, program failures and total costs separately. Do not choose reward
coefficients or final usefulness tolerances before the case contract supports them.
Training checker examples can support RL; they are never the protected final test.

Reuse means the same program bytes act on new observations without hard-coded
answers or target-specific parameter indices masquerading as generalization.
Split checkpoint/training lineages and failure-generating mechanisms before
creating variants. Rephrases and different seeds from one checkpoint family are
dependent cases. All already inspected HateCheck/CLIP data remain development
evidence. Generated tests need independent validity checks; unrestricted natural
language generation does not come with an automatic label oracle.

The hypothesis fails if the full-data solver or fixed numerical investigation
matches the trained system at lower complete cost, if gains disappear on unseen
lineages/contrast mechanisms, if the model merely memorizes published repairs,
or if apparent recovery damages required behavior. A good target patch is still
not evidence of investigator learning. A good explanation is still not a patch.

### Case choice and next milestone

Use the cached RoBERTa/HateCheck updates to complete the direct-weight repair
comparison now. This closes an important operator gap without training new targets
or downloading another model. Keep its strict existing preservation diagnostic.
It is a development experiment and cannot establish general transfer.

The completed direct-edit comparison changes the earlier practical picture:
on M2→M3, a conventional head patch corrected two separate-check errors, including
one regression, while preserving all 1,380 previously correct answers across
1,468 check examples. On M3→M4 the same frozen procedure abstained after its
candidate edits failed verification. These are small development results from
one model lineage. They establish neither an LLM advantage nor population-wide
preservation; bounded unresolved solves also prevent claiming exhaustive head
repair. [Stage 2 records the exact patches and results](02-cases-and-environment-research.md#direct-output-layer-experiment).

The next language-target route to assess is false-suggestion susceptibility in
a small pretrained model that answers the underlying questions correctly. Correct
suggestions, neutral questions and genuinely helpful corrections are preservation
controls: simply making a model disagree with the user is not success. Existing
WSP and IWIBench evidence makes this a concrete candidate, not a novel failure
family. The artifact audit in stage 2 records the unavailable fine-tuned Gemma
pairs and the separate, gated pretrained checkpoint; no reproduction is claimed.

Public Waterbirds checkpoints provide a potentially practical learned-shortcut positive
control with strong DFR/LADDER alternatives. They are trained on deliberately
constructed background correlations, not naturally occurring deployment failures.
Qwen looping is a closer generative example with released repairs, but long
generation and strong LP/steering alternatives make it a comparison to justify,
not the automatic first large experiment. Do not select a case because we know
an LLM wins or hide a simpler remedy because it lacks weight edits.

The coherent milestone is a working weight-repair environment, strong numerical
repair and evidence-acquisition comparisons, and a justified population of cases
for investigator learning. Then stage 3 selects an investigator using those actual
tasks and measured costs. Research should resolve this milestone rather than
spawn separate projects for every paper. Paid compute and substantial target or
investigator training remain unauthorized. Neither local inference nor a successful
small solver establishes that full RL training fits the USD 100 / EUR 100 ceiling.

### Decision after the fixed-pool evidence-selection comparison

The completed development comparison supports **stopping selection from an already
labelled, fixed example pool as the main investigator RL objective**. Retain its
optimizer, permanent-weight intervention path and conventional policies as tools
and baselines. This is a decision about where to invest effort, not a proof that
no learned policy could help or that these target errors are irreparable.

On the first text update, ordinary full-data repair corrects three update
regressions and five total errors with zero CHECK losses. Adaptive preservation
selection corrects one more regression but introduces a new error. On the newly
measured Waterbirds target, full/adaptive method pairs submit byte-identical
selected patches, and every nontrivial selected repair damages previously correct
CHECK answers despite zero FIT/VERIFY losses. All 381 Waterbirds constrained fits
meet the numerical optimality checks. This failure to preserve behavior therefore
cannot be attributed to unfinished optimization on that case. The other update
and unchanged control produce abstentions. Exact results and limitations are in
[stage 2](02-cases-and-environment-research.md#finite-evidence-selection-decision-study).

The immediate proposal after this comparison was to construct evidence revealing
a repair's unwanted effects before submission. That proposal, superseded by the
broader user direction in section 15, was **one complete
experiment-construction-to-weight-repair benchmark**: programs construct new
controlled contrasts, measure responses that distinguish explanations, and turn
the observations into correction and preservation constraints for the same
numerical editor. Labels must be justified independently of the investigator;
foreground-preserving background changes using audited source images/masks are
one concrete substrate to assess. Split source assets and target lineages before
creating related variants. Existing Waterbirds can develop the machinery but is
now exposed; it is not reserved final evaluation.

The benchmark must connect experiment construction, actual permanent edits,
independent checking on untouched original inputs and unused contrast combinations,
and fresh replay. Give conventional methods the same transformations, metadata
and information: include every feasible systematic contrast, stratified/random
acquisition and adaptive numerical acquisition. Attribute any benefit to new
evidence, changed optimization or added cost separately. Do not hide information
or make an otherwise cheap exhaustive baseline expensive to create an LLM role.

Before committing to investigator training, demonstrate that new experiments can
change useful repair outcomes, that their selection contains meaningful learnable
decisions, and that independent cases, reliable rewards and complete learning costs
are adequate. **An untrained LLM need not already beat the strongest software**;
the later frozen/SFT/RL comparison tests whether learning creates that advantage.
At that decision, further investigator trials were paused. Section 15 records the
subsequent authorization for the broader local research workspace. Keep one
investigator, an ordinary executor and an independent checker initially; the
preservation contract remains unchanged. Originality is still unestablished.

## 15. Open neural-model research workspace

**Current direction, 2026-11-13; implementation and development results updated November 14.**
The user clarified that the intended investigator should identify recurring
problems in neural models, choose its research strategy, consult relevant sources,
and create and reuse its own tools from a small initial toolbox. A prescribed
example selector, contrast generator or fixed editor is too narrow. The earlier
comparisons tested those restricted interfaces; they cannot determine whether
this broader capability is learnable or useful. Their measured outcomes remain
valid, and their numerical methods remain strong tools and comparisons.

The task specifies useful outcomes and access permissions. It does not specify
the investigative method. A local Python workspace should expose permitted
development data, actual target parameters and ordinary numerical libraries
including PyTorch, NumPy and SciPy. The investigator can author modules, inspect
weights and activations, differentiate, construct experiments, implement an edit,
run it, inspect errors and results, revise, or abstain. A research broker supplies
recorded primary-source material. Its methodology and reusable code remain
editable; no head solver, contrast family or prescribed investigation sequence
defines the action space. The existing operators are optional starting tools.
Resource limits still apply to all execution.

### Closest work and practical implications

| Primary source | What already exists | Implication for Quiblet |
| --- | --- | --- |
| [MLGym (2025)](https://arxiv.org/html/2502.14499), [shipped agent interface](https://github.com/facebookresearch/MLGym/blob/main/configs/agents/default.yaml) | An open command-line ML researcher edits and executes code, observes results, searches literature and submits artifacts across 13 tasks. The reported study benchmarks prompted frontier models; a Gym interface enables subsequent RL research. | Adopt the open workspace pattern. Research-agent orchestration is established. Its repeated `validate` and final `submit` use the same reported test population; our development feedback and protected final checker must remain distinct. |
| [LATM (2023; revised 2024)](https://arxiv.org/html/2305.17126v2), [tool-making implementation](https://github.com/ctlllll/LLM-ToolMaker/blob/main/toolmaker.ipynb) | A model builds reusable Python tools, executes and validates them, and caches wrapped functions for later tool users. The released notebook records execution errors and retries. | Tool authorship, debugging and amortized reuse are established. They do not themselves establish investigator parameter learning or neural-model research capability. |
| [ReSkill (2026)](https://arxiv.org/html/2606.01619v2), [official implementation](https://github.com/amazon-science/reskill) | GRPO updates agent weights while a skill creator evolves conditional guidance injected into prompts. Skill versions compete within rollout groups. Main experiments use Qwen3-4B/8B policies and an external Claude creator; skills are structured instructions, not unrestricted executable research tools. | Joint policy/skill evolution is established. Distinguish learning in weights from accumulated guidance and code, preserve skill versions in trajectories, and count creator compute. The released implementation is a veRL extension, not a measured local-Mac training solution. |

These papers and artifacts were inspected, not locally reproduced. This focused
comparison establishes overlap, not an exhaustive novelty finding. Section 14's
weight-programming, learned-editing and model-investigation systems remain close
comparisons too. Combining their familiar components is insufficient evidence
of an original contribution.

### Proposed contribution and distinguishing experiment

The proposal is an **outcome-trained researcher that learns to choose, create
and reuse investigative methods across learned-model problems**, producing useful
weight changes that survive independent checks. The investigator may discover
which problem to pursue within a declared task population; the checker assesses
submitted claims and patches without accepting investigator-invented correctness
labels. No reward is earned merely by writing more tools or a convincing report.

Within a run, research, coding and revision adapt its workspace and strategy.
Across training investigations, RL updates the investigator's parameters using
independently measured outcomes. Persistent code or notes are a separate learning
channel. Record which model and library versions produced each trajectory.

Compare frozen, SFT and RL investigators with the same workspace, initial toolbox,
reference access and complete budget, alongside strong conventional repair
systems. Give a frozen investigator the trained system's frozen reusable library
as a crucial comparison; also evaluate the trained weights with the common
initial library. This separates improvement in the policy from improvement in
external code or memory. Tool removal or exchange can then test a specific reuse
claim. All arms may write temporary code during a held-out investigation.

Split targets and checkpoint/training lineages before related variants are
constructed. Freeze persistent libraries and comparison rules before final
evaluation; keep final answers and examples outside every research workspace.
Only the immutable submitted parameter data reach the trusted checker: it reloads
the original architecture, applies the patch and evaluates ordinary inference,
preservation and replay. Research code cannot redefine the final evaluator.
Report verified repair and preservation, failed investigations, abstention,
transfer and full costs, including research, tool creation and training.

The local research workspace is now integrated and tested. Qwen's supervised
episode ended without a tested strategy; both new full-visible-pool conventional
patches violated preservation on separate examples. Earlier conservative repairs
remain valid historical references. [Stage 2](02-cases-and-environment-research.md#independent-results-and-decision)
and [stage 3](03-model-research.md#completed-episode-and-interpretation) retain the
results and limits. These outcomes do not rule out the broader learned researcher.
The exposed populations cannot establish protected transfer. Establish
consequential research choices, usable outcome variation,
trustworthy rewards, adequate distinct cases and measured costs before committing
to RL. A frozen investigator need not already beat the best software: the training
experiment tests whether learning creates that advantage. No paid inference or
substantial investigator training is authorized by this implementation milestone.
