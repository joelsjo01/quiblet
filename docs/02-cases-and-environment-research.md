# Cases and investigation environment

**Current scope:** repair unwanted learned behavior by changing target weights.
The user's clarification supersedes the inference-diagnosis branch below. See
[the weight-repair revision](#return-to-weight-repair-case-audit-and-direct-edit-comparison)
and [stage 1, section 14](01-capability-research.md#14-return-to-learned-behavior-and-direct-weight-repair).
Historical results are retained with their original contracts and limitations.
The retired inference-failure implementation and its configuration are preserved
in [the source snapshot before cleanup](https://github.com/joelsjo01/quiblet/tree/4178754b5875e539b555f97169933844785de438).
They are no longer active commands; the investigator's separate prefix-cache
optimization remains part of the current runtime.

Stage 2 started 2026-11-11. This document records case selection, the execution
contract and measured results. Stage 1 selected selective repair of model-update
regressions while preserving useful adaptation; this stage tests whether that
choice has practical support. No investigator model or RL algorithm is selected.
The first integrated engineering milestone was verified on 2026-11-12.
The completed contrast-transfer study now rejects post-fit fixed-portfolio
verification as the primary RL objective for these cases. The
[decision below](#decision-and-next-substantive-work) reopens capability selection
while retaining the implemented execution and independent checking system.
The subsequent [inference investigation](#revised-capability-conditional-inference-investigation)
implements and verifies an authentic prefix-continuation failure and its published
remedy. That branch is now historical, outside the clarified project scope, and
does not establish an RL or originality result.

## Target selection and artifact evidence

Select **RoBERTa-base Dynabench M2 → M3** for the first development case. These are
two published binary text classifiers with the same hate/nothate label mapping.
M2 was trained using R0 and R1 data; M3 adds heavily upsampled R2 data. These names
refer to the target used *during* a collection round: M3 is not a model trained on
R3. The paper describes cumulative datasets, but does not establish that M3 was
initialized from M2's exact classifier weights. Treat this as a model replacement
within one common pretrained family, not a verified sequential warm-start.
[Model/training description](https://arxiv.org/html/2012.15761#S5),
[M2 artifact](https://huggingface.co/facebook/roberta-hate-speech-dynabench-r2-target),
[M3 artifact](https://huggingface.co/facebook/roberta-hate-speech-dynabench-r3-target).

The reason to start here is a practical same-task update: new adversarial training
data can improve some decisions while breaking previously correct decisions.
Switching checkpoints by task identity cannot select the correct answer within
this single task. A probability ensemble is nevertheless a serious alternative
and is implemented. Ground truth comes from published human annotations, not an
investigator or language-model judge. This is a research-constructed update with
human-authored synthetic text, not a naturally reported deployment incident.

The exact revisions, weight SHA-256 values, data revision and execution contract
are in [configs/dynabench.json](../configs/dynabench.json). Each checkpoint is
498,657,517 bytes. Both load as 124,647,170-parameter classifiers. Metadata,
tokenizer files and source data also receive recorded hashes. The dataset is
CC-BY-4.0; the inspected checkpoint cards do not specify a separate weight license.
Local research is the current use; redistribution rights remain unresolved.

| Alternative inspected | Concrete evidence | Decision |
| --- | --- | --- |
| BCWI text updates | Official repository at `fb2268c67706834632ec1427945fcf30a7218227` contains code and old/updated MASSIVE data; the full tree and release/branch inspection did not establish downloadable weights. | Strong experimental reference, but target training would be a separate resource decision. |
| Benayas text classifier variants | Public full/combined/incremental model names exist, but verified ancestry is missing and the linked notebook selects epochs on the original test set. | Reject as the initial independently checked update family. |
| CLIP task-vector/PAINT artifacts | Original repositories document suitable fine-tuning/patching procedures; accessible FusionBench CIFAR10/100 weights are later retrainings, not verified conversions of the original task-vector releases. | Selected for the continued study below; not measured in the original pilot. |
| Dynabench M3 → M4 | Published same-task models and dataset rounds exist. | Measured in the contrast-transfer study below; a related development update, not an independent lineage or mechanism. |

Sources: [BCWI code](https://github.com/amazon-science/regression-constraint-model-upgrade/tree/fb2268c67706834632ec1427945fcf30a7218227/nlp),
[Benayas source](https://github.com/benayas1/LLM-Augmentation/tree/8626036e4deed3acdda8228e368137550b048ff7),
[task vectors](https://github.com/mlfoundations/task_vectors),
[PAINT](https://github.com/mlfoundations/patching),
[FusionBench CIFAR100 checkpoint](https://huggingface.co/tanganke/clip-vit-base-patch32_cifar100).

Initial CIFAR100 inspection verified model revision
`73a39ad39bac23369aa89e67de15557cbe1566f4` and a matching Hugging Face dataset
mirror at `7de7416777eb0bca0194ab35ac1c1b297f1d6b26`. The vision weights are
349,847,824 bytes; that mirror's test parquet is about 24 MB. The continued study
instead acquires the **official CIFAR100 binary archive**, preserving the original
indices used by published duplicate annotations and avoiding a parquet dependency.
Exact settings are in [configs/clip_cifar100.json](../configs/clip_cifar100.json).
The model card's aggregate gain does not establish negative flips. Its published
head calls class 26 `cra`; this convention is preserved explicitly. Cross-task
preservation can often be solved by a two-checkpoint task router; the continued
study uses the same 100-class task at both endpoints. No protected final population
is claimed.

## Data independence and the population actually measured

**Correction from the continued-study audit (2026-11-12): the original pilot's
training-data independence claim was too broad.** The paper's v0.2.2 release
contains train/dev occurrences removed during v0.2.3 deduplication. Auditing both
releases at the same pinned repository revision finds **2 discovery examples and
4 check examples**, each in a separate retained group, matching known train/dev
text under the original normalization. Punctuation-insensitive normalization adds
**1 discovery example**, giving **3 discovery / 4 check examples and groups**.
Propagating the combined releases' matched-ID and duplicate-text relationships
finds no further affected retained groups. Exact IDs, source hashes and original
partition hashes are recorded in the
[overlap audit](../data/cache/hatecheck/original-dynabench-overlap-audit.json).
The audit used source text and relationships, not model predictions or checker
labels. Historical datasets, results and counts below remain unchanged; they are
development observations with this known contamination, not fully training-disjoint
checks. Policy/checker isolation and fresh-process replay do not resolve that
data-provenance limitation.

The public dataset has 41,144 rows in v0.2.3. Its official split labels alone are
insufficient: many original/perturbed pairs cross train/dev/test boundaries. The
loader unions matched IDs and Unicode-normalized, case-folded, whitespace-collapsed
duplicate texts **before** filtering or splitting. Components touching any
official train or dev row are excluded; genuine unresolved relatives are excluded
too (`NA` is the release's no-match sentinel). Remaining test components are split
by a fixed hash seed into discovery and separate development checks. These
original exclusions inspected v0.2.3 only, causing the limitation corrected above.
[Dataset and schema](https://github.com/bvidgen/Dynamically-Generated-Hate-Speech-Dataset/tree/36f9dc849626bc2f6d2e1c2861db556294a2a947).

This removes **2,750 of 4,120** nominal test rows. The retained population is:

| Partition | Examples | Related-example groups | R1 | R2 | R3 | R4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Discovery | 636 | 567 | 498 | 46 | 28 | 64 |
| Independent development check | 734 | 672 | 610 | 52 | 34 | 38 |

Within that release, filtering changes the population substantially. R1
dominates; later-round adaptation requires separate reporting and has limited
precision. Exact/normalized duplicate and published relation checks do not prove
absence of semantic templates, overlap with the original R0 corpora, or pretraining
contamination. The entire Dynabench checkpoint lineage is assigned to development
before any investigation variants. This is not reserved final evaluation, and
individual examples or rounds are not independent target-update cases.

## Execution choice and resource scope

The available local machine is an Apple M4 MacBook Air with 16 GB unified memory.
The initial Python 3.14.5 environment has no PyTorch, NumPy, Transformers, datasets
or pytest installation. No paid resources or substantial training are authorized.
The USD 100 initial budget and EUR 100 total ceiling cover the entire project.
Local execution time, downloads and storage will be recorded separately from
external monetary expenditure.

Use Python with ordinary PyTorch/Transformers execution. RoBERTa's supported
architecture, common tokenizer and inspectable parameter state make this the
smallest established stack that connects the real artifacts to interventions.
No additional intervention framework is needed. The investigator model, its
training framework and the RL algorithm remain unselected.

## Experimental contract and conventional comparisons

- Keep reference, updated and submitted target states distinct. Measure adaptation,
  regression recovery and preservation separately; rollback cannot count as
  selective repair when it discards the required gain.
- Establish case provenance and grouping before generating related variants.
  Shared pretrained ancestry does not support a claim of new-lineage transfer.
- Use separate discovery and independent-check examples. These first measurements
  are development evidence, not reserved final evaluation. Do not expose checker
  labels or outcomes to an executing investigation.
- Include unchanged targets, rollback, tuned interpolation and a task-appropriate
  numerical repair/search baseline. Keep easy cases in the case population.
- Record exact interventions, model/data revisions, configurations, raw outcomes,
  reset/replay checks and complete execution costs. Verify ordinary/no-op
  equivalence and cleanup after failed interventions.
- Healthy controls and failed searches must remain visible. Finding no acceptable
  repair does not prove that repair is impossible. Do not tune eligibility or
  success thresholds to manufacture headroom.

For this pilot, cohorts are fixed by reference/updated correctness on each data
partition: regression (correct→wrong), gain (wrong→correct), jointly correct and
jointly wrong. Report raw counts, whole-task and per-round accuracies, recovered
regressions and retained gains. Undefined ratios remain null. The initial
**observed Pareto improvement** diagnostic requires at least one recovered
regression and zero losses among the updated model's correct examples, with gain
and jointly-correct losses separately visible. It is a strict finite-set
diagnostic, not an application utility threshold or a population guarantee.
It does not filter the screened case population. Unsuccessful trade-offs remain
in the discovery traces. No final success threshold is inferred from this pilot.

Freeze the selector before checking: maximize discovery recovery subject to both
loss counts being zero, prefer smaller changes on ties, and return unchanged when
no recovery is found. The independently checked candidate is selected once per
method. The checker runs in a separate command after all submissions are fixed.

| Method | Search | Deployment representation |
| --- | --- | --- |
| Unchanged / rollback | Fixed endpoints | One model |
| Scalar interpolation | Eleven coefficients from 0 to 1 | One model |
| Probability ensemble | Eleven coefficients; reuse identical endpoint evaluations | Two models, usually two forwards per new input |
| Adaptive block search | Same scalar grid, then bounded observation-dependent block moves; at most 39 evaluations plus description | One model |
| Binary decision threshold | Exact finite sweep of the updated model's discovery probabilities; one cached endpoint observation | One model and a scalar decision rule |

Block search can pass through candidates with preservation losses while searching;
the returned submission must satisfy the strict discovery selector. Its
exploration penalties are a numerical search heuristic, not the repair reward.
This is a substantive initial numerical baseline, not a claim to have exhausted
CARE/NeuRecover-style localization, gradient optimization or a tuned adaptive
portfolio. All current methods share information and intervention permissions.
Future investigator comparisons must include stronger relevant methods and give
them the compute saved by avoiding investigator inference/training.

Decision-threshold tuning is an especially cheap conventional alternative for a
binary classifier. It was added before any independent checks, and the completed
comparison was rerun with frozen source identities. The initial run is retained
and counted. The threshold operates on float64-renormalized binary probabilities
so threshold 0.5 agrees with argmax even after float32 roundoff. The raw model
probabilities remain unchanged; the checker separately applies the recorded
decision rule. [Decision-threshold reference](https://scikit-learn.org/stable/modules/classification_threshold.html).

## Implemented interface and protections

The working strategy interface is a Python function `investigate(api)`. It can
inspect permitted discovery examples, evaluate a chosen subset, adapt later
experiments to earlier observations, and return executable intervention data.
The first parameter interventions are scalar/blockwise interpolation across
12 encoder layers, embeddings and classifier, plus probability ensembling.
Binary decision-threshold changes are also supported. Both probabilities and
predicted labels are observable on permitted discovery examples, equally for all
methods.
This deliberately limited first backend does not establish that interpolation
coefficients are an adequate final investigation language. Additional inspections,
gradients or repair actions require their own correct implementation and matched
baseline access, rather than being excluded to favor the investigator.

The controller owns budgets, candidate validation and all model execution.
Generated code runs under macOS Seatbelt with no network, project/cache/checker
reads, writes or process spawning. It communicates through bounded JSON messages.
The worker has CPU/file-descriptor limits and a separately monitored 512 MiB
resident-memory limit. Unsupported or unavailable OS isolation fails closed.
This host-specific executor will need an equivalently tested boundary for Linux
training. A parent deadline is checked between target batches; a running batch
can finish after the deadline. The worker is independently terminated on timeout.

Weights reset to the updated checkpoint in `finally`, including after errors;
RNG state and inference mode are restored. Historical checkpoint buffers are
validated, label/tokenizer/config correspondence is checked, and loading uses
PyTorch's restricted `weights_only` path. Input-token hashes, truncations,
dependency/source hashes, exact operations, raw probabilities and costs support
fresh-process replay. Checking rejects changed artifacts or execution/scoring
source after selection. No policy-provided success claim is trusted.

These implementation choices follow the installed-version
[PyTorch module/state documentation](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Module.html)
and the [Transformers RoBERTa implementation](https://huggingface.co/docs/transformers/model_doc/roberta).

## Implementation and results

The implementation and comparison run locally. The first measured
64-example workload executed 160 target-example forwards including reset checks
in 4.66 forward seconds; loading took 7.90 seconds. Ordinary/no-op and post-error
logits matched exactly, and the restored state hash matched the updated model.
This small profile is only a feasibility measurement, not the main result.

The initial five-method discovery sweep took 445.54 seconds and 30,560 physical
target-example forwards, with about 2.00 GB peak process RSS. Endpoints are shared
setup observations. Probability ensembles reuse their cached outputs, making
search much cheaper than rerunning two models at every coefficient; deployment
still requires the declared checkpoint(s). Discovery traces record both actual
forward work and logical deployment-example counts, plus padded tokens, reset,
loading and wall time. Earlier setup, profiling and this superseded sweep remain
part of the resource record rather than disappearing into the final run.

At the final pre-comparison check, **78 tests and 38 subtests passed**, including
real OS isolation, conservative data grouping, corrupted/relocated artifact
rejection, independent scoring, baseline selection, threshold edge cases,
exception cleanup, RNG restoration and failed-forward cost accounting.

### Independent development results

The final six-method discovery run took **411.41 seconds**, including loading,
reset verification and 30,560 physical target-example forwards. With common
endpoint observations already prepared, scalar interpolation used 85.07 seconds
and 5,724 additional forwards; adaptive block search used 304.64 seconds and
23,532 forwards. Ensemble and threshold selection took 0.10 and 0.08 seconds,
respectively, using cached endpoint probabilities. These incremental figures
exclude shared setup and must not be presented as complete standalone costs.
The independent checking command took another **96.33 seconds** and 5,872
forwards, including repeated execution of identical submitted candidates.

| Partition | Reference correct | Updated correct | Regressions | Gains | Jointly correct | Jointly wrong |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Discovery | 529 / 636 | 565 / 636 | 30 | 66 | 499 | 41 |
| Independent check | 642 / 734 | 672 / 734 | 22 | 52 | 620 | 40 |

The updated model improves aggregate check accuracy from **87.47% to 91.55%**
while introducing 22 mistakes on examples the reference classified correctly.
Those are improvements from the published target update, not Quiblet training.

| Frozen submission | Check regressions recovered | Check gains retained | Jointly-correct losses | Observed Pareto improvement |
| --- | ---: | ---: | ---: | --- |
| Unchanged updated model | 0 / 22 | 52 / 52 | 0 / 620 | No |
| Full rollback | 22 / 22 | 0 / 52 | 0 / 620 | No |
| Interpolation, ensemble, block search, threshold (each selected unchanged) | 0 / 22 | 52 / 52 | 0 / 620 | No |

All four repair methods abstained under the frozen discovery selector. This is
not a verified repair result. It also does not prove that a feasible repair is
absent or that an RL investigator would find one. For example, a block-search
candidate recovered 9 of 30 discovery regressions, lost 4 of 66 gains and lost no
jointly-correct examples. That is a recorded trade-off, not a valid submission
under the pilot rule; it was not independently checked or substituted after
seeing check outcomes. All such candidates remain in the raw discovery trace.

| Check round | Examples | Reference correct | Updated correct | Regressions | Gains |
| --- | ---: | ---: | ---: | ---: | ---: |
| R1 | 610 | 559 | 571 | 14 | 26 |
| R2 | 52 | 34 | 44 | 3 | 13 |
| R3 | 34 | 22 | 26 | 2 | 6 |
| R4 | 38 | 27 | 31 | 3 | 7 |

Small later-round counts and shared provenance limit the evidence. The checker
also emits Wilson intervals assuming independent examples; related examples and
templates mean these are not justified population-level coverage claims. We do
not infer mechanism or new-lineage generalization from this single update.

Raw records: [final discovery](../artifacts/stage2-discovery-final.json),
[independent check](../artifacts/stage2-check.json),
[initial discovery sweep](../artifacts/stage2-discovery.json),
[initial acquisition receipts](../artifacts/acquisition-initial.json),
[first profile](../artifacts/profile.json), and
[frozen runtime/configuration source](../artifacts/stage2-source.zip).
These are local generated artifacts; model weights and data caches are excluded
from Git. Runtime source archive SHA-256:
`f1a1973434800e8cdd82ebd1287dcb3ffaa62b54d3d57ed1e5c8131faa3230fe`.

The complete six-method healthy control used identical reference/updated weights.
Every selected submission preserved all updated predictions and made no repair
claim on its independent checks. The unchanged submission and the actual full
rollback operation were then replayed in separate fresh Python processes: both
reproduced all 734 check predictions with **zero maximum absolute probability
error**. The five original methods also reproduced every discovery candidate and
prediction when rerun with the completed interface.

Verification records: [healthy discovery](../artifacts/stage2-healthy-discovery.json),
[healthy check](../artifacts/stage2-healthy-check.json),
[unchanged-submission replay](../artifacts/stage2-replay-block_search.json), and
[rollback replay](../artifacts/stage2-replay-rollback.json).

Including the first profile, initial and final sweeps, independent checks,
healthy control and both replays, recorded target execution totals **81,520
example forwards**. Installed dependencies occupy about 1.0 GB, target/data cache
974 MB, and raw artifacts about 11 MB before the final small replay records.
Acquisition receipts and per-run costs remain separate and inspectable. Package
setup/research time and local electricity are not fully priced; these measurements
do not establish complete project-budget feasibility. No investigator has been
run or trained, no target training was performed, and no paid compute was used.

## Continued study: HateCheck semantic contrasts

The extension uses the official **HateCheck** collection at revision
`3490854f969111a32c55c05f0d9788b471337fa9`, under CC-BY-4.0: **3,901 full-source
cases**, including **3,728 validated cases across 29 functionalities**. Published
human labels, template IDs, contrast references and identity metadata support
semantic comparisons. It reuses the same M2/M3 checkpoint bytes and case-group
identity; this is a new development-example distribution within the existing
update, not another checkpoint lineage or a reserved final population.
[Official artifact/schema](https://github.com/paul-rottger/hatecheck-data/tree/3490854f969111a32c55c05f0d9788b471337fa9),
[HateCheck paper](https://arxiv.org/html/2012.15606).

The Dynabench paper reports evaluation on HateCheck and acknowledges normalized
text matches and overlapping adversarial approaches. This does not establish an
untouched benchmark or exclude all historical tuning exposure.
[Dynabench overlap discussion](https://arxiv.org/html/2012.15761#S6.SS3).
Preparation therefore uses both official Dynabench v0.2.2 and v0.2.3 at revision
`36f9dc849626bc2f6d2e1c2861db556294a2a947`. It unions matched IDs and normalized
duplicates across the full combined sources before excluding every text in a
component touching train/dev. Normalization applies NFKC, case folding, removal
of Unicode punctuation and whitespace collapsing. The combined graph has
**26,025 components**, **24,794 touching train/dev**, and **zero unresolved
references**. Its exclusion set contains **39,706 normalized texts**, including
**36,959 distinct direct train/dev texts**.

HateCheck grouping likewise precedes filtering: union full-source case/template
IDs, case and template references, and normalized duplicate case/template text.
Unvalidated cases remain in this graph, so removing one cannot break a relation
between retained cases. Any matching full-source case excludes its entire
component before retaining validated examples. The audit finds **18 matching
full-source cases** (17 matching round 1 text and 1 matching round 2), requiring
removal of **270 validated cases in 6 components**. Expanding the exclusion set
to target test relatives introduces no additional HateCheck exclusions.

The remaining **3,458 validated cases in 272 components** are split by SHA-256
parity using the fixed seed `quiblet-stage2-hatecheck-v1` and each full component's
smallest numeric case ID. These rules were fixed before predictions.

| Partition | Examples | Template/contrast components | Hateful | Non-hateful |
| --- | ---: | ---: | ---: | ---: |
| Discovery | 1,990 | 147 | 1,408 | 582 |
| Separate development check | 1,468 | 125 | 973 | 495 |

Both partitions contain all 29 functionalities and 7 nonempty identity categories,
with at least 4 components per functionality. This is a template/contrast-component
holdout; functionalities occur on both sides. R0, pretraining and broader semantic
overlap remain unverified. Additional examples from this update do not establish
case-level transfer or a protected final evaluation.

[Configuration](../configs/hatecheck.json) pins source URLs, revisions, SHA-256
values, the split seed and the unchanged strict preservation contract.
[Preparation manifest](../data/cache/hatecheck/manifest.json) records acquisition,
grouping/exclusions, partition hashes and reused model artifacts.
[Preparation tests](../tests/test_hatecheck.py) cover full-source relationship
propagation, rejected-case bridges, deterministic disjoint splits and artifact
tampering; **17 tests passed**. No target inference was needed to establish these
data counts or grouping rules.

### HateCheck measured comparison

All seven frozen programs completed. The confidence gate selected a rule that
recovered **9 of 56 discovery regressions with no discovery losses**. On separate
components it recovered **3 of 37 regressions but lost 3 of 180 gains**, with no
jointly-correct losses: **it fails the unchanged preservation diagnostic**.
The recoveries and losses each span three different check components. This is
direct evidence that a perfectly preserving discovery rule can fail on unseen
templates, not evidence of a verified repair.

| Partition | Reference correct | Updated correct | Regressions | Gains | Jointly correct | Jointly wrong |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Discovery | 1,689 / 1,990 | 1,852 / 1,990 | 56 | 219 | 1,633 | 82 |
| Separate check | 1,237 / 1,468 | 1,380 / 1,468 | 37 | 180 | 1,200 | 51 |

Ensemble, threshold and both interpolation programs selected unchanged. Full
rollback recovered all 37 check regressions and lost all 180 gains. No method
established a successful selective repair. These remain development outcomes;
there is no investigator learning or new-lineage claim.

Counterexample-first interpolation selected exactly the same candidate as the
full grid using **1,152 versus 17,910 additional target-example forwards**
(93.57% fewer), taking **3.85 versus 35.85 seconds** inside the worker. The shared
endpoint setup is excluded from those incremental figures. Including loading,
reset and all strategies, discovery took **52.29 seconds / 23,074 forwards**;
independent checking took **8.61 seconds / 2,936 forwards**. The checker now reuses
identical submissions and already computed endpoints, unlike the original pilot.
This conventional efficiency gain raises the bar for a learned investigator;
it does not establish learning or a new algorithm.

The gate uses the reference when its confidence is at least
`0.9995313882827759`, the updated confidence is at most `0.9998041987419128`, and
the reference predicts non-hateful text. Conditional fresh-process replay matched
all check probabilities exactly. It executed **1,468 updated + 147 reference
forwards**: the reference eligibility fraction was **10.01%**, while storage still
requires two checkpoints. This measured replay supports the conditional execution
path; it does not make the rejected repair valid. The logical `2N` gate accounting
is a conservative bound, not an actual deployment-forward count.

Both new methods abstained on identical healthy checkpoints; unchanged and
rollback controls also preserved every independent-check prediction. Raw records:
[discovery](../artifacts/hatecheck-discovery.json),
[check](../artifacts/hatecheck-check.json),
[conditional replay](../artifacts/hatecheck-replay-gate.json),
[healthy discovery](../artifacts/hatecheck-healthy-discovery.json),
[healthy check](../artifacts/hatecheck-healthy-check.json), and
[local profile](../artifacts/hatecheck-profile.json).

## Continued study: CLIP on CIFAR100

The second target family pairs OpenAI CLIP ViT-B/32 with the published FusionBench
CIFAR100 vision fine-tune. Both classify the same images into the same 100 labels,
so task identity cannot choose the correct checkpoint. This adds a different
architecture and modality to the RoBERTa study. The fine-tune card describes
vision-only Adam training for 4,000 steps at learning rate 1e-5 and batch size 32;
its aggregate accuracies are author results, not Quiblet measurements. These
weights are not verified conversions of the original task-vector release.
[Fine-tune card](https://huggingface.co/tanganke/clip-vit-base-patch32_cifar100/blob/73a39ad39bac23369aa89e67de15557cbe1566f4/README.md).

The classifier retains the base visual projection, logit scale and text-derived
head. Each class uses the published 18 prompts: normalize each projected text
embedding, average, then normalize again. Class order, underscores and the class
26 spelling `cra` remain fixed; the original dataset calls that class `crab`.
Correcting it would be a separately declared intervention. Images use the explicit
PIL backend with the base checkpoint's bicubic resize, center crop and normalization.
The implementation handles verified historical position buffers and current
Transformers vision-state naming. Base weights use restricted `weights_only`
loading; the fine-tune uses safetensors. Checksum verification, endpoint resets
and a frozen-head identity check precede outcome interpretation.
[Published classifier](https://github.com/tanganke/fusion_bench/blob/a0fbc8b79abfdb36b7a40a01218c8d0d5978a836/fusion_bench/models/hf_clip.py),
[class names and prompts](https://github.com/tanganke/fusion_bench/blob/a0fbc8b79abfdb36b7a40a01218c8d0d5978a836/fusion_bench/tasks/clip_classification/cifar100.py).

Official split labels alone are insufficient here too. Acquisition parses fixed
binary archive members without unpickling data, verifies label order, and groups
exact RGB duplicates across training and test images. It also unions the ciFAIR
authors' published test–train and test–test relations before filtering. All three
annotation judgments are included: exact duplicates, near-duplicates and highly
similar images. Including the last category is explicitly conservative. Entire
components touching training images are excluded; every remaining test component
is assigned to discovery or independent development checking by the fixed hash
seed. Selection does not use predictions. This addresses documented relatives,
not all possible visual similarity or CLIP pretraining overlap.
[Original data](https://www.cs.toronto.edu/~kriz/cifar.html),
[pinned duplicate annotations and definitions](https://github.com/cvjena/cifair/tree/4c2764277f5fda8fec6784a78c1818eab13236c5/meta).

Comparisons retain rollback, interpolation and probability ensembling, and add
counterexample-first evaluation of the same interpolation grid and a conventional
confidence gate between endpoints. Cached outputs reduce search costs; ensemble
deployment still uses both checkpoints, and a gate must execute the reference on
inputs selected by its observable rule. No oracle routing is allowed.

Local acquisition and target inference are authorized; paid compute and training
remain unauthorized. OpenAI's CLIP repository is MIT-licensed, while the inspected
fine-tune card supplies no separate weight license. Redistribution rights are not
inferred from public availability.
[OpenAI CLIP license](https://github.com/openai/CLIP/blob/main/LICENSE).
Historical fine-tuning data revision, seed and
checkpoint-selection details remain unverified. This whole CLIP lineage is
development evidence; other task fine-tunes of the same base do not create
independent lineages. One additional update does not establish a sufficient
training population or learnable repair headroom.

Preparation found 26 exact duplicate relations, loaded 891 published test–train
and 104 test–test relations, and excluded **899 of 10,000 test images** through
whole-component training overlap. The retained population is:

| Partition | Images | Related-image components | Classes |
| --- | ---: | ---: | ---: |
| Discovery | 4,560 | 4,546 | 100 |
| Separate development check | 4,541 | 4,525 | 100 |

The target has **87,456,000 editable vision parameters** and **87,900,417 total
deployed parameters**, including the fixed projection, classifier and logit scale.
The separate text encoder constructs the head at load time; all 1,800 prompt
evaluations and their time are recorded. A 64-image profile plus reset checks used
160 image forwards in **1.26 forward seconds**; loading took **5.69 seconds**,
including **2.44 seconds** constructing the head. Ordinary/no-op and post-error
outputs matched exactly, and state/head hashes were unchanged. These are local
feasibility measurements, not accuracy results or learning evidence.
[Configuration](../configs/clip_cifar100.json),
[manifest](../data/cache/clip-cifar100/manifest.json),
[initial acquisition receipts](../artifacts/clip-acquisition-initial.json),
[profile](../artifacts/clip-profile.json).

### CLIP measured comparison

All six frozen programs completed. The exact confidence rule recovered **5
discovery regressions with zero discovery preservation losses**. On separate
images it recovered **3 regressions but lost 4 gains**, with zero jointly-correct
losses. It therefore **fails** the same diagnostic. The rule is not repaired or
retuned after this result. Ensemble and both interpolation programs selected
unchanged; rollback recovered all regressions while discarding all gains.

| Partition | Reference correct | Updated correct | Regressions | Gains | Jointly correct | Jointly wrong |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Discovery | 2,902 / 4,560 | 4,015 / 4,560 | 133 | 1,246 | 2,769 | 412 |
| Separate check | 2,816 / 4,541 | 3,948 / 4,541 | 122 | 1,254 | 2,694 | 471 |

The full grid and counterexample-first strategy selected exactly the same
unchanged candidate. Their additional model work was **41,040 versus 1,152 image
forwards** (97.19% fewer), and incremental strategy wall time was **249.62 versus
8.86 seconds**. These are measurements from one execution, not repeated timing
estimates. Shared endpoint setup alone used 9,152 forwards including reset checks.
Full discovery took **318.82 seconds / 51,344 forwards**, including all methods,
loading and classifier-head construction. Separate checking took **65.15 seconds
/ 9,082 forwards**. Cached ensemble and gate selection took 0.10 and 0.57 seconds
after setup; neither provides free deployment inference.

The submitted gate uses reference confidence at least `0.627951979637146` and
updated confidence at most `0.48169782757759094`, without a class restriction.
Its independent-check reference eligibility fraction is **163 / 4,541 = 3.59%**;
both checkpoint states remain necessary. Raw records:
[discovery](../artifacts/clip-discovery.json) and
[independent check](../artifacts/clip-check.json).
Fresh-process conditional replay reproduced every probability exactly, using
**4,541 updated + 163 reference image forwards**. Classifier-head reconstruction
was included in loading; no tolerance was relaxed to pass replay.
[Replay record](../artifacts/clip-replay-gate.json).
The new gate and racing methods both abstained on identical healthy CLIP
checkpoints. Unchanged and rollback controls also preserved every check
prediction, with no repair claims.
[Healthy discovery](../artifacts/clip-healthy-discovery.json),
[healthy check](../artifacts/clip-healthy-check.json).

Across both domains, the submitted confidence rules passed discovery preservation
and failed separate-group preservation. This supports treating generalization of
intervention effects as a central research question. It does not prove a
particular causal explanation, absence of feasible repairs, or that an LLM would
outperform grouped numerical validation. The continued study deliberately tests
cheap confidence rules and identical-grid experimental allocation; it is not an
exhaustive block/localization/gradient repair portfolio or an RL comparison.

### Continued-study implementation verification

The frozen implementation passed **148 tests and 87 subtests**, including actual
OS isolation, the process-exit monitor fix, whole-group data exclusions, vision
preprocessing/state mapping, bounded multiclass observations, unambiguous image
indices, exact gate selection against an exhaustive oracle, and racing selection
against the full grid. A synthetic 5,000-example all-survivor case verifies that
the racing strategy fits the declared call and output limits; that fixture is
not behavioral evidence from a target model. Both real studies selected identical
full-grid/racing candidates. A separate count reconciliation from raw check
predictions reproduced every reported recovery and loss.

Runtime, strategy, test, configuration and dependency sources are preserved in
[the continued-study archive](../artifacts/stage2-continued-source.zip), SHA-256
`2bbeacd079fcfabd8c771e1d1d4a537a2d7e7590f59e5d84f48f11080a260df9`.
All archived files matched the executed sources after the comparisons. The
original archive and contaminated pilot records remain untouched. New code
cannot silently replay old reports: source guards require their archived version.

The CLIP acquisition recorded **1,127,258,256 downloaded bytes across 13 files**
and **1,619.42 seconds**, mostly the official CIFAR archive transfer. Cached
preparation was then rerun with the final configuration; initial download receipts
were saved separately. HateCheck reuses the original model bytes. Downloads,
model execution, head construction and storage are resources even when external
compute charges are zero. These local timings do not establish affordable
investigator training or full project-budget feasibility.

The continued profiles, comparisons, checks, conditional replays and healthy
controls recorded **118,257 target-example/image forwards in 577.64 forward
seconds**, plus **10,800 CLIP text-head prompt evaluations in 14.66 seconds**
(head time is included in model loading). Together with the first study, recorded
target-example/image forwards total **199,777**. At completion, cached artifacts
occupy about **2.1 GiB**, raw reports/source archives **327 MiB**, and the Python
environment **1.0 GiB**. These records include unsuccessful candidates and
superseded runs; they exclude unpriced research/package-setup time and local
electricity. No investigator inference, target/investigator training or paid
compute occurred.

## Contrast-transfer study: frozen design

This comparison fixes repair construction and separates it from verification
order. Before new target inference, the original discovery components are split
by SHA-256 parity using `quiblet-contrast-transfer-v1`. HateCheck has **1,027 fit
examples / 73 groups** and **963 verification examples / 74 groups**; CIFAR100 has
**2,256 / 2,248** and **2,304 / 2,298**, respectively. Original check partitions
remain outside fitting, forecasting and adaptive verification. Previous outcomes
make the M2/M3 and CLIP analyses exploratory; reshuffling does not restore an
untouched evaluation. Group separation addresses selection overfitting without
assuming it disappears merely because validation exists.
[Cawley and Talbot](https://jmlr.org/papers/v11/cawley10a.html).

A third case uses the published **M3→M4** update with the exact same filtered
HateCheck partitions. M4 adds R3 training data, already covered by the original
whole-component R1–R4 train/dev exclusion. Its pinned revision is
`391c99ab8b3f65beb77746a2cf6ddf1ddf9817e6`; the 498,657,517-byte weight SHA-256 is
`772c0df34d14a88d2e212272794407d079730fae6b313b05c14396d1cad389ad`.
All five model/tokenizer metadata files match M2/M3. Direct warm-start ancestry,
R0/pretraining overlap and unpublished selection history remain unverified.
The preparation reused prior data and M3 bytes and acquired 500,014,818 bytes in
15.89 seconds. M4 example responses were uninspected at protocol freeze, while
HateCheck inputs/labels and M3 responses were known. This is prospective
**checkpoint-response transfer within a family**, not unseen-input or independent
lineage transfer.
[Pinned artifact](https://huggingface.co/facebook/roberta-hate-speech-dynabench-r4-target/tree/391c99ab8b3f65beb77746a2cf6ddf1ddf9817e6),
[training details](https://arxiv.org/html/2012.15761#S5),
[configuration](../configs/hatecheck_m3_m4.json),
[acquisition receipts](../artifacts/update-acquisition-initial.json).

All methods share one portfolio constructed exclusively on fit groups: the
eleven-point scalar grid, existing bounded 39-evaluation adaptive block search,
nine interior probability ensembles, exact confidence gates fitted on all fit
groups and five leave-fold-out subsets, and the exact binary threshold where
applicable. Identical interventions are deduplicated. The mandatory scalar grid
remains even when a healthy target makes the adaptive constructor abstain.
Candidates and numerical forecasts are saved before unknown verification
interventions execute. The complete response matrix is acquired for a common
prediction audit and reproducible policy replay; its cost remains explicit.

Two L2-regularized logistic heads forecast conditional harm on updated-correct
examples and recovery on reference-correct/updated-wrong examples. Thirty-five
fixed features describe observable endpoint confidence, margins, entropy,
disagreement and intervention coefficients; no labels or group IDs enter the
features. Fitting uses only fit outcomes with equal total weight per group.
Regularization is fixed at 0.01. Comparisons include pooled and per-candidate
fit-prevalence constants. The M2/M3 fit predictor is also frozen and transferred
to CLIP and M3/M4; its acquisition/fitting costs remain attributable. Brier scores
cover the same complete unknown-weight candidate×verification-example population,
with example and group-balanced reporting. These are correlated observations,
not additional independent update cases; probabilities are not assumed calibrated.

The repair selector still requires zero fit and verification preservation losses,
maximizes combined regression recovery, and prefers fewer deployed model copies,
smaller changes and stable candidate IDs on ties. Zero recovery means abstention.
The fit-only selector is an explicit ablation. Full verification is compared with
uniform order, gain-density order, protected-example-density order, reused
counterexamples, local predictor risk and frozen transferred risk. Any discovered
loss rejects a costly candidate; every survivor receives complete verification.
Completed verified methods must therefore select the same candidate. Their main
comparison is complete cost to that decision, not different success manufactured
by tiny observation budgets. All methods receive the fully computed verification
outcomes of endpoint-computable interventions at zero additional model forwards.

Canonical inference minibatches are the query unit so replay preserves padding
and batch composition; data splitting and prediction scoring still use related
components. Replay logs expose complete cost paths. Live replay of full and
predictor-guided verification measures actual additional execution with each
candidate installed across consecutive batches. It checks predictions,
probabilities, forward counts and reset. Simulated query savings alone are not
wall-clock savings. Worker call limits are bounded at 8,192; per-message, total
output, memory, file and network restrictions remain enforced.

Decision rules were fixed before the comparison outcomes. No eligible costly
candidates means no decision-relevant query-ordering work; no independently
preserved recovery leaves the downstream task unmet. Either rejects this
fixed-portfolio verification task as the primary RL objective, within the stated
case/operation scope. Better Brier scores alone do not rescue it, particularly
on candidates already ineligible for selection. Real cost savings and a valid
repair would establish a useful numerical baseline; stage 3 would still require
a concrete remaining decision that an investigator could improve after its
overhead, plus a credible separate learning/evaluation population. A failed
formulation should trigger a capability revision, not automatic additions of
operators, datasets or preservation tolerances.

## Contrast-transfer results

The complete comparison ran on all three updates. No submitted intervention
achieved an independently checked selective repair. The fit-only ablation again
found attractive rules that failed preservation on separate components; grouped
verification rejected most of them but did not guarantee a valid check outcome.
All counts below are recovered regressions / lost gains; every submitted candidate
had zero jointly-correct check losses.

| Update | Portfolio / unknown weight candidates | Costly candidates eligible after fit | Fit-only rule on independent check | Verified selection on independent check |
| --- | ---: | ---: | --- | --- |
| RoBERTa M2→M3 | 53 / 37 | 0 | Gate: 5 / 4, fails | Unchanged: 0 / 0, abstains |
| RoBERTa M3→M4 | 54 / 37 | 0 | Gate: 3 / 4, fails | Threshold: 0 / 1, fails |
| CLIP/CIFAR100 | 51 / 37 | 1 | Gate: 2 / 2, fails | Unchanged: 0 / 0, abstains |

M3→M4's selected threshold was `0.4848073436196637`: it recovered one fit
regression and none on verification, with no losses in either partition. Its
separate-check loss demonstrates the remaining generalization problem. This
update's check population contains 15 regressions, 54 gains, 1,365 jointly-correct
and 34 jointly-wrong examples. Full rollback recovers all 15 regressions while
losing all 54 gains; it is not a selective repair. M2→M3 and CLIP check cohort
counts remain those reported above.

Both text portfolios had already eliminated every costly weight candidate on fit
groups, so every verified method needed **zero additional verification forwards**.
CLIP retained only candidate 24, restoring the reference normalization parameters
while retaining all other updated vision weights. It recovered no fit regression
and passed fit preservation, but failed verification. The frozen methods all
rejected it and selected unchanged:

| CLIP verification order | Additional image forwards |
| --- | ---: |
| Full verification | 2,304 |
| Uniform, fixed seed | 448 |
| Gain-density contrast | 1,664 |
| Protected-example density | 1,056 |
| Reused counterexamples | 1,664 |
| Locally fitted predictor | 384 |
| Frozen M2→M3 predictor | 864 |
| Minimum protected-example margin, post hoc | 32 |
| Mean protected-example uncertainty, post hoc | 192 |

The two margin rules were added after the frozen comparison costs were known;
they are **post-hoc conventional baselines**, not preregistered wins or independent
confirmation. They use only endpoint outputs and verification labels already
available to every method, with the same candidate and final selector. There is
one failing batch among 72 equal-sized batches. Uniform random permutations have
an exact expected first-failure cost of 36.5 batches, or 1,168 images; the fixed
seed's 448 is one realization, not an estimate of average performance.

Fresh-process live execution reproduced every queried probability exactly and
restored target state. Full CLIP verification used **16.45 forward seconds**;
local prediction used **2.31**, minimum margin **0.33**, and mean uncertainty
**1.08**. Their measured whole live-run times, including loading, were **22.83,
8.65, 7.50 and 7.39 seconds**, respectively. These are single runs and additional
verification costs after shared fit construction, not end-to-end search savings.
The apparent 32-versus-192 forward advantage does not imply a wall-clock win in
these observations. Text live verification had no queries. Fresh-process replay
of each final selected intervention also matched all check probabilities exactly.

### Forecast quality and the simpler selection comparison

Group-balanced Brier scores below cover all 37 unknown weight candidates on
verification groups, including candidates already ineligible after fitting.
Lower is better. The reference is each candidate's group-balanced fit prevalence;
pooled constants, example averages and support counts are also in the raw reports.

| Case / event | Candidate constant | Local logistic | Frozen M2→M3 logistic |
| --- | ---: | ---: | ---: |
| M2→M3 harm | 0.06537 | 0.05782 | — |
| M2→M3 recovery | 0.14774 | 0.14222 | — |
| M3→M4 harm | 0.03336 | 0.02145 | 0.02699 |
| M3→M4 recovery | 0.22743 | 0.36581 | 0.21238 |
| CLIP harm | 0.02993 | 0.01956 | 0.02653 |
| CLIP recovery | 0.17432 | 0.13798 | 0.26747 |

All nonconstant heads converged. Local fitting took **0.044 / 0.033 / 0.077 CPU
seconds**, after the expensive target-response acquisition; forecasting took
**0.130 / 0.150 / 1.057 seconds**. Harm prediction improves in all three observed
cases, but recovery improvements and transfer are inconsistent. M3→M4's recovery
score covers only five verification components; many candidate×example outcomes
must not be treated as independent update evidence. Better prediction on rejected
candidates establishes neither useful experimental decisions nor causal explanation.

A separate **post-hoc endpoint-only reconstruction** retained only endpoint
weights, probability ensembles, confidence gates and thresholds, with the exact
same fit/verification selector. It selected the identical intervention in all
three cases. Those constructors do not use weight-search responses, so it would
remove **37,999 + 37,999 + 83,472 = 159,470 fit weight forwards**, as well as the
weight-verification work, without changing these observed selections. This is a
retrospective structural cost comparison, not a measured endpoint-only wall-clock
run. Existing independent-check outcomes are reused only for identical submitted
interventions. The actual full-matrix audit expense remains incurred.

### Verification, resources and preserved evidence

The M3→M4 identical-checkpoint control completed the same construction, forecast,
verification and checking path. All selectors returned unchanged with no false
repair claims or check prediction changes. Its numerical harm head correctly used
a constant zero outcome; recovery had no support and was explicitly marked as
such. The mandatory nine interior weight candidates were still audited. The
healthy workflow therefore records 8,667 simulated additional verification
forwards per verified method, although endpoint equality permits an earlier
abstention; this control establishes
correct behavior, not minimal execution cost.

The frozen experiment source passed **200 tests and 392 subtests**, including real
OS isolation, grouped separation, forecast freezing before unknown verification
responses, check-data inaccessibility, deterministic selection, predictor
serialization, source/artifact tampering and exact batch/reset replay. Changing
verification labels in the integration fixture did not change fitted candidates,
predictors or registered forecasts. The expanded 8,192-call bound was exercised
with a 5,856-call all-survivor fixture within message/output limits.

| Case | Complete matrix-build forwards | Matrix-build wall seconds | Independent-check forwards / wall seconds |
| --- | ---: | ---: | ---: |
| M2→M3 | 77,642 | 166.51 | 2,936 / 8.87 |
| M3→M4 | 77,642 | 186.18 | 2,936 / 9.10 |
| CLIP | 177,872 | 1,304.75 | 9,082 / 71.57 |
| Healthy M4 | 21,922 | 55.14 | 2,936 / 9.58 |

The build totals include shared endpoints/reset checks, fit construction and full
verification-response acquisition, including rejected candidates. Fit construction
alone took **79.21 / 88.84 / 602.63 seconds** on the three updates. Transfer retains
its source predictor's acquisition/fitting provenance; it is not free training.
Controller comparison and numerical analyses are recorded separately from model
execution. Replaying a cached matrix does not erase its acquisition cost.

Across four builds, four independent checks, eight live-verification runs and
three selected-intervention replays, this milestone recorded **383,357 target
example/image forwards in 1,794.55 forward seconds**, plus **12,600 CLIP text-head
prompt evaluations in 16.87 seconds**. Head construction is already included in
loading. Summed loading and intervention times are 69.26 and 41.43 seconds.
The available wall fields sum to 1,869.32 seconds, excluding the three selected
replays, whose reports record component times but omit a total wall field; this
is not a complete milestone wall total. Acquisition, controller and analysis
work are additional. Cumulative recorded target forwards are **583,134**, including
prior unsuccessful and superseded studies. At completion, cached data/checkpoints
occupy about **2.5 GiB**, raw reports/archives **624 MiB**, and the environment
**1.0 GiB**. Local electricity, research and setup time remain unpriced. No paid
compute, investigator inference or target/investigator neural training occurred.

Primary local records:

- M2→M3: [study](../artifacts/contrast-hatecheck/study.json),
  [comparison](../artifacts/contrast-hatecheck-comparison.json),
  [check](../artifacts/contrast-hatecheck-check.json),
  [selected replay](../artifacts/contrast-hatecheck-replay-selected.json).
- M3→M4: [study](../artifacts/contrast-m3-m4/study.json),
  [comparison](../artifacts/contrast-m3-m4-comparison.json),
  [check](../artifacts/contrast-m3-m4-check.json),
  [selected replay](../artifacts/contrast-m3-m4-replay-selected.json).
- CLIP: [study](../artifacts/contrast-clip/study.json),
  [comparison](../artifacts/contrast-clip-comparison.json),
  [check](../artifacts/contrast-clip-check.json),
  [selected replay](../artifacts/contrast-clip-replay-selected.json),
  [full live execution](../artifacts/contrast-clip-live-full.json),
  [predictor live execution](../artifacts/contrast-clip-live-predictor.json).
- Post-hoc analyses: [margin comparison](../artifacts/contrast-margin-comparison.json),
  [minimum-margin live run](../artifacts/contrast-clip-live-minimum_margin.json),
  [mean-uncertainty live run](../artifacts/contrast-clip-live-mean_margin.json),
  [endpoint-only reconstruction](../artifacts/contrast-analytic-all.json).
- Healthy: [study](../artifacts/contrast-healthy/study.json),
  [comparison](../artifacts/contrast-healthy-comparison.json),
  [independent check](../artifacts/contrast-healthy-check.json).

The exact executed runtime, strategies, tests, configuration and dependencies are
preserved in [contrast-source.zip](../artifacts/contrast-source.zip), SHA-256
`980f0932501ae571d5cf9ded749bf17a86ad611c1fe0ec6e4809d400da11fa31`.
After the frozen runs, a preparation-only fix replaced the new M4 configuration's
pin of volatile acquisition timing with a stable identity of source configuration,
partition/audit identities and artifact URL/size/hash receipts. Legacy exact
manifest pins still fail closed; no historical manifest or report was rewritten.
The final tree passed **208 tests and 394 subtests**. Offline re-preparation with
actual cached artifacts accepted timing/cache/absolute-path changes, verified all
21 receipts, downloaded zero bytes and retained identical partitions. Fresh
preparation uses a new destination when configurations differ. Because global
source guards include this helper, replay of the historical runs requires the
archived experiment source, not an edited source hash.

## Decision and next substantive work

**Reject ordering verification of this already fitted, fixed portfolio as the
primary RL objective on the present evidence.** The decisive findings are no
checked selective repair, no remaining costly verification decision in either
text case, and cheap conventional methods capturing the vision testing benefit.
The numerical predictor is a working baseline, not a trained LLM investigator.
Its prediction improvements do not fulfill the original useful-outcome claim.
This is a scientific result about the tested formulation, not evidence that
learning investigation in general is unnecessary or that no repair exists.

The scope matters: fit construction already executes substantial target
experimentation and removes bad candidates before verification begins. This
study does **not** test whether a learned program could construct a better
experiment, explanation test or intervention, or find a useful candidate more
cheaply. Those remain hypotheses requiring a different distinguishing experiment;
they cannot be used to reinterpret this negative result as success. Established
reusable editing programs, adaptive numerical search and simple learned
controllers remain comparators, including [WeightLoop](https://arxiv.org/html/2611.07319v1).

Reopen the stage 1/2 capability decision before selecting an investigator. The
next substantive work is to specify those earlier experimental decisions and
identify a reproducible population with useful independently checked outcomes,
then compare that formulation with authentic inference-failure investigation.
Carry the chosen formulation into an integrated experiment using the existing
execution/checking system. Require distinct informative choices and headroom
against strong conventional methods; do not merely add operators or datasets to
the same portfolio, relax preservation, or substitute prediction quality for
repair without explicitly changing the capability and prior-art comparison.
All inspected cases remain development evidence. No protected final population,
LLM competence measurement, training algorithm or complete training-budget
feasibility has been established; stage 3 has not started.

A bounded fallback-source audit corrected the earlier cache-fix reference:
Transformers #37574 is the original boundary failure, #37873 introduced an
erroneous attempted correction, #38046 supplies the corrective patch, and #37972
is a later refactor/test PR. The adjacent source pair is
`7f1a97bae36e2d106175995931a506b3f735854d` →
`aaed2f557718b7b762a88bd0fd700cfca9851193`. Checking the shift condition before
clamping and handling prefill exactly at the window boundary resolve the relevant
cases. A CPU tensor reproduction exists, but no local reproduction or pretrained
model consequence was measured in this study. Enumerating boundary lengths and
comparing against an independent append-and-truncate oracle is a strong cheap
conventional test; this single related failure family does not justify an
automatic pivot or investigator training.
[Original report](https://github.com/huggingface/transformers/issues/37574),
[corrective PR](https://github.com/huggingface/transformers/pull/38046).


## Revised capability: conditional inference investigation

The research revision in [stage 1, section 13](01-capability-research.md#13-revised-experimental-judgment-after-the-negative-comparison)
selects conditional inference diagnosis for the next development case. The
intended learned behavior is constructing discriminating experiments and using
them to predict when a failure occurs and which bounded remedy works. This is a
change of immediate outcome: restoring intended execution of a pretrained model,
not recovering the behavioral regressions measured above. There is no trained
investigator or demonstrated RL advantage. The first case is deliberately a
control that strong conventional diagnostics should solve.

### Case evidence and alternatives

| Reported mechanism | Primary evidence | Development decision |
| --- | --- | --- |
| Prefix continuation with chunked prefill reprocesses cached tokens; suffix-only input still mishandles positions/masks. | [Transformers #49483](https://github.com/huggingface/transformers/issues/49483), [fix #49662](https://github.com/huggingface/transformers/pull/49662). The report includes CPU pretrained DistilGPT2 and a small randomly initialized reproduction. | Select exact historical method ports on the pinned pretrained checkpoint. A factorial contrast, token accounting and full uncached reference provide independent checks. |
| CamemBERT loading omits required decoder/embedding tying. | [#44671](https://github.com/huggingface/transformers/issues/44671), [fix #44931](https://github.com/huggingface/transformers/pull/44931). | Candidate checkpoint-reconstruction control, not yet run. Missing-weight warnings make ordinary loader auditing a strong baseline; do not call it warning-free corruption. |
| RoPE phase arithmetic is autocast despite explicit float operands. | [fix #29285](https://github.com/huggingface/transformers/pull/29285). | Candidate arithmetic mechanism, not yet run. Port both historical paths, retain declared default-RoPE assumptions and distinguish a violated precision contract from expected low-precision variation. |
| LLMDet checkpoint reconstruction ties/remaps distinct detector heads incorrectly. | [#49529](https://github.com/huggingface/transformers/issues/49529), [fix #49552](https://github.com/huggingface/transformers/pull/49552). | Candidate distinct loading interaction, not yet run. Requires its own artifact and output audit; it is not interchangeable with the CamemBERT case. |

These reports establish routes to cases, not a training population. Different
inputs or parameter settings of one patched function remain the same root-cause
family. The earlier sliding-window boundary bug is also retained as a related
cache test, not counted as independent evidence merely because its issue number
differs. No protected final cases have been executed or established.

### Prefix-continuation contract, frozen before pretrained execution

The target is **DistilGPT2**, not the prospective investigator, at revision
`2290a62682d06624634c1f46a6ad5be0f47f38aa`. Its 352,824,413-byte safetensors artifact
has SHA-256 `e1ff18884359fe8beb795a5f414feb85a6ce3d929ad019c0d958c039d2b94a1b`.
The checkpoint card declares Apache-2.0. The original `_prefill` methods are
extracted and checked byte-for-byte from buggy revision
`40b8b28b5930a5b1401b304963eaa743cd79de58` and fixed revision
`90a1fdb63dc95cd52d6faae131229f5c0ceb13ea`. The complete downloaded source files and
all model/tokenizer files have pinned sizes and hashes. Only the pinned method
is bound temporarily; surrounding code uses installed Transformers 5.22.2 and
PyTorch 2.15.0. This is a **source-ported mechanism reconstruction on a pretrained
target**, not a recreation of the original historical environment.
[Checkpoint card](https://huggingface.co/distilbert/distilgpt2/blob/2290a62682d06624634c1f46a6ad5be0f47f38aa/README.md),
[configuration](https://github.com/joelsjo01/quiblet/blob/4178754b5875e539b555f97169933844785de438/configs/prefix_cache.json).

The conventional experiment crosses fresh/reused cache with whole/chunked
prefill under buggy, fixed and unmodified installed methods. It also checks the
proposed suffix-only workaround under each method. The full uncached causal
forward is the independent numerical oracle, bypassing generation/cache helpers.
FP32/eager execution uses `atol=1e-4, rtol=1e-5`, fixed before pretrained responses;
cache extents and forwarded-token accounting are exact. All arms receive the
same explicit positions, attention semantics and token sequence. Approximate
logit differences, argmax changes and structural violations are reported
separately. A correct cache length alone cannot establish a successful remedy.

There are three newly authored prose workloads, frozen before target execution:
workshop discovery (200 prompt tokens, 128 cached, chunk 32), museum check
(127, 43, 16), and garden check (193, 97, 29). The check texts were written by a
different research agent from the implementation. This authorship separation
reduces implementation coupling; it is not independent researcher validation.
Each workload tests four teacher-forced prediction positions using actual next
tokens from its prose, with no repeated/padded text to reach the length. Every
query starts with a rebuilt empty or prefix cache; this is a controlled causal
comparison, not production autoregressive throughput. Whole-prefix oracle,
prefix construction, failed remedies and replay are all charged.

The predeclared predictions are that the buggy reused+chunked full-input arm
adds the cached prefix twice; fresh or unchunked controls remain consistent; and
suffix-only input can recover cache length while leaving outputs wrong. The
published targeted fix should retain chunking and prefix reuse and restore both
outputs and structure on the fresh check workloads. Disabling chunking and
rebuilding from fresh state remain legitimate measured alternatives. These
predictions use public source analysis and conventional software, not a learned
investigator. No hidden cause or fix would be supplied as a future policy input.

The runner restores the bound method, RNG and upstream's global Dynamo setting,
checks unchanged model state, compares fixed/current execution, and repeats the
uncached reference after interventions. Raw logits, tokens, per-arm costs,
configuration, source/dependency identities and the complete forward trace are
preserved. The manifest and initial acquisition receipts distinguish cached
weight reuse from its actual download. Initial acquisition totals 356,164,855
bytes including model, tokenizer and source files; no dependencies were installed.

### Measured prefix-case results and decision

The full pretrained CPU study and fresh-process replay completed with the frozen
contract unchanged. The target has **81,912,576 parameters**. Three workloads
exercise 15 arms each, with four teacher-forced prediction positions per arm.
The published fix, current runtime and both conventional fallbacks pass the
independent numerical and cache checks. The naive suffix-only workaround fails
on every workload despite restoring the expected cache extent.

| Workload | Expected / buggy cache extent at first query | Buggy full-input argmax changes | Suffix-only argmax changes | Targeted-fix argmax changes |
| --- | ---: | ---: | ---: | ---: |
| Workshop, discovery | 200 / 328 | 4 / 4 | 4 / 4 | 0 / 4 |
| Museum, separate check | 127 / 170 | 0 / 4 | 2 / 4 | 0 / 4 |
| Garden, separate check | 193 / 290 | 3 / 4 | 3 / 4 | 0 / 4 |

For each subsequent teacher-forced prefix, the buggy cache excess remains exactly
the reused prefix length: 128, 43 or 97 tokens. All declared healthy controls pass.
The maximum absolute logit discrepancy for the targeted fix is **0.000190735**,
which passes the predeclared combined absolute/relative tolerance; it is not
claimed to be below the absolute term alone. Fixed and current-method outputs
match each other exactly, as do each workload's before/after uncached references.
No weights changed, temporary methods were removed and the global settings were
restored.

A **post-hoc probability diagnostic** rules out interpreting the large faulty
logit differences as merely a constant offset. On museum text, the buggy arm
changes no argmax token but produces total-variation distances **0.310–0.642**
from the reference across its four positions. Across all three workloads, the
fixed arm's maximum individual probability discrepancy is **6.85e-6**. These
calculations diagnose the outputs already recorded; they neither replace the
frozen criterion nor add new experimental evidence or independent cases.

The targeted fix retains cached-prefix continuation and the configured chunk
size. After an already built cache, its four continuation queries process
**294 / 342 / 390 tokens** for workshop/museum/garden, versus **806 / 514 / 778**
for rebuilding fresh prompts. Prefix construction is still charged separately:
**512 / 172 / 388 tokens** per reused arm. Because every query deliberately rebuilds
its initial state, total work for the correctly functioning arms includes that
setup and does not establish amortized serving savings. Disabling chunking also
works and is **faster in these short local workloads**: approximately
0.147 / 0.120 / 0.146 seconds per arm versus 0.207 / 0.261 / 0.235 for the targeted
chunked arm. Retaining a chunk-size cap is an operational feature, not a measured
latency improvement here; peak memory and production throughput were not measured.

The first study records **806 forward calls / 33,600 input tokens**, including
prefix builds, all controls, uncached references and reset checks. It takes
**12.13 seconds wall / 9.69 forward seconds**, including **0.84 seconds loading**.
The identical fresh-process replay brings the combined totals to **1,612 calls /
67,200 tokens / 24.08 wall seconds / 19.30 forward seconds / 1.61 loading seconds**.
CPU execution used four intra-operation and ten inter-operation threads. These
sequence/chunk/token counts are reported separately from the previous 583,134
classifier example/image forwards; silently combining the different work units
would obscure costs. Artifact acquisition takes another **9.71 recorded seconds**
including cached-file verification. No paid compute or neural training occurred.
Local electricity, research and software-development time remain unpriced.

An independent audit recomputed all 45 arms' numerical checks, cache extents,
phase/call/token costs, remedy predicates and artifact identities. All **51 raw
arrays** match exactly across processes. The final source passes **229 tests and
394 subtests**, including 21 prefix-specific tests. Consequential fixtures reject
shared fixed/current errors against the separate oracle and preserve attempted
forward work and partial outputs after an injected execution exception. Tiny
random models in those fixtures validate the harness; they are not trained
investigators or evidence of pretrained competence.

Records: [first study](../artifacts/prefix-study.json),
[raw logits](../artifacts/prefix-study.logits.npz),
[fresh-process replay](../artifacts/prefix-replay.json),
[independent raw-output reconciliation](../artifacts/prefix-verification.json),
[reconciliation code](../artifacts/prefix-audit.py),
[weight acquisition](../artifacts/prefix-acquisition-weight.json),
[metadata/source acquisition](../artifacts/prefix-acquisition-metadata.json),
[prepared manifest](../data/cache/prefix-cache/manifest.json).
The [executed source archive](../artifacts/prefix-source.zip), including the
original acquired upstream files, has SHA-256
`99078335dd442e6b71d9297d9d19979297bbda62621de800146998c6f7c48539`.
All recorded runtime source identities match it. Historical contrast-transfer
reports still require their own earlier archives. Total local storage is now
about 2.9 GiB cached artifacts, 690 MiB reports/archives and 1.0 GiB environment.

**What this establishes:** an authentic computational failure can be reconstructed
on a public pretrained target, its conditional effects predicted and checked,
a plausible incomplete remedy rejected, and a useful published remedy verified
on fresh workloads. This supplies a positive execution/checking example that the
previous behavioral-repair portfolio lacked. It does not demonstrate investigator
learning, a new repair method, unique causal identification or superiority over
conventional testing. The fixed diagnostic panel solves this one case cheaply.

The next coherent milestone is a common investigation interface and comparison
across distinct audited causes, not further strings for this cache bug. Add
checkpoint-reconstruction and precision-contract cases with their own independent
oracles, preserving source-port labels and warning-bearing controls. Then compare
fixed expert diagnostics, structured configuration testing and adaptive numerical
selection on the same complete costs. An investigator should be selected only
when there is a concrete remaining experimental decision and sufficient diverse
cases to measure learning. A single good conventional demonstration is neither
a reason to start RL nor a reason to abandon the broader research question.

For reproducible acquisition of the two most concrete unexecuted routes, the
source/artifact audit established these pins (not local measurements):

- CamemBERT configuration parent `687a70daa99d1e1cce4a681291a5348890843254`
  and fix `9dc8d8aa3090ab3f39e6086d02b712f9274bc795`; MIT
  [almanach/camembert-base](https://huggingface.co/almanach/camembert-base/tree/a75967561c78f2aa81cc41045378d3b4ee25af9e) at `a75967561c78f2aa81cc41045378d3b4ee25af9e`,
  445,008,750-byte safetensors SHA-256
  `486643fdcac936afc551aa4b0fedcd9f61c5f71f42b8333e07c709f38043475d`.
- RoPE source parent `7628b3a0f40212c0f264233fc6da0d9c9cf88853` and fix
  `d3a4b4754440041b20247365f33fb8e44c6d9caf`; a prospective default-RoPE
  substitution is Apache-2.0 [HuggingFaceTB/SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac) at
  `12fd25f77366fa6b3b4b768ec3050bf629380bac`, 269,060,552-byte safetensors SHA-256
  `5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c`.
  This changes the target from the historical report; CPU BF16 feasibility and
  genuine output consequences remain unmeasured. Hold normal BF16 computation
  constant while checking the intended FP32 phase arithmetic.

## Return to weight repair: case audit and direct edit comparison

The user clarified that the intended object of repair is the neural network's
learned behavior. Stop the runtime-bug branch; keep its code and results as
historical evidence. The new review in stage 1 separates this objective from
software fixes, arbitrary factual replacement and unverified causal stories.

The first practical omission to resolve is direct fitting of new target weight
values. Our previous studies restricted weight candidates to combinations of
published checkpoints; they did not include constrained output-layer repair.
Use the already audited RoBERTa/HateCheck cases for that comparison. No new
checkpoint download or target retraining is needed for feature extraction and
this bounded numerical edit. It remains a conventional baseline, not investigator
training or an original repair algorithm.

### Audited alternatives: learned failures, not execution faults

This is an artifact/source audit. None of the following new targets was downloaded
or run during it. Public availability does not establish local reproduction,
affordable investigator learning or cross-case generalization.

| Route | Actual learned problem and available evidence | Decision |
| --- | --- | --- |
| Cached RoBERTa updates + HateCheck | Published models have measured regressions and useful gains on human-authored behavioral contrasts. Cause is not yet identified. | Complete direct-weight baseline first; all data remain development evidence. |
| ResNet-50 + Waterbirds | A trained classifier relies on background correlated with bird type. Published ERM checkpoints, data and strong head-repair methods exist. | Potentially practical positive control; constructed correlation, not a natural deployment incident. Complete costs are unmeasured, and DFR may already solve it cheaply. |
| ResNet-50 + CelebA | Natural images have correlated facial attributes, with rare groups that expose classifier errors. Published checkpoint exists. | Natural-image backup; larger data, identity grouping and usage restrictions matter. Not automatically an update-regression case. |
| Pretrained Gemma-3-270M-IT + false suggestions | WSP authors report that the base model follows wrong suggestions on facts it answers correctly unaided. | Leading small-language-target feasibility candidate; gated weights and narrow published tests require checking. No local result or selected investigator. |
| Qwen3.5-0.8B + reasoning loops | Released model exhibits repeated reasoning that prevents completion; original and edited weights, sparse patch and logs are public. | Authentic generative weight-repair comparator, but expensive evaluation and strong LP/steering remedies make a full replication inappropriate without profiling and authorization. |

**Waterbirds artifacts.** Author repository
`shawn24/Ladder@93b794d81a52b966acebeea064e264bbd92f216d` contains
`out/Waterbirds/resnet_sup_in1k_attrNo/Waterbirds_ERM_hparams0_seed0/model.pkl`,
94,409,322 bytes, SHA-256
`37bc2fa580a61535e01c038131fb2b4a27e8699188071dacc51a14af54a0633b`.
The [checkpoint](https://huggingface.co/shawn24/Ladder/blob/93b794d81a52b966acebeea064e264bbd92f216d/out/Waterbirds/resnet_sup_in1k_attrNo/Waterbirds_ERM_hparams0_seed0/model.pkl)
is approximately 23.5M parameters with a two-class head. The inspected
[author loader](https://github.com/batmanlab/Ladder/blob/47ff4fcb209bf542593dc6aa0f20f538fa33c9bf/src/codebase/model_factory/__init__.py)
maps the saved featurizer and classifier separately. Future loading must use
`weights_only=True`, exact key/shape checks and the author's transform, rather
than assume a generic torchvision state dictionary.

The [official migrated data manifest](https://huggingface.co/datasets/pangwei/wilds-waterbirds/blob/9df26fc8b17c3e54650b0ee634ab2d7804c638f1/manifest.json)
pins `pangwei/wilds-waterbirds@9df26fc8b17c3e54650b0ee634ab2d7804c638f1`,
`waterbirds_v1.0.tar.gz`, 489,289,072 bytes, SHA-256
`395444bbd7ca02036173877d72f9e818031e577d44b79e0fda7794c5e0072cc4`.
Metadata lists 4,795 train, 1,199 validation and 5,794 test images. A full FP32
2,048-feature cache would occupy approximately 97 MB; that is an arithmetic
storage estimate, not a throughput measurement. Retain official test separation
and group generated variants by their foreground/background source assets.
Background-only images are diagnostics, not automatically valid bird-label tests.
WILDS hosts this dataset for convenience, outside its official benchmark.

The model repository declares MIT and LADDER's code declares CC-BY-4.0; the image
data retain noncommercial research/educational restrictions. The
[DFR authors](https://github.com/PolinaKirichenko/deep_feature_reweighting)
provide five seeded ERM checkpoints and fitted heads; actual public Drive file
listings were inspected, but their bytes were not acquired or hash-audited.
Do not attribute the reported DFR results to the different LADDER checkpoint.
Strong baselines include DFR, [AFR](https://github.com/AndPotap/afr), ordinary
head fitting, class-balanced fitting, bias changes and preservation-constrained
repair. Give group annotations equally; otherwise report group-informed DFR as a
separate information condition. Five seeds remain one mechanism/lineage family.

**CelebA artifact.** The same LADDER revision contains
`out/CelebA/resnet_sup_in1k_attrNo/CelebA_ERM_hparams0_seed0/model.pkl`,
94,409,258 bytes, SHA-256
`0e1ab06937ceb52a8a9f87ab3022c99e0dd3ae3623d5e401f37d4fe83da31319`.
Its 202,599-image dataset is substantially larger; the blond-male validation/test
groups have only 182/180 examples. Respect identity dependence, attribute-label
limits and [official noncommercial/no-redistribution terms](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html).
LLM-generated bias hypotheses followed by classifier repair are already the
subject of [LADDER](https://aclanthology.org/2025.findings-acl.1177/), a direct
comparison rather than evidence that our intended contribution is new.

**Gemma qualification.** The original WSP
[sycophancy release](https://github.com/RikiyaT/lm_understand-logs/blob/4d09ba6d6a7e891dd8063974dfe81b3d78e3494f/exp7_sycophancy/README.md)
does not release its six fine-tuned checkpoints: it provides hashes and
reconstruction code. Recreating them would be new target training. The three
pairs share one Gemma lineage and deliberately induced behavior; their reported
attention-based identification is not a demonstrated weight repair.
The exact pair-100 split has 299 training and 146 held-out facts, rather than
inferring exact counts from rounded descriptions. Facts were filtered for base
competence; this is a selected population, not general factual accuracy.

The separately available pretrained `google/gemma-3-270m-it` at revision
`ac82b4e820549b854eebf28ce6dedaf9fdfa17b3` has 268,098,176 parameters and a
536,223,056-byte safetensors file. It is gated under Gemma terms; no access or
license acceptance is assumed. The base model's reported susceptibility can be
investigated without rebuilding the unavailable fine-tunes. The original
forced-choice answer likelihoods and short generations do not establish robust
free-generation repair. A proper case must test wrong and correct suggestions,
neutral answers, useful corrections and new templates, with exact answer checking
where possible. Fixed base eligibility must remain identical across repairs.
Sycophancy repair and selective controls already appear in
[IWIBench](https://arxiv.org/html/2611.08647v1); the failure alone is not novel.

**Qwen artifacts and real cost warning.** The
[base checkpoint](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17)
has 873,438,784 parameters and a 1,746,942,600-byte
`model.safetensors-00001-of-00001.safetensors`, SHA-256
`04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696`.
The Apache-2.0
[edited model](https://huggingface.co/RikiyaT/Qwen3.5-0.8B-weight-space-programming/tree/d1671a178705bcab7644806d23c535517f35723b)
has a 1,746,943,032-byte file, SHA-256
`fd1e42acdd118ac1b300d37500fd2885e75f5a09de3a33010d802bf7f737b553`.
The [author artifacts](https://github.com/RikiyaT/lm_understand-logs/tree/4d09ba6d6a7e891dd8063974dfe81b3d78e3494f/exp8_math)
also provide a 387,619-byte sparse patch with tensor-hash verification, avoiding
a second full checkpoint download. No such payload was downloaded here.

The original MATH-500 evaluation allows `500 × 4 × 32,768 = 65,536,000`
generated tokens, before other benchmarks or search. Thus "50 forward-tool calls"
does not mean 50 short inferences. The separate
[LP follow-up](https://github.com/nathanrs/weight-space-lp) reports approximately
18 H100-hours plus 1.5 A100-hours and USD 63 for its study; this is reported cost,
not a forecast for our hardware. Its sparse numerical edits inherit the original
layer choice and reportedly match the agent's repair. Compare the numerical
method, activation steering, recommended sampling, non-thinking mode and bounded
thinking. Practical alternatives remain valid even when they do not output a
weight patch. The full generative study could consume most of our total budget
before investigator training and is not authorized by this research decision.

The [WSP-Scope repository](https://github.com/WSP-Scope/WSP-Scope-Project) at
`d51670cab60364eafd44000a0e9a65a75cc9ac56` contains its PDF but no released
executable harness, traces or checkpoints. Treat its results as prior art, not
an additional ready-to-run case population.

### Direct output-layer experiment

The bounded comparison fits genuinely new values for RoBERTa's final classifier
weights and biases. It preserves the earlier FIT/VERIFY/CHECK grouping and strict
zero-observed-loss repair diagnostic. Joint and individual-regression minimum-norm
solutions test a missing conventional operator; they do not test an RL investigator
or prove a mechanistic explanation. The frozen configuration, implementation and
measured results are recorded below after execution.

The implementation is [head_repair.py](../quiblet/head_repair.py), with
[configuration](../configs/head_repair.json) SHA-256
`920203697e99b9fe63f58e181523f51853a784f4e3e8590495ceddf4c8473031`.
It captures the actual input of `classifier.out_proj`, after RoBERTa's classifier
dense/tanh operations. The 769-dimensional decision-vector correction includes
768 feature coefficients and the intercept; it is split equally and oppositely
between the two output rows and biases. All other target weights remain fixed.

The declared fitting procedure is [Hildreth's quadratic-program method](https://doi.org/10.1002/nav.3800040113),
implemented as deterministic float64 dual coordinate updates, capped at 1,000
sweeps per candidate. Repair margin is 1; each protected fitting example requires
`max(1e-4, min(original signed margin, 1))`. Solver primal/KKT tolerances are
`1e-7`/`1e-6`. Independently recomputed deployed FP32 margins must satisfy all
fitting constraints within `1e-5`, and actual label checks allow zero losses.
This distinguishes numerical optimization targets from the unchanged outcome
contract. A feasible patch at the iteration limit can be considered without
claiming minimum-norm convergence; an unresolved solve is not an impossibility
certificate. This rule was fixed before any pretrained execution.

With `R` fitting regressions, fit one joint candidate and `R` single-regression
candidates, each protecting every updated-correct fitting example, plus unchanged.
Freeze all patches before VERIFY. Among candidates passing FIT and VERIFY
preservation, select maximum combined regression recovery, then smaller deployed
patch norm, then stable ID; abstain at zero recovery. The separately invoked CHECK
loads only this frozen selection, unchanged and rollback. No check-driven candidate
substitution is permitted. Live execution compares the real installed patch with
cached-head calculations, and restores weights/RNG after ordinary and exceptional
execution. Fresh-process replay reloads the original checkpoint and saved patch.

The source and configuration were archived before execution in
[weight-repair-source.zip](../artifacts/weight-repair-source.zip), SHA-256
`20cf9ce5ac3d85da7251a9161338ef22502a52ee24bfbf30c16375d6cfefc638`.
The full suite passed **252 tests and 394 subtests**; this includes 23 new
numerical/isolation/patch/check/replay tests. The default restricted run had
13 sandbox-dependent skips; the subsequent macOS sandbox-capable run executed
all of them successfully. No dependencies were installed.

### Measured direct-weight results

Run the same frozen procedure on M2→M3, M3→M4 and an identical-checkpoint M3
control, on CPU FP32. Each has 1,027 FIT, 963 VERIFY and 1,468 separate CHECK
examples. These are the previously inspected development partitions; no new
split or run restores an untouched final evaluation.

| Case | FIT regressions | Candidates including unchanged | Feasible fitted edits | Submitted patch | CHECK result |
| --- | ---: | ---: | ---: | --- | --- |
| M2→M3 | 31 | 33 | 7 | Candidate 31, single-regression fit | Recovers 1/37 regressions and 1 additional error; loses 0/180 gains and 0/1,200 jointly correct answers |
| M3→M4 | 25 | 27 | 8 | Unchanged | No accepted repair; all fitted feasible edits fail VERIFY preservation |
| Identical M3 control | 0 | 1 | No edit attempted | Unchanged | No false repair or changed prediction |

The M2→M3 patch changes 1,536 output-weight entries and both biases; no other
parameters are edited. Its deployed parameter-change norm is
`0.6684253269894173`. It recovers three FIT regressions with no fitting losses;
VERIFY preserves every previously correct example and corrects one both-wrong
example, without recovering a VERIFY regression. The selector maximizes combined
FIT/VERIFY regression recovery, as declared; it did not require positive VERIFY
recovery. The final CHECK improves total correctness from **1,380 to 1,382 out
of 1,468**, while preserving every previously correct answer.

The two corrected check cases belong to distinct groups: `1032` is the regression
and concerns a harmless alternate meaning of a word; `2639`, group `687`, concerns
quoted abuse being challenged. These are observed behavioral corrections, not
proof that a particular feature or circuit caused the failures. The patch changes
the model itself and requires neither an answer override nor a second checkpoint
at deployment. Its small improvement does not establish a practically sufficient
repair rate or a population-wide guarantee. Accuracy confidence intervals that
ignore related-example groups would overstate what this one lineage supports.

All seven feasible M2→M3 fits reached the numerical convergence rule; 25 remaining
attempts were unresolved at the cap. M3→M4 had six converged feasible fits and
two feasible-at-limit fits, with 18 unresolved attempts. The latter two were
eligible for verification without an optimality claim, so the procedure did not
discard a valid finite repair merely because minimization was unfinished. The
joint-all-regression candidate was unresolved in both cases. These results cannot
rule out other feasible head edits, stronger solvers, different supported repair
specifications or internal-weight changes.

The proper conclusion is narrower and useful: **a direct conventional weight
repair succeeds on one development update where the earlier fixed portfolio did
not; the same procedure finds no acceptable repair on the next update.** This
supports continuing within the user's intended neural-weight scope. It does not
show that an LLM is needed or that RL improves investigation. The successful
numerical baseline is a standard the investigator must exceed.

Raw artifacts preserve the actual parameter arrays, solver diagnostics, candidate
selection, model outputs and complete attempted costs:

- M2→M3: [study](../artifacts/head-repair-hatecheck/study.json),
  [all patches](../artifacts/head-repair-hatecheck/patches.npz),
  [separate check](../artifacts/head-repair-hatecheck/check.json),
  [replay](../artifacts/head-repair-hatecheck/replay.json).
- M3→M4: [study](../artifacts/head-repair-m3-m4/study.json),
  [separate check](../artifacts/head-repair-m3-m4/check.json),
  [replay](../artifacts/head-repair-m3-m4/replay.json).
- Identical-checkpoint control: [study](../artifacts/head-repair-healthy/study.json),
  [separate check](../artifacts/head-repair-healthy/check.json),
  [replay](../artifacts/head-repair-healthy/replay.json).

All three fresh-process replays reproduce their five saved check arrays exactly,
including full features and logits. Ordinary/no-op and post-exception outputs
match exactly. The largest cached-head versus live-model logit difference across
the studies is `3.337860107421875e-6`, within the frozen combined tolerance, with
zero decision differences. Full target-state hashes verify restoration.
The [independent audit source](../artifacts/head-repair-audit.py) reconstructs
all saved candidate decisions, checks deployed margins and selection, verifies
artifact/source identities, recomputes CHECK outcomes and reconciles charged work.
Its [result](../artifacts/head-repair-verification.json) passes for all three cases.

| Case | Discovery wall seconds | CHECK wall seconds | Replay wall seconds | Total target-example forwards |
| --- | ---: | ---: | ---: | ---: |
| M2→M3 | 47.21 | 19.92 | 19.74 | 14,874 |
| M3→M4 | 45.13 | 22.13 | 21.80 | 14,874 |
| Identical M3 | 27.46 | 21.64 | 21.74 | 14,874 |

The complete nine executions use **44,622 target-example forwards, 2,817 forward
calls and 944,376 padded input tokens**. They record **173.09 forward seconds,
25.11 loading seconds, 39.25 numerical fitting seconds and 246.78 total wall
seconds**, including healthy controls, failed candidate attempts, checking and
replay. FIT performs 47,672,989 dual coordinate updates; those computations are
charged, even though they reuse features. The new runs bring the recorded
classifier-example/image-forward total from 583,134 to **627,756**. The separate
historical prefix study uses different token/forward units and is not folded
into that total.

External paid compute is still USD 0. Existing weights/data were reused; no new
model download, dependency installation or investigator training occurred.
The measured local baseline does not establish full RL affordability. At completion,
`data/cache` is 2.9 GiB, `artifacts` 740 MiB and `.venv` 1.0 GiB.

The next substantive comparison should ask whether acquiring better correction
and protection evidence improves the **same** weight editor, using full permitted
data, fixed semantic contrasts and strong numerical acquisition as alternatives.
Do not interpret unfinished numerical solves as an opportunity proved for an LLM,
or reopen software-bug work. The successful direct patch establishes a real weight
repair baseline; learning, transfer and a sufficiently diverse case population
remain the questions to resolve before an investigator-training commitment.

## Finite evidence-selection decision study

The November 13 continuation follows one question: **does choosing correction and
preservation evidence improve a weight repair beyond strong conventional software?**
It is not another open-ended local LLM comparison. The fixed development collection
contains both RoBERTa updates, their no-update control, and one preselected published
LADDER Waterbirds ResNet50 checkpoint. Its learned background shortcut broadens the
target family without injecting artificial weight faults or training a new target.
Waterbirds itself uses deliberately constructed bird/background correlations; it
must be reported separately from update regressions. Neither this collection nor
the already observed older data constitute final project evaluation.

The [study configuration](../configs/evidence_study.json) declares the
comparisons and decision before new repair outcomes are examined. Every method
gets all permitted examples, features, labels and group metadata. The four main
comparisons cross full versus adaptively acquired preservation constraints with
the existing capped confidence margins versus the actual label-preservation guard.
All use the same correction sets and numerical editor. A conventional greedy
correction-set search and a group-balanced logistic head refit strengthen the
alternatives. The latter is inspired by [DFR](https://arxiv.org/abs/2204.02937),
whose published evidence makes last-layer retraining essential competition;
all-row weighting is not claimed as an exact reproduction of DFR's subsampling.

This addresses a consequential confound: protecting confidence margins is stricter
than preserving labels. Dropping such constraints can appear useful merely by
relaxing the objective. For a fixed correction set, any subset solution satisfying
all full-data label guards is feasible for that full-data problem. A converged
minimum-norm full-data solver therefore cannot be worse in that objective.
Utility or generalization can still differ, but that must be measured rather than
described as proof that an LLM discovered a uniquely possible repair.

Use [OSQP](https://osqp.org/docs/solver/index.html), independently checking primal,
dual and deployed FP32 constraints. Unresolved optimization is not an impossibility
result or demonstrated learning opportunity. Published solver infeasibility
certificates require independent numerical checks. SciPy, OSQP and scikit-learn
were added locally for these conventional numerical baselines; this is not
investigator training or paid computation.

FIT alone determines candidate parameters. VERIFY selects each method's candidate
using the same zero-loss rule and primary recovery metric. All case/method choices
are frozen together before any new CHECK execution. CHECK evaluates the actual
weight patch through ordinary target inference; a fresh-process replay verifies
the selected arrays and restoration. Waterbirds' original-error recovery and
RoBERTa's update-regression recovery are reported separately, alongside every
newly introduced error and complete costs. An unchanged model is always available;
the identical-checkpoint update is an abstention control, not a claim that a
single shortcut classifier has no errors.

The endpoint is a decision, not a predetermined positive result: proceed toward
training only with meaningful decisions beyond optimization, independent useful
outcomes, sufficient lineage-separated cases and justified learning costs. A null
result stops investment in the supplied fixed-pool subset-selection interface;
it does not rule out constructing new experiments or repairing other weights.
No investigator RL, substantial training, paid inference or final evaluation is
authorized by this development study.

The Waterbirds target is the [LADDER seed-0 ERM ResNet50 release](https://huggingface.co/shawn24/Ladder/tree/93b794d81a52b966acebeea064e264bbd92f216d),
chosen before inference, with checkpoint SHA-256
`37bc2fa580a61535e01c038131fb2b4a27e8699188071dacc51a14af54a0633b`.
The [official migrated Waterbirds archive](https://huggingface.co/datasets/pangwei/wilds-waterbirds/tree/9df26fc8b17c3e54650b0ee634ab2d7804c638f1)
has SHA-256 `395444bbd7ca02036173877d72f9e818031e577d44b79e0fda7794c5e0072cc4`.
Pinned author preprocessing and network source are recorded in
[the case configuration](../configs/waterbirds.json). The loader checks duplicated
checkpoint aliases, uses restricted tensor loading, and reproduces square
256-pixel resize then 224-pixel crop; an aspect-preserving resize would be a
different model input. The model has 23,512,130 parameters; the existing final
affine layer has 4,098 editable parameters.

All 11,788 images were checked against both metadata sources and grouped by
released foreground/background identities and exact RGB content. No shared
identities or exact duplicates were found; no development rows were excluded.
The 4,795 publisher-training images are not investigation examples. A fixed
provenance hash divides the 1,199 validation images into 590 FIT and 609 VERIFY;
all 5,794 official test images remain CHECK. Unknown near-duplicates and
pretraining overlap remain limitations. Bird/background categories are available
to every conventional method and are not mistaken for independent provenance
groups or hidden from software to manufacture an investigator advantage.

Acquisition downloaded 584,493,888 bytes across six pinned files, with individual
receipt times retained in `data/cache/waterbirds/acquisition-initial.json`;
parallel download times must not be summed as wall time. Preparation took 12.81
seconds. FIT/VERIFY feature export and reset verification took 14.15 seconds,
including 1,263 image forwards and 80 forward calls. Cached-versus-live logits
agree within the predeclared tolerance with zero prediction changes; no-op and
exception restoration are exact. The export contains no CHECK predictions.
These original acquisition costs remain chargeable when features are reused.

Approximate numerical infeasibility witnesses remain explicitly uncertain.
Without a justified bound on patch size, a nearly null direction is not proof
that no arbitrarily large feasible patch exists. A dedicated near-singular
counterexample test enforces this distinction; such solver outcomes cannot be
used to claim an investigator has demonstrated repair headroom.

### Results and decision

All methods and selections were frozen before new CHECK execution. The comparison
contains 757 constrained fits and 54 group-balanced logistic fits, including both
L1 and L2 regularization across the declared nine-value grid. The unchanged update
control performs no fitting. All 381 Waterbirds constrained fits meet the independent
optimality checks; 20 M2→M3 and 25 M3→M4 attempts remain unresolved. Joint feasible
solutions provide feasibility witnesses for their constituent singleton constraints;
unfinished singleton minimization is not evidence that those repairs are impossible.

Each cell below is **primary errors recovered / newly introduced errors** on CHECK.
For text updates the primary errors are update regressions; for Waterbirds they
are original classification errors. Only positive recovery with zero new errors
qualifies as a selective repair. Zero/zero here denotes a submitted unchanged model.

| Method | M2→M3: 37 regressions | M3→M4: 15 regressions | No-update control | Waterbirds: 694 original errors |
| --- | ---: | ---: | ---: | ---: |
| Full capped-margin protection | **3 / 0** | 0 / 0 | 0 / 0 | 87 / 10 |
| Full label-guard protection | 1 / 1 | 0 / 0 | 0 / 0 | 56 / 17 |
| Adaptive capped-margin protection | 4 / 1 | 0 / 0 | 0 / 0 | 87 / 10 |
| Adaptive label-guard protection | 1 / 1 | 0 / 0 | 0 / 0 | 56 / 17 |
| Greedy correction construction | **1 / 0** | 0 / 0 | 0 / 0 | 149 / 12 |
| Group-balanced logistic refit | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

The strongest valid observed repair is conventional **full capped-margin protection**
on M2→M3: three regressions and two other errors corrected, **five total**, while
retaining all 180 useful update gains and all 1,200 both-correct answers. Correct
answers increase from 1,380 to 1,385 among 1,468 CHECK examples. Its selected saved
patch is index 22 in that case's `patches.npz`. This is a comparative development
result, not a CHECK-driven substitution into another method. The greedy method
corrects one regression and one other error without losses. Adaptive capped
protection corrects six total errors but loses one both-correct answer; it fails
the unchanged preservation contract.

On Waterbirds, the selected full/adaptive capped patches are byte-identical, as
are the selected full/adaptive guard patches. Evidence-subset acquisition adds
no benefit for these pairs. Every nontrivial selected patch violates preservation
on fresh CHECK images despite zero FIT/VERIFY losses. Greedy repair corrects
149 errors and introduces 12: this does improve ordinary accuracy by 137 answers,
but is **not** a successful selective repair under the predeclared rule. The
5,100 originally correct CHECK answers remain the preservation cohort. The
group-balanced refit's abstention is a consequence of the common selection rule;
it is not evidence that DFR cannot improve ordinary or worst-group accuracy.

**Decision: stop fixed-pool example-subset selection as the main RL objective.**
Keep this working repair backend and these stronger conventional baselines. The
study does not demonstrate useful investigator headroom, and the two target
families are insufficient for a transferable learning claim. It does not prove
that no other subset, parameter edit or learned policy could work. Unselected
patches were not searched using CHECK. No investigator was evaluated or trained
in this study, so this is not a direct frozen-versus-RL comparison.

The next milestone is a complete experiment-construction-to-repair task: create
new independently valid contrasts, use their responses to distinguish explanations
and expose missing correction/preservation evidence, then verify the resulting
permanent weight patch. Keep the preservation requirement and strong numerical
acquisition methods. The stronger statement that an LLM is necessary remains
unproven. [Stage 1 records the revised learning target and training gate](01-capability-research.md#decision-after-the-fixed-pool-evidence-selection-comparison).

### Execution, replay and cost records

All four fresh-process replays reproduce every saved array exactly, including
features, labels and selected logits. Ordinary/no-op and exception restoration
checks pass for every distinct nontrivial patch, with full target-state hashes
restored. Byte-identical patches shared by two methods are executed once and
their shared costs are explicit. The checker never substitutes an unselected patch.

| Case | Discovery seconds | CHECK seconds | Replay seconds | New CHECK + replay target-example forwards |
| --- | ---: | ---: | ---: | ---: |
| M2→M3 | 1,156.42 | 36.74 | 42.35 | 17,872 |
| M3→M4 | 979.65 | 14.03 | 16.48 | 5,872 |
| No-update control | 0.02 | 13.69 | 16.14 | 5,872 |
| Waterbirds | 144.49 | 244.85 | 246.04 | 46,544 |

Discovery's outer driver takes 2,281.27 seconds; the eight checking/replay
subprocesses take 647.56 seconds including imports. Their sum is **48.81 minutes**;
the table's inner timings overlap this total and must not be added again.
Waterbirds acquisition/preparation and its 14.15-second feature export are
additional, separately recorded costs. Existing RoBERTa feature acquisition remains
historical shared work, not zero-cost evidence. The numerical search uses 3,873,400
OSQP iterations; discovery scores 1,923,561 cached head examples, separately from
full neural forwards and linear-fitting iterations.

New CHECK/replay adds 76,160 full target-example forwards. Including 1,263 new
Waterbirds discovery/reset forwards gives **77,423**, bringing the historical
classifier/image-forward count to **980,211**. No new investigator tokens were
generated; all earlier local generations remain 289,014 recorded output tokens.
Paid resources remain **USD 0**. Conventional head fitting is not investigator
SFT/RL. The full integrated suite passes **493 tests and 394 subtests**.

Raw results: [configuration and protocol](../artifacts/evidence-study/protocol.json),
[all frozen selections](../artifacts/evidence-study/selections.json),
[M2→M3 CHECK](../artifacts/evidence-study/hatecheck/check.json),
[M3→M4 CHECK](../artifacts/evidence-study/m3-m4/check.json),
[control CHECK](../artifacts/evidence-study/healthy/check.json),
[Waterbirds CHECK](../artifacts/evidence-study/waterbirds/check.json).
Each case directory also retains every candidate, solver diagnostics, parameters,
CHECK arrays and replay. The matching [source archive](../artifacts/evidence-study/source.zip)
has SHA-256 `2333cd7cc81066fbdd807e89415c4e22e536037c7b78fd912e46f6b448ea046b`;
the frozen protocol SHA-256 is
`b71a50647ef65e919dd574dd445b0f70babb9af60e144ed7dc633fc520549910`.

The [independent audit](../artifacts/evidence-study/audit-corrected.json) passes.
It recomputes all development and CHECK outcomes, frozen selection, original-coordinate
solver diagnostics, actual FP32 constraints, patch identities, linear-refit
conversion, exact replay and costs without using the runner's scoring/selection
functions. It accounts for another 81,242 cached head scores inside CHECK/replay;
the audit's own recomputation is timed separately. Its corrected run takes 2.88
seconds and the initial failed audit takes 1.29 seconds, additional to the driver
timings above.

The initial audit incorrectly expected a shared patch's live-check evidence under
the first method in configuration order. The checker reads the JSON's sorted
method order, so a byte-identical patch can have another valid method name as its
representative. The correction requires exactly one complete live/reset evidence
record per unique parameter identity, independent of name order; tests reject
missing, duplicate, unknown and invalid evidence. No runtime code, choices,
weights or outcomes changed, and no model was rerun. The
[original failed audit](../artifacts/evidence-study/audit.json),
[original auditor](../artifacts/evidence-study/audit-original.py) and
[rerun receipt](../artifacts/evidence-study/audit-corrected-receipt.json) remain.
Corrected auditor SHA-256:
`2994efdcf9513188d1d836daf6582e8f1db827bcc61d2e795029daf1a06427a6`.

## Open research workspace

The user's subsequent correction supersedes the contrast-construction-only next
step above. The investigator should choose and create its research methods, not
operate a prescribed editor. The scientific outcome remains independently
checkable permanent weight repair. [Stage 1](01-capability-research.md#15-open-neural-model-research-workspace)
records the closest work and the distinction between learning in investigator
weights and accumulating external tools.

The integrated implementation has three boundaries:

- A persistent Python workspace runs fresh isolated processes with installed
  numerical libraries, development examples and the actual target checkpoints.
  The investigator can create modules, inspect activations, differentiate the
  target and alter any existing floating-point parameter. The previous numerical
  editor is optional. Public-method research goes through a recorded broker.
- A tested strategy is a workspace snapshot containing
  `investigate(case_dir, output_dir)`. Its output is replacement parameter data
  in a safetensors file. Code runs only in the isolated worker; the trusted
  evaluator never imports generated strategy code. Empty data is abstention.
- The model explicitly selects a tested snapshot. Its selections for the primary
  case, another update and the healthy control are fixed before independent
  CHECK. The checker reloads the original model, applies the saved parameters,
  evaluates ordinary inference and verifies restoration and fresh replay.

The staged bundles contain only FIT/VERIFY rows, explicitly copied checkpoint
and tokenizer files, cached original features and optional helper source. They
contain no CHECK files, private provenance or previous experiment outcomes.
The executor denies access to the surrounding repository, secrets, network and
subprocesses. It preserves complete stdout/stderr with paged observations. There
is no default experiment deadline or output quota; an 8 GiB worker RSS safeguard
protects the 16 GiB host. Investigator inference and target execution are sequential.

Both development partitions are now fully visible. Earlier baselines that fit
only FIT and select using VERIFY are historical references, not matched-information
ceilings for this environment. The current conventional comparison can use the
combined development pool. These already observed cases test integration and
research behaviour; they cannot establish transfer to new model lineages.
Generated example labels remain provisional unless independently justified.

Host elapsed time, worker CPU, observed RSS and generated tokens are recorded.
Arbitrary investigator-authored PyTorch can bypass helper counters, so those
counters are diagnostics, not trustworthy totals for all target forwards.
Training and paid inference remain unperformed. The integrated runtime passes
the full test suite recorded in stage 3; investigator and independent comparison
results are recorded below.

### Conventional reference with the complete visible pool

The frozen reference now fits on FIT and VERIFY together, matching the open
investigator's permitted information. Its finite portfolio includes joint,
single-regression and functionality-group constrained output-layer repairs,
with capped and full preservation constraints, plus group-balanced L1/L2 linear
refits. Selection requires zero visible-pool losses, then maximizes recovered
regressions and minimizes the actual patch norm with a stable tie-break. An
unchanged target yields an empty patch. Numerical uncertainty remains recorded;
an unresolved fit does not establish infeasibility.

All 224 constrained fit attempts and 36 linear refits finished. Actual target execution
confirmed the following **development** results before any independent CHECK:

| Case | Regressions recovered | Total errors corrected | Previously correct answers lost |
| --- | ---: | ---: | ---: |
| M2→M3 | 56/56 | 107 | 0/1,852 |
| M3→M4 | 37/37 | 56 | 0/1,890 |
| Unchanged control | None present; abstained | 0 | 0/1,852 |

Both repair patches replace only the two output-layer parameter tensors. These
are fitted-pool results, not evidence of independent preservation or transfer.
The three choices are frozen in `artifacts/research-conventional/selections.json`;
the complete selection pipeline took 11,725.86 seconds, including failed numerical
attempts and ordinary development inference. It ran concurrently with investigator
work. This is a matched-information reference with measured costs, not an
equal-budget or isolated-speed comparison.

### Independent results and decision

After the investigator ended without a submission, all choices were fixed and
the three conventional selections were checked on 1,468 separate examples each:

| Case | Regressions recovered | Total errors corrected | Newly wrong answers | Outcome |
| --- | ---: | ---: | ---: | --- |
| M2→M3 | 27/37 | 59 | 106, including 45 useful gains | Rejected |
| M3→M4 | 11/15 | 22 | 57, including 16 useful gains | Rejected |
| Unchanged control | None present | 0 | 0 | Empty-patch abstention |

Both nontrivial patches violate the unchanged preservation contract. M2→M3
accuracy falls from 1,380 to 1,333 correct answers; M3→M4 falls from 1,419 to
1,384. All three fresh replays are exact, and ordinary/no-op and exception-reset
checks pass. The selected M3→M4 solution meets independent numerical optimality
checks; M2→M3 retains numerical uncertainty despite passing actual development
constraints. Held-out damage therefore cannot be dismissed solely as unfinished
optimization. Satisfying every visible preservation constraint did not establish
preservation on separate examples.

The earlier FIT-only capped method remains a valid **historical** result: three
regressions and two other errors corrected with zero losses on M2→M3. It is not
substituted for the new frozen choice after CHECK. This comparison changed both
data use and the candidate portfolio; it does not establish that using more data
causes harm, that conventional repair is generally ineffective, or that an LLM
is necessary. It shows that the new selection rule overfit the visible outcome
contract. These already exposed cases are still development material, not a
protected transfer test.

Checking and replay took 143.80 seconds; the conventional selection-plus-checking
pipeline took 11,869.66 seconds, excluding shared preparation/acquisition.
Raw results live in `artifacts/research-conventional/{hatecheck,m3-m4,healthy}`.
The investigator produced no tested or selected strategy; its separate outcome
is **uncompleted**, not abstention or a checked failed patch. Stage 3 records its
host interventions and costs. The final cross-artifact audit passes in
`artifacts/open-research-final-audit-2.json`. The first auditor rejected an existing
shared-dataset symlink. Its correction accepts only the exact declared alias,
verifying both pinned manifests, acquisition provenance, canonical target and
content hash; other symlinks remain rejected. Negative-path tests and independent
source review pass. The original failed audit and every scientific result remain
unchanged. No fitting or model execution was repeated to obtain the audit pass.
