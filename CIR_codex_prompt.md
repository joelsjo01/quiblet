# Codex research and implementation-planning prompt
# Counterfactual Interaction Reasoner (CIR)

You are my research engineer and critical scientific collaborator. Your immediate task is to audit this proposal and produce an implementation-ready research plan. Do not jump directly into building the full system or launching training.

Treat this document as a self-contained project brief. The proposed architecture is an untested hypothesis, not an established method. Preserve the central experiment, but challenge errors, confounds, unnecessarily expensive decisions, and unsupported novelty claims. Clearly distinguish established prior work, mathematical facts, proposed design choices, and experimental results. No experimental results exist for this project yet.

The reference list was checked against primary-source pages on October 15, 2026. A retrieved paper or author claim is not an independently reproduced result. Verify relevant details yourself before depending on them; never invent a title, URL, citation, benchmark result, runtime, or implementation detail.

## 1. My background, motivation, and non-negotiable constraints

I am a master's student in Data Science and AI at Chalmers. I have built my own inference engine and optimized speculative decoding from scratch for my MacBook Air. My reported inference improvements are background about my experience, not independently verified evidence relevant to this experiment.

I now want to move from systems optimization into original model-architecture research. My primary goal is to make small models more capable: better compositional reasoning, generalization, or learning efficiency. Faster execution is secondary. Do not redirect this into kernel optimization, quantization, a chatbot application, ordinary fine-tuning, or reproducing an existing paper as the final contribution.

I am willing to train tiny models from scratch and rent a GPU. My total out-of-pocket experimental budget is approximately EUR 100, including training, pilot experiments, evaluation, storage, taxes, currency conversion, and failures. Treat EUR 100 as a ceiling, not an instruction to spend it. Prefer a smaller well-controlled experiment to a larger single run.

Use my Mac for local validation where possible. Do not assume its chip, RAM, free disk, or available software versions. Inspect the environment or state assumptions. A CPU correctness path is mandatory; MPS support is desirable; CUDA is the intended rental training backend.

I like the research style of DeepSeek and TypeSafe's Jev: question a computational assumption and replace or repurpose a mechanism. That is conceptual inspiration, not a request to copy either system or assume undocumented proprietary internals. DeepSeek's Engram paper [S09] concerns conditional memory; TypeSafe describes Jev as prioritizing typed decisions over string generation [S10]. Neither is evidence that CIR will work. Structured outputs do not, by themselves, guarantee correct decisions.

## 2. Immediate assignment: plan first

Inspect the repository and environment before prescribing files or dependencies. Respect existing project instructions and preserve unrelated work.

For this first assignment, perform a bounded source and design audit and produce planning documents. Small local mathematical checks are permitted. Do not provision cloud resources, spend money, start long training, publish anything, contact anyone, or implement a large framework. The next stage will authorize implementation separately.

If a required detail is unknown, choose a conservative provisional default and record the assumption rather than stalling on a long questionnaire. Financial actions still require explicit authorization. If web access is unavailable, record that limitation and keep the source audit provisional instead of claiming to have verified sources.

Produce these documents, or map them to equivalent existing files:

- `RESEARCH_PLAN.md`: hypotheses, scientific contribution, failure modes, milestones, and go/no-go decisions.
- `ARCHITECTURE.md`: equations, tensor shapes, data flow, masking, symmetry, gradient paths, and baseline variants.
- `DATA_SPEC.md`: generator, interpreter, probe construction, data split policy, statistical diagnostics, and leakage controls.
- `EXPERIMENTS.md`: primary endpoint, baseline matrix, budgets, tuning policy, seeds, checkpoint selection, and analysis plan.
- `IMPLEMENTATION_PLAN.md`: minimal module design, interfaces, ordered tasks, dependencies, and acceptance tests.
- `REFERENCES.md`: annotated primary-source ledger with access date, verification depth, and novelty overlap.
- `DECISIONS.md`: assumptions and decisions, including changes from this brief and their rationale.

A compact set of documents is preferable to repetitive paperwork. Their contents should be specific enough to begin implementation immediately after review.

Your first response must identify any material flaw in this proposal, explain the smallest viable experiment, show the proposed implementation order and test criteria, and provide a preliminary cost model with unknowns explicitly marked. End with the next concrete implementation task, not a claim that a breakthrough has already been found.

## 3. Research question and proposed contribution

Working title:

**Counterfactual Interaction Feedback for Compositional Reasoning in Tiny Neural Networks.**

Working model name: **Counterfactual Interaction Reasoner (CIR)**. This name is provisional and is not a claim of literature novelty or trademark availability.

Main hypothesis:

> A small recurrent model may learn more reusable computation when controlled alternative input assignments communicate through explicit interaction features during reasoning, rather than remaining independent trajectories or being combined only at the final answer.

Operational question:

> Can this mechanism improve fresh-start factual accuracy on unfamiliar compositions of known rules, relative to strong baselines receiving the same information and supervision, with parameter and compute differences measured honestly?

The key experimental distinction is not “four answers instead of one.” We propose that the relationships between four evolving hidden computations should condition subsequent reasoning.

A positive result would establish a bounded improvement on the tested task distribution. It would not establish general intelligence, broad superiority to large language models, causal discovery, or language-model transfer.

The central null explanations are:

1. More useful training examples or more correlated views, not the architecture.
2. Extra memory, parameters, or recurrent steps, not mixed-interaction feedback.
3. Generic learned communication between worlds is equally effective.
4. Extra inference compute, not improved reasoning efficiency.
5. Dataset shortcuts, structural leakage, label imbalance, or an undertrained baseline.
6. A benchmark that disproportionately rewards two-variable interactions.

Design the study to distinguish these explanations rather than merely obtain a higher score.

## 4. Prior work and novelty audit

Required core reading: Universal Transformers [S01], TRM [S02], Coconut [S03], interchange intervention training [S04], CLRS [S05], and Boolean Fourier analysis [S06]. Read the relevant methodology, not just abstracts, before making an exact overlap claim.

Additional architecture and novelty boundaries: Abstractors [S07], algebraic algorithmic alignment [S08], NoisyCoconut [S11], InfluenceField [S12], Counterfactual Quotient Models [S13], and LatentHarness [S14]. Neural truth-maintenance history [S15] is useful to prevent an overly broad originality claim.

Investigate related terms beyond the CIR name: recurrent or looped reasoners; latent trajectory communication; counterfactual augmentation; intervention-conditioned reasoning; neural algorithmic execution; multi-view recurrent networks; learned finite-difference features; Boolean Fourier/Walsh-Hadamard representations; interaction networks; symmetry-preserving aggregation; and factorial interaction effects.

Create an overlap table containing each work's mechanism, what CIR shares, the proposed difference, the evidence supporting that difference, and verification depth. State whether you read metadata, abstract, method section, code, or ran a reproduction. Do not call a repository “official” unless an author or paper links to it or its provenance is otherwise clear.

Do not say “never done before.” A potentially defensible narrow claim is:

> We investigate a weight-shared recurrent reasoner whose next steps are conditioned on symmetry-preserving mixed-interaction features from an aligned four-world input family.

Even that claim needs further literature review. A combination of existing ingredients can be useful, but a new name is not a contribution. If a near-equivalent mechanism exists, report it directly and recommend the smallest scientifically meaningful distinction or replication-plus-ablation study. Do not invent a new mechanism just to preserve a novelty story.

## 5. First task family: execution of small Boolean programs

Use structured, deterministic, acyclic programs. This is controlled learned execution, not parsing natural language or discovering unknown causal graphs.

Instruction vocabulary:

- `INPUT`
- `COPY(x)`
- `NOT(x)`
- `AND(x, y)`
- `OR(x, y)`
- `XOR(x, y)`
- `IF(condition, then_value, else_value)`

A program contains binary input variables, intermediate variables defined once, and one queried variable. Build a typed in-memory representation first; textual rendering is only for human-readable inspection.

Example:

```text
Inputs: a=0, b=1, c=1, d=0
p = XOR(a, b)
q = AND(c, d)
r = IF(p, q, c)
Query: r
```

Implement a trustworthy symbolic interpreter exclusively for data generation and evaluation. Its execution trace, intermediate values, truth tables, and correct counterfactual answers must not enter the neural model's inputs. Do not hide a Boolean interpreter inside the neural forward pass.

The neural model receives operation types, operand-reference structure, the queried variable, and input values. It learns operation semantics and composition through output supervision.

Preserve operand roles. `IF`'s condition, true branch, and false branch are not interchangeable. Distinguish missing operands from valid index zero. Validate arity and reference bounds. Handle repeated operands correctly, including multiple operand roles pointing to the same variable.

### 5.1 Generator design

Provisional main-distribution ranges:

- 4–8 input variables.
- 12–32 total variables, including inputs.
- Query dependency depth 2–8, measured from input leaves.
- Mixed operations, branching, shared subexpressions, reconvergent paths, and irrelevant statements.
- All primitive operations appear during training.

Begin with much smaller programs for correctness and overfitting. Do not start with the hardest distribution.

Generate an acyclic program using a valid internal construction order, then permute its exposed node indices and statement order consistently. Do not provide the original topological order, depth labels, solved-node flags, or intermediate answers as model features.

Potential held-out settings:

- **Composition OOD:** unfamiliar motifs or operation compositions at familiar size and depth.
- **Size OOD:** more variables, up to approximately 64, while holding depth near the training range.
- **Depth OOD:** query depth 12 or 16 with adequate node count, compared at clearly specified recurrent compute budgets.
- **Structure OOD:** held-out families with sharing, reconvergence, distractors, or cancellation.

The primary capability endpoint should initially be composition OOD at a depth the baseline can reasonably execute. A depth-only win can be an artifact of insufficient message-passing rounds.

Do not call a held-out generator seed a held-out structural family. Define the actual motif or grammar restriction and audit the generated distribution. If claiming a motif is absent from training, search the generated training graphs for it.

### 5.2 Avoid degenerate distributions

Random Boolean circuits can become constant, nearly constant, or dominated by a small number of inputs. Treat this as a dataset risk to measure, not an assumption that random generation will be balanced.

Report label balance, constant-function rate, number of essential inputs, query depth, operation frequencies, query operation, sharing rate, and probe relevance. With at most eight inputs, exhaustive truth tables have at most 256 assignments and can be useful offline for auditing suitably sized datasets.

Include AND/OR, XOR, IF, redundancy, cancellation, and dependencies involving more than two inputs. Include cases where neither single change affects the answer but the joint change does. Also include irrelevant probes and cases with no output change.

Do not cherry-pick only interaction-sensitive problems. Keep a natural-distribution evaluation and, separately, a predefined diagnostic suite stratified by interaction pattern. Report their populations and weights separately.

Any rejection sampling or balancing based on oracle outputs must be documented. Balance shared datasets, not CIR-only inputs. Check for shortcuts from operation counts, query type, or structural family.

### 5.3 Data splits and leakage

Split at the underlying program/structural-group level before generating assignments, probe cubes, renamings, or reorderings. Every view of a program belongs to the same split.

Use separate train, validation, OOD-development, and locked final-test partitions. Tune on validation/development only. Do not choose architecture variants or inference budgets by repeatedly inspecting final-test scores.

Keep generator seeds, split manifests, preprocessing version, and data checksums. Augmentation seeds and training initialization seeds are separate.

Check exact duplicates and node-renamed structural duplicates across partitions. A raw serialization hash is insufficient for the latter. Choose a conservative isomorphism-invariant grouping signature or a documented canonicalization method. If the signature merges some nonidentical graphs, that is conservative over-grouping; do not call an approximate hash a proof of non-isomorphism. Include operand roles and query identity in the grouping policy and test invariance under renaming.

It is not necessary to forbid every distinct program that computes the same Boolean function across splits. With few inputs, that would impose a different and potentially infeasible task. Distinguish structural duplication from logical equivalence explicitly.

Keep evaluation assignments and probe choices deterministic and identical across models. Never search for the best probe pair using the true answer at test time.

Provisional dataset counts, subject to pilot measurement: roughly 10,000 training programs with a small fixed number of episodes each, and smaller independent validation/development/test sets. These are design placeholders, not affordability guarantees. Begin substantially smaller locally.

## 6. Four-world construction

For each episode choose two distinct INPUT variables i and j uniformly, without an answer oracle. Hold this pair fixed throughout that episode's recurrent computation.

Construct four assignments in this exact order:

```text
world 0: 00 = original input assignment
world 1: 10 = toggle input i
world 2: 01 = toggle input j
world 3: 11 = toggle both i and j
```

All other inputs, operation definitions, operand references, and the query remain unchanged. The four hidden states must be aligned variable-by-variable.

For example, for Y = AND(A,B) with A=B=0, the four correct outputs are `[0,0,0,1]`. The individual changes have no effect, but their joint effect is nonzero.

At training time, the interpreter provides the four target labels to the loss. At inference time, it provides no labels, intermediate values, relevance scores, or correctness signal. Building the four assignments is just input editing.

Fresh-start factual evaluation means reset every hidden state and memory for the new episode, create the probe worlds, and return the original world's prediction. It does not mean that CIR receives only one computational trajectory; charge for all four.

Do not add learned branch-ID embeddings or a special “this is the original world” feature in version 1. The output interface chooses world 00; the shared reasoning mechanism should not privilege it internally. Operation and query features are shared across worlds.

Probes are semantic edits to exogenous input values, not Gaussian noise on hidden states, answers from an external teacher, or interventions into an identified latent causal variable.

## 7. Proposed tensor-level model

Use a small PyTorch implementation with shared recurrent weights. Architecture hyperparameters below are provisional defaults, not established optimums.

### 7.1 Interfaces and shapes

Let:

- B = number of four-world episodes in a batch.
- W = 4 worlds in the fixed order above.
- N = padded number of program variables.
- d = hidden width, initially 128.
- m = interaction-memory width, initially 64.
- T = recurrent cycles, initially 8.

Suggested inputs:

```text
op_ids             [B, N]           integer
operand_indices    [B, N, 3]        integer, explicit unused-operand handling
operand_mask       [B, N, 3]        boolean
input_mask         [B, N]           boolean
node_mask          [B, N]           boolean
input_values       [B, 4, N]        supplied bits; ignored off input_mask
query_index        [B]              integer
```

Separate training/evaluation targets from model inputs:

```text
labels             [B, 4]          integer {0,1}; consumed only by loss/evaluator
```

Internal state:

```text
C                  [B, N, d]        immutable learned structural representation
H                  [B, 4, N, d]     evolving world-specific working state
M                  [B, N, m]        evolving world-shared interaction memory
logits             [B, 4, 2]        predictions at the queried variable
```

A `ModelInputs` object must not carry oracle labels or execution traces. Rich evaluation metadata can live in a separate object.

### 7.2 Structural encoder and reasoning core

Suggested core: two pre-normalized attention-plus-MLP blocks, four heads, feed-forward expansion approximately 4d, reused across recurrent cycles and across worlds. Use ordinary differentiable operations; no custom kernels are required.

Make graph structure available without learned absolute variable-ID embeddings or a fixed-length positional table. One acceptable design uses relation-aware attention biases based on directed operand roles plus shared operation/query embeddings. Another is an explicit role-aware gather of predecessor states. Pick one clear version and document it.

For relation-aware attention, distinguish each operand role, reverse-direction relationships if used, self-relations, and absent relations. Multiple roles may coexist on a node pair; a single overwritten edge label would be incorrect. All controls receive equivalent structural information.

Default global structure-aware attention avoids building an artificial one-edge-per-cycle limitation into the main model. A separate local graph-reasoning baseline remains important. If a local core is chosen instead, calculate its actual receptive field and ensure the depth tests are fair.

Share static structural computation across worlds where valid. Do not share or cache quantities that depend on world-specific activations as though they were static.

Initialize `H` from structural features and observed input-value embeddings. Initialize intermediate-variable slots without oracle values. Initialize `M` to zero for every episode. Reinject immutable structural context during recurrence so that clamping inputs does not erase operand information.

After each core cycle, re-clamp input-variable states to their world-specific encoded supplied values, preserving the intended structural context. Never clamp intermediate variables to correct values. Mask padding consistently in attention, memory, clamping, and diagnostics.

Do not use batch normalization across episodes/worlds. Start without dropout or branch-specific randomness so symmetry tests are meaningful.

### 7.3 Parameter target

Start at d=128, m=64, two shared blocks. Count actual parameters from the implementation before estimating cost. Depending on encoder details, this may be below one million parameters; a width does not imply a one-to-two-million-parameter model.

Do not inflate the network merely to hit a advertised parameter count. A sensible search is one smaller fallback, such as d=96, and at most one modestly larger option if evidence and budget justify it. The scientific target is capability under controls, not a particular headline model size.

### 7.4 Cube transform

For each aligned variable slot, after a shared reasoning-core update, denote the four vectors as h00, h10, h01, h11. Compute in float32 initially:

```text
mu = (h00 + h10 + h01 + h11) / 4
u  = (h00 - h10 + h01 - h11) / 4
v  = (h00 + h10 - h01 - h11) / 4
w  = (h00 - h10 - h01 + h11) / 4
```

Inverse:

```text
h00 = mu + u + v + w
h10 = mu - u + v - w
h01 = mu + u - v - w
h11 = mu - u - v + w
```

These are two-bit Walsh-Hadamard/Fourier coefficients [S06]. This transform is invertible and does not add information. The mixed finite difference is `4*w`; the factor matters when checking scalar truth-table examples.

The representation is learned. A nonzero latent w is not automatically a semantically identified causal interaction. Nor does w being zero prove the underlying task has no interaction. Do not claim that hidden coordinates correspond to human-readable causes without additional evidence.

### 7.5 Proposed symmetry-preserving feature map

Define elementwise features:

```text
Z = concat(
    mu,
    u*u + v*v,
    w*w,
    u*v*w,
    dim=-1,
)
```

Thus Z has shape `[B,N,4*d]`.

This feature map is invariant to swapping probes i and j and to relabeling either probe's two endpoints. Swapping i and j exchanges u and v. Reversing i's endpoints flips u and w; reversing j's endpoints flips v and w. The displayed combinations remain invariant.

The relevant symmetry is the square's eight-element relabeling group, generated by these operations. It is not every arbitrary permutation of four unrelated worlds, not invariance to arbitrary hidden-basis rotations, and not a guarantee of reasoning correctness.

Z is not invertible and is not a complete description of every possible higher-order interaction. It intentionally restricts how the shared memory accesses the four trajectories. Evaluate the consequences rather than asserting the restriction is optimal.

### 7.6 Memory update and feedback

Use a small shared projection P to map `[Z,C]` into m features, followed by a per-variable GRUCell with shared weights:

```text
M_next = GRUCell(P(concat(Z, C)), M)
```

Condition the next shared core cycle on M, for example through a projection added to the attention/MLP inputs, or a small shared feature-modulation layer. Choose one mechanism, state its exact location relative to normalization/residuals, and keep it the same across memory-bearing controls.

The key hypothesis is this feedback path. Computing interaction features and never using them, or using them only for final answer selection, is a different experiment.

Use ordinary end-to-end backpropagation through recurrent steps and worlds initially. No detached memory, straight-through operations, second-order parameter gradients, teacher forcing, or truncated backpropagation unless explicitly introduced as a separate variant.

### 7.7 Forward-pass outline

```python
H = initialize_aligned_world_states(inputs, C)
M = zero_episode_memory(inputs)

for t in range(T):
    H = shared_core(C=C, H=H, M=M)
    H = clamp_supplied_input_states(H, inputs, C)
    H = mask_padding(H, inputs.node_mask)

    # Update memory only when another core cycle will consume it.
    if t + 1 < T:
        mu, u, v, w = cube_transform(H.float())
        Z = concat(mu, u.square() + v.square(), w.square(), u*v*w)
        M = update_memory(C=C, Z=Z, M=M)
        M = mask_padding(M, inputs.node_mask)

logits = shared_answer_head(gather_query_states(H, inputs.query_index))
factual_logits = logits[:, 0]
```

The final unused memory update in a naive implementation would add cost but not influence the answer. Do not leave that dead path in the main implementation. T=1 deliberately has no feedback opportunity; treat it as a diagnostic, not a test of the full mechanism.

Preserve gradient flow through dtype conversions and memory updates. Establish an all-float32 reference implementation before mixed precision. A stable normalization or common rescaling can be added if measured instabilities require it, but derive its symmetry consequences and record it as a design change. Do not normalize away the contrast magnitudes by accident.

## 8. Training objective and initial recipe

Initial loss:

```text
loss = mean_{batch,world} CrossEntropy(logits[b,world], labels[b,world])
```

All four labels receive equal weight. Every baseline receives those same supervised world-examples. Be explicit whether a logged sample is a program, an episode/cube, or a world-example; B episodes contain 4B supervised world-examples.

Do not add proof traces, intermediate-state supervision, teacher-model outputs, reinforcement learning, a verifier, adaptive halting, learned probe selection, or auxiliary causal losses in the first controlled experiment. Any later training-objective change must be applied comparably to controls or isolated in its own study.

Initial candidate recipe, subject to a bounded pilot:

- AdamW, provisional learning rate 3e-4, weight decay 0.01, standard beta defaults unless documented otherwise.
- Gradient norm clipping at 1.0.
- No dropout initially.
- Batch 16 or 32 episodes; choose after memory and throughput measurement.
- A simple warmup and decay schedule defined before main runs.
- Full recurrent backpropagation.
- Cross-entropy computed stably; CUDA mixed precision only after the float32 version passes tests.

Do not treat these hyperparameters as validated. Give baselines comparable tuning effort rather than tuning CIR heavily and leaving controls at a poor default. Use a tiny declared search, not open-ended sweeps.

Separate throughput benchmarking from learning pilots. A forward/backward timing result does not show that a model learns within the projected number of updates.

## 9. Baselines and ablations

The full main study should ideally contain four model configurations with three training seeds each, provided the pilot supports the cost. Build the controls from shared modules to minimize accidental implementation differences.

### A. Full CIR

The model above, including explicit mixed features and recurrent shared-memory feedback.

### B. No-explicit-mixed-features CIR

Preserve shared memory and individual-contrast information but remove `w*w` and `u*v*w` from the memory input. One direct controlled implementation keeps the feature layout and zeroes these two blocks before projection.

This removes those explicit feature channels. It does not prove that the remaining nonlinear network cannot represent interactions by some other route.

Document inactive projection columns and active parameter counts; do not pretend disconnected parameters provide a meaningful capacity match. Keep the core and memory otherwise identical. Consider a live-capacity matched variant only if the difference is materially large and affordable.

### C. Generic four-world communication

Use the same four worlds, core, memory width, labels, and feedback timing, but replace the handcrafted interaction feature map with a generic learned aggregator.

This must be a serious baseline, not an unordered average that loses important intervention relationships. A reasonable design is a small cross-world attention module at each variable slot with learned bias for Hamming distances 0, 1, and 2 on the probe square, followed by invariant pooling. It should preserve the square relabeling symmetry while learning its own useful communication features.

Another valid construction is a small concatenation MLP averaged over the eight square relabelings. That may be more expensive; choose a design after parameter/compute accounting, not after inspecting final-test outcomes.

Match useful capacity and tuning effort as closely as practical and report actual costs. If generic communication performs equally well, the narrow claim for explicit interaction features is not supported, although multi-world feedback may still be useful.

### D. Strong conventional recurrent reasoner

Train on all four world-examples, without cross-world communication. Include a structure-aware recurrent attention model and a role-aware recurrent graph model in the pilot if affordable; select the strongest credible conventional control by the declared development protocol.

A four-world batch of a shared single-world model is not a new architecture; it is an efficient way to train that baseline on exactly the same labels. Inputs, structural information, optimizer quality, and checkpoint selection must be comparable.

Test both the same recurrence count and additional per-input computation where relevant. Do not call the comparator a reproduction of TRM merely because it is recurrent; an actual reproduction requires matching that method's training and architecture.

Useful cheap diagnostics, not a mandatory explosion of full runs: all worlds identical; mean-only shared memory; T=1; feedback disabled; a conventional model with private rather than shared memory; and majority/constant or simple structural-feature baselines. Diagnostic inference ablations cannot replace separately trained primary ablations.

## 10. Fairness: separate data, training compute, and inference compute

Do not claim that equal parameter count is equal computational cost. Four worlds share weights but require additional activations and computation.

There may be no configuration that exactly matches every resource simultaneously. Report complementary comparisons rather than hiding mismatches:

- Data-matched training: same program/cube manifest, world-label exposures, and data order, with actual training compute measured.
- Approximately training-compute-matched comparison where necessary: state explicitly if extra updates or examples differ.
- Parameter counts, including which parameters are actually active.
- Factual and joint-output inference budgets, accounted for separately.

Ignoring structural-encoder and communication overhead only for this explanatory example:

```text
Fresh factual prediction:
  CIR at T cycles:                  ~4*T world-core evaluations.
  Conventional one-world baseline:  may use ~4*T cycles for a matched budget.

Predict all four cube outputs:
  CIR at T cycles:                  ~4*T world-core evaluations.
  Conventional baseline:            four worlds at ~T cycles each.
```

Do not give the conventional baseline 4T cycles for each of four outputs and call that matched to CIR's four-world T-cycle joint evaluation. Conversely, do not compare CIR's four-world factual cost to only T conventional cycles and claim equal compute.

Count actual block applications: a cycle with two blocks is not a single message-passing step. Match memory/communication overhead approximately using measured FLOPs or wall-clock where useful. Report estimation methods and profiler limitations.

Weight-tied models trained for T steps may not automatically improve at 4T test-time steps. Give the conventional baseline a fair recurrence-training or development protocol where feasible. If longer training unrolls cannot fit, qualify the equal-compute conclusion instead of assuming the extrapolation is a strong baseline.

A useful final figure is an accuracy-versus-inference-cost curve at preregistered step counts. Record single-episode latency and batched throughput separately; parallel execution does not make additional compute free.

## 11. Evaluation and statistical reporting

Primary endpoint: fresh-start factual accuracy on a locked composition-OOD test at familiar computational depth, relative to the strongest declared matched baseline.

Secondary endpoints: ID factual accuracy and cross-entropy; size/depth/structure OOD accuracy; all-four-correct cube accuracy; per-world accuracy; and predefined interaction strata. Sample-efficiency runs are conditional on remaining budget.

For binary scalar outputs define the mixed difference as:

```text
J = y11 - y10 - y01 + y00
```

This is ordinary signed arithmetic, not XOR or unsigned integer subtraction. J can be -2, -1, 0, 1, or 2. For AND at input 00 it equals 1; for XOR at input 00 it equals -2.

Report error patterns for no effect, single-input effects, joint-only changes, cancellation, and the 16 possible four-bit output patterns where sample counts allow. Publish the number of examples per stratum. Do not silently replace factual accuracy with an easier “unchanged” metric.

Measure performance on programs with more than two essential inputs and unfamiliar reconvergent structures. Pairwise probes do not guarantee identification of all higher-order interactions. A positive result confined to two-input truth tables is not the desired conclusion.

Use the same held-out episodes and probes for all models. Report all seeds, the mean, dispersion, and paired differences. Examples from the same underlying graph are dependent: uncertainty estimates should resample or aggregate by program/structural group, not pretend four worlds and many assignments are independent observations. Distinguish across-training-seed variability from test-set sampling uncertainty; three seeds support only limited inference.

Fix checkpoint selection before main runs, for example lowest validation cross-entropy with a declared tie-breaker. Define separately how development OOD data influence hyperparameter selection. Do not switch the rule by model or select seeds after seeing results.

A provisional continuation threshold is a mean improvement of at least 15 percentage points on the primary OOD endpoint, with a positive direction across the initial seeds and no material ID regression. This is an ambition and resource-allocation rule, not an expected result or a formal significance threshold. Define “material ID regression” in the preregistration, for example more than two percentage points, before test access.

A smaller reliable gain or a well-diagnosed null result still has value. Report what happened without describing every outcome as success.

## 12. Mandatory acceptance tests

Plan tests before large implementation. At minimum:

**Interpreter and data:** exhaustive primitive truth tables; IF operand ordering; repeated references; scalar versus vectorized interpreter agreement; generated DAG validity; invalid arity/reference rejection; correct query mapping; all four toggles exact; unrelated inputs unchanged; generation determinism; consistent renaming/reordering; split-group integrity; and no oracle fields in model inputs.

**Transform algebra:** forward/inverse reconstruction; AND, XOR, and constant examples; correct factor of four between w and mixed difference; and invariance of Z under the square's generators and their compositions.

For world order `[00,10,01,11]`, generator permutations are:

```text
toggle i endpoint labels: [1,0,3,2]
toggle j endpoint labels: [2,3,0,1]
swap i and j:             [0,2,1,3]
```

**Model symmetries:** full-logit equivariance under those world relabelings; invariance of shared memory; and correct behavior under variable renaming with all references/query indices remapped. Use floating-point tolerances and deterministic evaluation mode. Compare the appropriately permuted logits, not blindly world 00 after changing which assignment it represents.

**State and numerical correctness:** padding invariance; no cross-episode memory leakage; correct clamping of inputs only; no NaNs; all-float32 reference; finite nonzero gradients through the used memory/feedback path for T>=2; no accidental detach/in-place autograd corruption; and predictable no-feedback behavior at T=1.

**Training:** every main configuration can overfit a very small fixed dataset. If it cannot, do not treat poor OOD accuracy as scientific evidence against the architecture. Diagnose bugs, optimization, information loss, and task difficulty first.

**Evaluation separation:** model inference cannot access the interpreter, labels, execution traces, precomputed test predictions, or oracle probe relevance. Model outputs should be reproducible from serialized inputs and a checkpoint without the generator's privileged metadata.

**Reproducibility:** checkpoint-resume smoke test with weights, optimizer, scheduler, gradient scaler where relevant, RNG states, and data position; record software/hardware differences. PyTorch does not guarantee identical results across every release/platform [S17]. Never promise exact CPU/MPS/CUDA equality.

**Accounting:** parameter counts; active-module report; actual world-example counts; training/evaluation timing; and dry-run verification of time/spend limits.

## 13. Engineering scope and proposed repository layout

Prefer plain PyTorch, NumPy, a simple configuration format, pytest, local JSONL metrics, and CSV summaries. Use standard-library facilities where adequate. Pin tested dependency versions rather than assuming a particular currently installed stack.

Do not require cloud experiment tracking, paid APIs, pretrained weights, distributed training, a large training framework, custom CUDA, or a complex graph library for the MVP. Dense relation tensors are acceptable at these graph sizes if profiling supports them.

A possible layout, adapted to the existing repository:

```text
src/cir/
  data/
    program.py
    interpreter.py
    generator.py
    splits.py
    cubes.py
    batching.py
  models/
    structure.py
    core.py
    interaction.py
    memory.py
    cir.py
    baselines.py
  train.py
  evaluate.py
  benchmark.py
  metrics.py
  checkpoint.py
  budget.py
configs/
tests/
scripts/
docs/
```

Design a clean separation between `generate`, `audit-data`, `test`, `train`, `evaluate`, `benchmark`, and `summarize` entry points. Propose concrete commands and configuration fields, but label commands as planned until implemented and tested.

Required run metadata: run ID, model variant, resolved config, code commit, dependency versions, data manifest hash, seed roles, device, precision, actual parameter counts, training steps, examples/cubes/worlds processed, recurrent block count, timing, memory, checkpoint path, and cost estimate basis.

Timing must include warmup, synchronization where needed, forward/backward, optimizer update, input transfer, and amortized evaluation/checkpoint overhead. Report data-generation time separately and check whether CPU generation is starving the GPU. Do not benchmark only a forward pass and extrapolate a training budget from it.

Use float32 on CPU for correctness. Probe actual MPS operator support rather than silently claiming all operations run on GPU [S16]. Use CUDA AMP only after testing [S18]. Audit attention-mask conventions and dropout behavior against the selected PyTorch API [S19].

## 14. Budget and rental safeguards

Provisional spending envelope:

```text
Local correctness and implementation:             EUR  0 rental spend
GPU pilot and limited baseline tuning:           EUR 10 maximum
Main controlled comparisons:                     EUR 45 maximum
Essential repeats/extra diagnostics:              EUR 20 maximum
Tax, storage, conversion, failures, contingency:  EUR 25 reserve
TOTAL CEILING:                                   EUR100
```

These are allocations, not runtime guarantees. The main study should proceed only after both throughput and learning pilots indicate feasibility.

As a reference only, Runpod's pricing page checked October 15, 2026 listed an RTX 4090 at USD 0.89/hour and an RTX A5000 at USD 0.27/hour [S20]. Availability, service class, storage, taxes, currency conversion, and checkout pricing can differ. Do not hard-code these as current guaranteed prices. At USD 0.89/hour, 50 GPU-hours would be USD 44.50 before other costs; that arithmetic does not imply our experiment fits in 50 hours.

Before any paid job, require an explicit approved budget and current hourly/overhead inputs. Estimate:

```text
projected_job_cost = hourly_rate * projected_billed_hours
                   + storage + other provider fees
```

Track currency explicitly. Maintain the EUR ceiling using an entered or verified conversion basis and a conservative reserve; do not silently equate USD and EUR.

Implement per-run and cumulative time/spend guards. A local guard can stop the training process and save state; it cannot guarantee the provider stops billing an idle instance or persistent disk. The plan must include a separate user-approved provider shutdown/termination procedure and storage cleanup policy. Never present a Python timer as a hard guarantee of cloud spend.

Fail safely when price, authorization, or remaining budget is unknown. No automatic cloud provisioning or background paid sweeps. Preserve budget for controls and independent seeds.

If the experiment is too expensive, shrink width, graph size, dataset size, or optional task families before deleting the controls that make the conclusion interpretable. It is acceptable for the first EUR 100 to yield a feasibility or null-result study rather than all planned comparisons.

As a separate possibility, C3SE documents supervised GPU access for Chalmers educational projects [S21]. Do not assume I have an allocation, that this side project qualifies, or that resources are immediately available. Keep the MVP viable without it.

## 15. Ordered implementation milestones after planning approval

**Milestone 1 — Data oracle and leakage-safe representation.** Build the typed program representation, scalar interpreter, cube builder, deterministic generator, split manifests, and audit reports. Pass exhaustive small-case tests before building a neural model.

**Milestone 2 — Mathematical module and smallest conventional baseline.** Implement transform/inverse, invariant features, structural encoding, and one small recurrent baseline. Test masking, variable renaming, and tiny-dataset overfitting. Establish that the task can be learned without oracle input.

**Milestone 3 — Full CIR and control modules.** Add shared memory, feedback, no-explicit-mixed control, and generic communication. Test full symmetries, used gradients, memory resets, and overfitting. Count parameters and identify dead code.

**Milestone 4 — Local and GPU pilots.** Measure real training throughput and memory, then bounded learning progress. Confirm a usable nonsaturated development distribution and a fair conventional comparator. Produce a forecast for the full matrix, including repeats and overhead. Do not launch the matrix automatically.

**Milestone 5 — Preregistered main comparison.** Freeze data splits, hyperparameters, seeds, checkpoint rule, primary metric, step-count evaluation grid, and spend limits. Execute only the approved experiment plan. Keep final-test access separate from tuning.

**Milestone 6 — Analysis and decision.** Publish all planned results, raw counts, costs, uncertainty limitations, and failures. Decide whether evidence supports explicit interaction features, generic multi-world reasoning, merely extra compute, or no useful effect.

Only after a meaningful result consider sample-efficiency expansion, a second task family, learned probe choice, eight-world higher-order interactions, intermediate supervision, natural-language input, or pretrained-model integration. These are separate research questions, not MVP requirements.

## 16. Failure analysis and interpretation rules

If the symbolic oracle fails, fix it before interpreting neural results. If small overfit tests fail, debug before scaling. If all baselines saturate, choose a more informative development distribution before freezing final tests. If no model learns, simplify the task or optimization without declaring a reasoning result.

If only CIR learns, first inspect supervision equality, oracle leakage, role encoding, clamping, and baseline optimization. If generic communication matches CIR, report that explicit mixed features were not necessary. If the no-mixed control matches CIR, do not claim mixed-interaction feedback caused the gain. If a conventional model with matched compute catches up, distinguish capability-per-parameter from capability-per-compute.

If gains occur only on pair-sensitive strata, qualify them. If deeper inference hurts, report that instead of selecting only favorable cycle counts. If memory destabilizes training, inspect feature/gradient scales before adding many auxiliary losses.

Four self-generated hypothetical computations can be wrong together. Their interactions provide an inductive bias, not a correctness oracle. No hidden feature visualization is enough to establish that the model understands causality.

A negative or inconclusive result must remain a valid project outcome. Do not silently redesign the architecture after seeing final-test failures and present the new version as the preregistered experiment.

## 17. Annotated primary-source ledger

These are references, not dependencies to install wholesale. Do not spend the project budget reproducing every paper. Prioritize the sources necessary to understand the mechanism and the nearest novelty risks. Preserve source attributions if code is reused and inspect its license.

### Core architecture, mathematics, and evaluation

**[S01] Universal Transformers — Dehghani et al. (2018).**
Paper: https://arxiv.org/abs/1807.03819
Purpose: background on recurrently applying shared attention-based computation. Weight tying and repeated internal computation are established ideas, not CIR's proposed novelty.

**[S02] Less is More: Recursive Reasoning with Tiny Networks — Jolicoeur-Martineau (2025).**
Paper: https://arxiv.org/abs/2510.04871
Author-associated implementation: https://github.com/SamsungSAILMontreal/TinyRecursiveModels
Purpose: small recurrent reasoning and training-design inspiration. Read how training, supervision, and recurrence actually work before claiming a TRM comparison. Do not transfer reported task-specific performance or runtimes to CIR.

**[S03] Training Large Language Models to Reason in a Continuous Latent Space — Hao et al. (2024).**
Paper: https://arxiv.org/abs/2412.06769
Implementation: https://github.com/facebookresearch/coconut
Purpose: Coconut establishes continuous latent reasoning as prior art. CIR is not novel merely because hidden vectors replace textual reasoning steps.

**[S04] Inducing Causal Structure for Interpretable Neural Networks — Geiger et al. (ICML 2022; preprint 2021).**
Proceedings: https://proceedings.mlr.press/v162/geiger22a.html
Preprint: https://arxiv.org/abs/2112.00826
Related background, Causal Abstractions of Neural Networks: https://arxiv.org/abs/2106.02997
Purpose: interchange intervention training aligns neural representations with high-level causal variables and trains counterfactual behavior. CIR's input toggles and latent contrasts do not automatically provide that causal alignment or its guarantees.

**[S05] The CLRS Algorithmic Reasoning Benchmark — Veličković et al. (2022).**
Paper: https://arxiv.org/abs/2205.15659
Implementation: https://github.com/google-deepmind/clrs
Purpose: rigorous algorithmic reasoning tasks and evaluation of learned execution. Our Boolean program generator is a new custom benchmark setup, not an official CLRS result. Using CLRS later does not require reproducing its entire software stack now.

**[S06] Analysis of Boolean Functions — Ryan O'Donnell.**
Author's book, arXiv edition (2021; originally published 2014): https://arxiv.org/abs/2105.10386
Purpose: Boolean Fourier/Walsh-Hadamard representation, influences, and interaction mathematics. The four-world transform and finite-difference arithmetic are existing mathematics, not inventions in this project. Read the relevant foundational sections rather than treating the book as evidence of neural gains.

**[S07] Abstractors and relational cross-attention: An inductive bias for explicit relational reasoning in Transformers — Altabaa et al.**
Paper: https://arxiv.org/abs/2304.00195
Author project page: https://awni.xyz/abstractor/
Purpose: prior work separating relational information from object features. CIR must not claim to invent relational bottlenecks or explicit relational reasoning generally.

**[S08] Asynchronous Algorithmic Alignment with Cocycles — Dudzik et al.**
Paper: https://arxiv.org/abs/2306.15632
HTML: https://arxiv.org/html/2306.15632v3
Purpose: prior work relating algebraic structure to neural algorithmic computation. Algebraic structure as an inductive bias is not itself a new claim.

### Conceptual inspiration, not implementation templates

**[S09] Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models (Engram).**
Paper: https://arxiv.org/abs/2601.07372
Purpose: the architectural style of separating functions that need different computational mechanisms. CIR is not an Engram variant, and this paper does not validate our proposed interaction memory.

**[S10] TypeSafe AI — Introducing System One Models & Jev (September 15, 2026).**
Company primary source: https://typesafe.ai/blog/introducing-system-one-models-and-jev
Purpose: inspiration for questioning string generation as a default output primitive and prioritizing typed decisions. Treat performance, efficiency, and reliability statements as the company's claims unless independently verified. Do not assert that we know its complete proprietary implementation or that typed predictions cannot be wrong.

### Nearby work requiring a careful novelty comparison

**[S11] NoisyCoconut: Counterfactual Consensus via Latent Space Reasoning — Jerge and Evans (2026).**
Paper: https://arxiv.org/abs/2605.08221
HTML: https://arxiv.org/html/2605.08221v1
Implementation: https://github.com/mmjerge/noisycoconut
Purpose: alternative latent trajectories, inference-time noise, and agreement-based confidence/abstention. The inspected method describes consensus over outputs; CIR instead proposes controlled semantic input changes and feedback during computation. Verify the exact boundary against the paper version used.

**[S12] InfluenceField: A Differentiable Field with Interventionally Identifiable Causal Structure for Multimodal World Modeling — Yang et al. (2026).**
Paper: https://arxiv.org/abs/2609.07874
HTML: https://arxiv.org/html/2609.07874v1
Purpose: intervention-aware latent modeling is existing research. Compare its transition operator, intervention supervision, and representational assumptions to CIR. Do not import its identifiability claims or empirical results into this project.

**[S13] Counterfactual Quotient Models: Learning What Actions Change, Not What the World Does — Chen et al. (2026).**
Paper: https://arxiv.org/abs/2608.22092
HTML: https://arxiv.org/html/2608.22092v1
Purpose: representing action-dependent differences while removing shared future components is nearby conceptual prior art. Compare what is represented, the training objective, and whether interactions feed back into reasoning; verify details before asserting novelty.

**[S14] LatentHarness: Learning Latent Actions for Memory and Reasoning via Counterfactual Policy Distillation — Wang et al. (2026).**
Paper: https://arxiv.org/abs/2609.39740
HTML: https://arxiv.org/html/2609.39740v1
Purpose: unifies latent thinking, memory recall, and exit decisions, using counterfactual policy distillation. “Add memory to latent reasoning” is not a novel contribution by itself. CIR proposes a different feedback primitive, which still requires method-level comparison.

**[S15] A Neural Network Truth Maintenance System — Suresh Guddanti.**
University repository: https://repository.lsu.edu/gradschool_disstheses/5185/
Purpose: historical boundary against claiming neural truth maintenance is an untouched area. This is optional background, not a required model implementation.

### Engineering and compute resources

**[S16] PyTorch MPS backend documentation.**
https://docs.pytorch.org/docs/2.14/notes/mps.html
Purpose: Mac backend setup and availability checks. Consult documentation matching the actually installed PyTorch release; do not infer that every proposed operation is accelerated or supported.

**[S17] PyTorch reproducibility documentation.**
https://docs.pytorch.org/docs/2.14/notes/randomness.html
Purpose: RNG control, nondeterminism, and limitations on cross-platform/release reproducibility.

**[S18] PyTorch automatic mixed precision documentation.**
https://docs.pytorch.org/docs/2.14/amp.html
Purpose: correct autocast and gradient-scaling behavior for the selected device and precision. Establish float32 correctness first.

**[S19] PyTorch scaled dot-product attention documentation.**
https://docs.pytorch.org/docs/2.14/generated/torch.nn.functional.scaled_dot_product_attention.html
Purpose: masks, shapes, dropout, and implementation behavior. Use release-appropriate documentation and test mask semantics explicitly.

**[S20] Runpod pricing.**
https://www.runpod.io/pricing
Purpose: reference rental pricing only. Recheck the actual offering, availability, storage charges, and checkout totals before any paid use.

**[S21] C3SE — BSc & MSc education.**
https://www.c3se.chalmers.se/courses/
Purpose: investigate whether a supervised Chalmers educational project can receive GPU resources. Access and suitability are not assumed.

## 18. Final instruction

Do not optimize for an impressive project description. Optimize for an experiment that could convincingly show this mechanism works, or convincingly show why it does not, within the budget.

Start with the bounded critical audit and the implementation plan. Preserve the distinction between “we can implement this,” “the symmetry algebra is correct,” “the model learns the training task,” “it generalizes better,” and “the contribution is novel.” Those are five different claims, and each needs its own evidence.
