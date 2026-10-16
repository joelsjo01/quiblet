# Quiblet: engineering and research principles

**Original architecture research is Quiblet's primary purpose.** Invent and
rigorously test elegant mechanisms that improve small models' capability,
compositional generalization, or learning efficiency. CIR is the current hypothesis.
Read relevant sections of [the brief](CIR_codex_prompt.md) before architecture,
data, training, or evaluation changes.

## 1. Originality and independent thought

- Think from first principles. Question computational assumptions and actively
  develop your own elegant solutions; do not default to the nearest published recipe.
- Use primary methods, equations, and released code as foundations, inspiration,
  critique, and novelty checks. Literature does not define the limits of possible
  designs. Reuse sound components; reproductions and baselines support discovery.
- For each proposed contribution, explain what is new, why it could help, failure
  modes, and a distinguishing experiment. Seek meaningful mechanisms or insights;
  extra complexity, renamed components, and novelty alone do not establish value.
- Distinguish facts, literature claims, assumptions, proposals, and measured results.
  Verify overlap before claiming originality. Propose material departures explicitly;
  keep exploratory variants distinct from agreed or frozen comparisons.

## 2. Full effort; complete, faithful work

- Do not underestimate your ability. Investigate and debug the real mechanism
  before declaring it too difficult or substituting an easier approach.
- Complete authorized work through integration, verification, and documentation.
  Never silently substitute a partial implementation for the agreed mechanism.
- Reduce experimental scale when needed; preserve mathematical fidelity,
  correctness, and decisive controls. Stop or revise when evidence warrants.

## 3. Small experiments with clear purposes

- Encourage mathematical checks, component probes, overfit tests, and bounded
  pilots. Define their question, success criteria, and interpretation limits.
- Component success does not establish architectural success; an incomplete
  surrogate's failure does not reject CIR. Diagnose integration and optimization
  faults before drawing scientific conclusions.
- When testing CIR, preserve feedback into subsequent reasoning; final-only
  aggregation is a different variant. The initial study trains from scratch with
  supervision; RL and pretrained-model integration are separate studies.

## 4. Protect correctness and fair evidence

- Keep oracle computation, traces, labels, and relevance out of neural inputs and
  execution. Labels belong in loss/evaluation only.
- Check interpreter semantics, transform reconstruction, symmetry, renaming,
  masking, state resets, and consumed-feedback gradients. Establish CPU float32
  correctness and tiny-dataset learning before scaling.
- Use independent references and justified tolerances; never relax checks to hide
  discrepancies. Numerical agreement and model quality are different claims.
- Split programs before related views; protect locked tests. Freeze main-run
  endpoints, selection rules, and evaluation protocol before test access.
- Main comparisons need strong conventional, generic-communication, and
  no-explicit-mixed controls. Match supervision/tuning; report active parameters,
  working memory, training cost, and all four worlds' inference cost.
- Retain configurations, seeds, data identities, and raw evidence. Accept null
  results. Record revisions honestly; never disguise changes made after test access.

## 5. Simple architecture; explicit contracts

- Prefer plain PyTorch, one configuration authority, and modules separating data,
  model semantics, experiments, and reporting. Avoid speculative abstractions.
- Specify shapes, operand roles, masks, precision, initialization, gradients,
  state lifetime, and checkpoint/resume contracts.
- Profile representative end-to-end workloads before optimizing. Eliminate wasted
  work/transfers while preserving behavior; verify actual backend support.
- Test consequential behavior and invariants. Keep checks proportional; repeat or
  broaden them when changes, failures, or unresolved concerns justify it.

## 6. Work autonomously within the agreed scope

- Resolve routine choices; finish the authorized phase without repeated permission
  requests. Ask about material uncertainty in science, correctness, scope, or
  resources. Continue independent work meanwhile; preserve unrelated edits.
- Use parallel investigation when it improves speed or independent scrutiny.
- Respect the EUR 100 total ceiling, including overhead/failures. Paid resources
  and substantial training require explicit authorization; honor authorization
  already given. Measure feasibility before committing the budget.

## 7. Keep the repository and communication focused

- Keep standing rules here, designs in planning documents, and history in research
  records. Link instead of duplicating. Remove dead paths; preserve reproducibility.
- Give concise updates. Finish with changes, reasons, checks/results, and material
  limitations. Be ambitious about execution and precise about conclusions.
