# Counterfactual Interaction Reasoner (CIR)

A research project investigating whether feedback between controlled alternative
input assignments can improve compositional generalization in small recurrent
neural networks.

The initial task is learned execution of deterministic Boolean programs. Four
aligned executions share a reasoning core; interaction features between their
hidden states condition subsequent reasoning through shared memory.

## Status

Research proposal and planning stage. The architecture is an untested hypothesis;
no implementation, trained models, or experimental results exist yet.

The [CIR project brief](CIR_codex_prompt.md) records the proposed architecture,
controls, evaluation policy, implementation milestones, and experimental budget.
Its literature and engineering assumptions require verification during planning.

## First milestone

Complete the bounded source and design audit described in the brief, then produce
an implementation-ready plan. Implementation begins after that plan is reviewed.

The first implementation milestone will be a typed Boolean-program
representation, a trustworthy interpreter, and a deterministic generator with
audited train/evaluation splits.

## Repository conventions

- Keep source code, tests, configurations, split manifests, and compact research
  reports under version control.
- Put generated datasets in `data/generated/`, caches in `data/cache/`, and large
  artifacts in `artifacts/` or `checkpoints/`; these paths are ignored by Git.
- Record experimental claims together with their configurations and evidence.
- Select and pin dependencies after validating the local environment and backend
  compatibility. No project dependencies are installed by this scaffold.
