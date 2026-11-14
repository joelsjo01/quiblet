---
name: experiment-comparison
description: Implement or debug Quiblet outcome scorers, conventional baselines, evaluation runners and comparisons of trained investigators. Use when building or changing an experiment's scoring or comparison, not for routine code edits or a mandatory review of every task.
---

# Experiment comparison

Deliver a runnable comparison and interpretable raw outcomes. Use the current
stage's question, selected cases and success criteria. Keep the scorer separate
from the policy and target execution; change a criterion explicitly when evidence
requires it, then rerun affected comparisons consistently.

## Outcome implementation

- Make the case and experimental unit explicit. Record mechanism, checkpoint ancestry,
  task family, intervention and split identity. Repeated seeds or prompts from one
  regression are not additional independent regressions.
- For repair, compute recovery, retained adaptation and declared side-effect/resource
  limits separately. A submission is a valid selective repair only if the preservation
  constraints hold. Include the unchanged changed-model and reference/rollback results.
- For diagnosis or mechanism testing, check reproducible predictions or discriminating
  experiments. Do not score persuasive prose or an influential component as a confirmed
  cause. Include healthy controls, false alarms, justified abstention and failed runs.
- Keep outcome labels and evaluation examples inaccessible to the investigator.
  Separate adaptive discovery inputs from fresh examples used to validate a discovered
  pattern. Respect the reserved-test access boundary in the project plan.

## Fair runnable comparisons

Implement the strongest relevant conventional methods alongside frozen, SFT-only
and RL investigators. Use the same permitted information, cases, reset contract
and accounting. Include simpler numerical/learned controllers when they could solve
the action-selection problem. Tune baselines on development cases.

Store raw outcomes and complete costs: case construction, training, tuning,
inference, target experiments, instrumentation and unsuccessful attempts. Give
conventional methods the budget saved by avoiding investigator overhead. If also
reporting per-case inference or amortized costs, state the deployment count and
show the underlying one-time costs rather than hiding them.

Use paired case-level comparisons when possible. Estimate uncertainty at the unit
that supports the claim; preserve dependence within shared checkpoint/mechanism
groups when resampling. With too few independent groups, report the observed
effect and uncertainty limits plainly. Avoid selecting statistical tests, cases
or stopping points to obtain a positive result.

Check scoring against a known success, a plausible-looking failure and a clean
control, then run the integrated comparison. Add checks proportionate to new risks.
Write material results in the existing stage document; do not require a separate
protocol document or approval for every reversible change.
