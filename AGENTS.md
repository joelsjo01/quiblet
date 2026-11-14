# Quiblet: engineering and research principles

Train a small pretrained LLM with RL to generate reusable executable strategies
for investigating neural models and verifying useful interventions. Read
[the project plan](docs/PROJECT.md) before changes to the environment, models,
training, or evaluation.

## Core mandate: research AND engineering

Quiblet is BOTH a research and engineering project. Its success requires a
substantial working system and credible evidence of a useful, distinctive
capability. Apply these priorities throughout the project:

- **Pursue originality.** Identify the useful behavior we aim to improve, examine
  the closest existing work and build the experiment that distinguishes our
  contribution. Established components are welcome; assembling agents alone is
  insufficient.
- **Use your capabilities confidently.** Act as an expert research engineer who
  can own large, coherent implementations. Do not shrink the ambition because of
  an assumed coding-agent limitation. Let actual evidence and resource constraints
  determine scope. The small investigator model's capabilities are a separate
  empirical question.
- **Take substantial steps.** Carry authorized milestones through implementation,
  integration, execution and verification. Plans, scaffolds and isolated tiny
  probes are intermediate work. Keep moving toward the complete intended result.
- **Make science serve progress.** Use literature and analysis to resolve decisions
  and improve experiments. When building or measuring answers the question better,
  do that. Avoid bureaucratic gates, exhaustive surveys and repeated miniature
  reports. Keep code and documentation minimal and clear; never weaken a design
  or experiment merely to make it easier or obtain a positive result.

Keep independent checking, fair comparisons and resource limits intact while
working this way. They support the result rather than requiring extra ceremony.

## Research judgment

- Think independently. Pursue a useful capability with substantial engineering,
  actual model improvement and measurable value. Use established components when
  sound; new architectures or RL algorithms are not required.
- Investigate alternatives and primary sources before committing. Explain each
  proposed contribution, its rationale, failure modes and distinguishing
  experiment. Verify prior art before claiming originality.
- Distinguish proposals, assumptions, literature claims and measured results.
  Additional agents, complexity and plausible explanations do not establish
  novelty, understanding or improvement.
- Keep designs minimal and explain them clearly. Do not weaken an experimental
  contract for convenience or to obtain a positive result. Small probes establish
  feasibility; the goal is a complete, rigorously evaluated system.

## Correctness and evidence

- Keep the trained investigator distinct from the target models. Define task
  behavior, permitted observations and interventions, execution bounds, checkpoint
  resets and replay. Separate execution, checking, training and evaluation.
- Distinguish observed regressions, proposed explanations, causal evidence and
  verified repairs. An influential component is not automatically defective.
  Numerical differences or expected compression trade-offs alone are not bugs.
- Verify outcomes independently on separate examples. Selective repair must recover
  the affected behavior while preserving useful adaptation and satisfying declared
  side-effect and resource constraints. Include healthy controls and abstention.
- Keep hidden causes, oracle reproductions and reserved answers outside policy
  inputs. Split mechanisms and checkpoint/training lineages before generating
  related variants. Freeze selection rules and main comparisons before final tests.
- Compare strong conventional methods, frozen/SFT/RL investigators and, when
  relevant, coordinated versus equally many independent workers. Match information
  and total budgets. Separate investigator learning from target-model improvement.
- Preserve configurations, versions, seeds, data/checkpoint identities, exact
  interventions and raw results. Report natural and constructed cases separately.
  Accept null results and record revisions honestly. Component success is not
  system success; state the limits of the evidence.

## Implementation and resources

- Prefer simple modules and established tooling. Avoid speculative abstractions.
  Test consequential invariants proportionally and verify resets and interventions.
- Establish correct execution/checking and a tiny learning probe before scaling.
  Profile complete workloads, including target execution, investigator inference,
  instrumentation, data/case construction, search, tuning, training and evaluation.
- Work autonomously through authorized work; preserve unrelated edits. Use parallel
  investigation when useful. Ask only about material uncertainty in scope,
  correctness, science or resources.
- Respect the USD 100 initial budget and standing EUR 100 total ceiling, including
  overhead and failures. Paid resources and substantial training require explicit
  authorization; honor authorization already given. Measure feasibility before
  committing the budget. Caching and public checkpoints do not make new compute free.

## Keep work focused

- Follow the six stages in [docs/PROJECT.md](docs/PROJECT.md). When a stage starts,
  create its numbered research document directly in /docs using the specified name.
  Research evidence and alternatives before implementation; small investigative
  probes are appropriate. Record decisions and material results in that same file.
- Keep the overall plan in docs/PROJECT.md and a short, flexible status in
  [docs/next_task.md](docs/next_task.md). Create no future-stage placeholders,
  duplicate reports or routine diaries. Remove obsolete paths.
- Communicate plainly and concisely: what changed, why, how it was verified,
  what the results support and what remains uncertain.

## Project skills

Use the relevant skill for its technical work; load only what the task needs.
Skills support this mandate and do not select the project capability or stack.

- [ambitious-engineering](.agents/skills/ambitious-engineering/SKILL.md): own
  substantial engineering work through implementation, execution and verification.
- [neural-model-investigation](.agents/skills/neural-model-investigation/SKILL.md):
  implement inspection, intervention, reset and replay tools.
- [investigator-training](.agents/skills/investigator-training/SKILL.md): implement
  trajectories, SFT/RL, reward integration and training diagnostics.
- [experiment-comparison](.agents/skills/experiment-comparison/SKILL.md): implement
  outcome checking, strong baselines and comparisons of complete costs.
- [huggingface-trackio](.agents/skills/huggingface-trackio/SKILL.md): log and inspect
  experiment metrics when Trackio is useful.
- [pdf](.agents/skills/pdf/SKILL.md): inspect actual paper figures, tables and PDF
  layout when needed. Research notes follow the stage-document workflow above.
