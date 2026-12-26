# Research plan

Train a small pretrained language model to design experiments, diagnose learned regressions and submit reusable programs that repair another neural model's weights. Measure whether training improves that investigator on unfamiliar targets and whether its repairs justify their cost.

## What counts as success

- Teach repair only on updates with both a meaningful gain to preserve and a demonstrated regression to recover. Healthy-target detection is outside the task. If the experiment budget is exhausted and all tested repairs are inadequate, record a decision to submit nothing separately. It earns no repair credit.
- Choose thresholds, related-question groups, model lineages and independent splits before testing. Limit exploratory feedback to public examples. Freeze the strategy and patch before independent checking.
- Measure gains retained, regressions recovered, previously correct answers lost and whether the run finished. Record compute and elapsed time for preparation, inference, failed experiments, checking and training.
- Compare against leaving the update alone, rollback and development-selected weight blends. Compare frozen, supervised and RL-trained investigators with equivalent information and budgets. Report guided repair and blind discovery separately.
- A verified patch is a result for the target. Investigator learning needs a matched comparison of the investigator before and after training. Transfer needs unseen mechanisms and model lineages.

## Research stages

1. **Capability** (`01-capability-research.md`). Define a capability that can be distinguished from established methods.
2. **Cases** (`02-cases-and-environment-research.md`). Build reproducible cases, independent evaluation and conventional baselines.
3. **Investigator** (`03-model-research.md`). Select a model that can complete the task within budget.
4. **Training** ([training and generalization study](04-training-research.md)). Compare frozen, supervised and RL investigators once the environment yields informative outcomes.
5. **Coordination** (`05-coordination-research.md`). Evaluate orchestration when it changes the outcome. Development evidence currently favors a solo investigator with a persistent workspace.
6. **Final evaluation** (`06-evaluation-research.md`). Freeze methods and run the reserved evaluation.

See the [next experiment](next_task.md) for current priorities and [How Quiblet got here](lessons.md) for earlier findings. Record consequential new stage results under the project's numbered research-document convention.

The initial project budget is USD 100 with a standing EUR 100 total ceiling, including evaluation, overhead and failures. Paid resources and substantial training require explicit authorization.
