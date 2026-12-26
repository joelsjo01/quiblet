# Next experiment

Use [supervised dataset v1](running.md#verify-the-supervised-dataset) for the next local SFT comparison. Its [292 decisions](04-training-research.md#repair-coverage-and-decision-quality) cover 15 training targets. Review the adapter design and training budget before fitting. Compare with the saved attention-query + feed-forward checkpoint and frozen Bonsai under the same interface and budgets. Keep Search 360M available for future work on preserving arithmetic answers unique to the update.

**Teach a change of approach.** In the adapter comparison both query-adapter routing submissions erased every new gain. In the workspace comparison six blends in one routing attempt still failed to preserve the learned behavior. Use verified examples of trying a different edit, selecting a safer earlier version and declining a harmful submission. A justified stop needs its own assessment. Keep repair credit tied to independent success. Compare with simple blends and keep separate cases for the next comparison.

**Before RL**, review supervised outcomes and reward reliability with the user. The current trainer captures feed-forward inputs only. Training the query adapter with RL would also require pre-attention inputs and causal key/value history. Require different eligible rewards on paired unaided attempts in at least two training cases.

Keep Gemma and TactLM out of training, final cases sealed and the 1.5B benchmark on hold. Review examples, splits, settings and baselines before each phase. Notify the user before training. Hosted teaching and substantial training require explicit authorization.

[Experiment history](04-training-research.md) · [Earlier development notes](https://github.com/joelsjo01/quiblet/blob/0531e1f44665a809af5ac7e82c7d9bf7c0acc104/docs/next_task.md#historical-development-evidence)
