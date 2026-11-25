# Preparing a repair case

A case consists of an original checkpoint, an updated checkpoint and a JSON file defining the behavior you expect. Use compatible local Transformers models with the same parameter names and shapes, tokenizer vocabulary and chat template. The tested starting point is Llama-style FP16 execution with safetensors weights, either in a single file or with a shard index.

## The suite file

The top-level fields are `version` (1), `contract` and `parts`. The executable example in the tests builds the entire suite and two deliberately different tiny language models. It gives you a working input to read before designing a real case. [Example suite and target pair](../tests/test_causal_evaluation.py)

| Split in `parts` | Who uses it | Purpose |
| --- | --- | --- |
| `qualification` | Private checker | Establish that the real update has the claimed gain and regression. Check that the healthy control qualifies. |
| `fit` | Investigator | Measure the starting behavior and develop experiments. |
| `verify` | Investigator | Compare and revise candidate patches on another public set. |
| `check` | Private checker | Score a frozen selection on unseen questions and replay it. |

Each split contains an array of questions and covers every declared behavior. Give each question a unique ID. Put paraphrases, related templates and variants of the same underlying question in one family and one split. An example numerical question looks like this:

```json
{
  "id": "fit-cables-01",
  "family": "cable-bundles-01",
  "behavior": "arithmetic",
  "prompt": "Three bundles each contain four cables. How many cables are there? Give the number.",
  "check": {"kind": "number", "answer": "12"}
}
```

Use `{"kind": "exact", "answers": ["blue", "Blue"]}` for accepted strings or `{"kind": "json", "answer": {"color": "blue"}}` for a structured answer. Numerical rules also support units and absolute or relative tolerances. Mark a question `"critical": true` when losing that answer should fail preservation.

## Decide what would count before running

Set `contract.alpha` and define one rule in `contract.behaviors` per behavior name. Include at least one `gain` and one `regression`. A `guard` monitors other behavior that should stay stable. Each rule has the following fields, with fractions between zero and one.

| Field | Meaning |
| --- | --- |
| `role` | `gain`, `regression` or `guard` |
| `min_change` | Minimum meaningful improvement or decline between the original checkpoints |
| `min_updated_accuracy` | Minimum accuracy required of the fine-tune on its claimed gain |
| `min_recovery` | Minimum share of regression families the repair must recover |
| `min_gain_retention` | Minimum share of newly gained families the repair must retain |
| `max_loss` | Maximum permitted loss of previously correct behavior. Zero requires zero observed losses. |

Supply all fields. Use zero for thresholds that do not apply to that role. Choose thresholds from the intended use. Independent families and statistical uncertainty determine whether the available questions establish the claim. An inconclusive qualification is a valid outcome.

By default the control compares the updated checkpoint with itself. Supply `--healthy-updated PATH` during preparation for a distinct healthy update. Run the qualification on both cases before the launcher's `--check`. Keep the entire case root private and expose only the public bundle to the investigator, as the launcher does. [Preparation and run commands](../README.md#prepare-and-qualify-a-target)
