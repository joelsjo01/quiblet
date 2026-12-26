# Preparing a repair case

A case consists of an original checkpoint, an updated checkpoint and a JSON file defining the behavior you expect. Use compatible local Transformers models with the same parameter names and shapes, tokenizer vocabulary and chat template. The tested starting point is Llama-style FP16 execution with safetensors weights, either in a single file or with a shard index.

The updated directory can also contain a standard PEFT linear LoRA adapter. Supply the original as the first argument. Preparation checks the adapter's declared parent, applies its two matrices to each targeted weight in FP32 and rounds once to the shared FP16 execution precision. It records the input hashes privately. A local adapter can declare its original directory by absolute path. Unsupported adapter variants and conflicting copies of a tied weight stop preparation.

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

Use neutral public identifiers and behavior names such as `tool_selection`. A label like `broken_layer_12` gives away a diagnosis even with a blind start. Keep the expected direction in the private contract. Use a neutral name for the run directory too, since interactive Python can see its working directory.

Use `{"kind": "exact", "answers": ["blue", "Blue"]}` for accepted strings or `{"kind": "json", "answer": {"color": "blue"}}` for a structured answer. Numerical rules also support units and absolute or relative tolerances. Mark a question `"critical": true` when losing that answer should fail preservation.

For a function-calling question, give the row a `tools` list. Each entry declares a function name and a JSON Schema for its parameters. The target receives those definitions through its own chat template. For example, these two fields can accompany a question asking for weather in Paris and Tokyo.

```json
{
  "tools": [{"type": "function", "function": {
    "name": "weather",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
  }}],
  "check": {"kind": "tool_calls", "calls": [
    {"name": "weather", "parameters": {"city": "Paris"}},
    {"name": "weather", "parameters": {"city": "Tokyo"}}
  ]}
}
```

The checker compares the entire reply. Independent calls may arrive in any order, as one JSON object, an array, or multiple objects separated by commas or semicolons. Repeats count. Missing calls, extra calls, incorrect arguments and trailing prose fail. For a no-call question that asks for `[]`, use `"calls": []`. Malformed responses fail. This measures an explicit no-call response. Other refusal formats need their own stated answer contract.

To score any JSON value satisfying a structure, include the requested structure in the target's prompt and set the check to `{"kind": "json_schema", "schema": ...}`. Quiblet uses JSON Schema draft 2020-12 and permits local fragment references. The `format` keyword is an annotation. The public lab and Inspect use the same grading rules. These local tasks use fresh questions and declared rules. Published BFCL and SchemaBench scores were measured with the authors' own protocols. [BFCL Llama handler](https://github.com/ShishirPatil/gorilla/blob/main/berkeley-function-call-leaderboard/bfcl_eval/model_handler/local_inference/llama_3_1.py) · [SchemaBench study](https://aclanthology.org/2025.acl-long.243/)

## Decide what would count before running

Set `contract.alpha` and define one rule in `contract.behaviors` per behavior name. A paired repair study requires at least one `gain` and one `regression`. A `guard` monitors behavior that should stay stable. Each rule has the following fields, with fractions between zero and one.

| Field | Meaning |
| --- | --- |
| `role` | `gain`, `regression` or `guard` |
| `min_change` | Minimum meaningful improvement or decline between the original checkpoints |
| `min_updated_accuracy` | Minimum accuracy required of the fine-tune on its claimed gain |
| `min_recovery` | Minimum share of regression families the repair must recover |
| `min_gain_retention` | Minimum share of newly gained families the repair must retain |
| `max_loss` | Maximum permitted loss of previously correct behavior. Zero requires zero observed losses. |

Supply all fields. Use zero for thresholds that do not apply to that role. Choose thresholds from the intended use. Independent families and statistical uncertainty determine whether the available questions establish the claim. An inconclusive qualification is a valid outcome.

By default the control compares the updated checkpoint with itself. Supply `--healthy-updated PATH` during preparation for a distinct healthy update. Run the qualification on both cases before the launcher's `--check`. Keep the entire case root private and expose only the public bundle to the investigator, as the launcher does. [Preparation and run commands](running.md#prepare-a-target)

## Investigate a healthy update from the beginning

This historical control tests the general investigation launcher. The guided repair collection excludes healthy targets. Its optional stop decision concerns a confirmed regression with no acceptable tested repair.

Use `--standalone-healthy` to give Bonsai its own fresh investigation of a changed checkpoint expected to preserve useful behavior. Supply a suite with the same four independent splits. Use only `guard` roles and give every behavior a positive `min_updated_accuracy`. Both checkpoints must clear that accuracy floor and satisfy the declared preservation criteria on qualification. The final checker repeats these measurements on unseen questions and requires an explicitly submitted empty patch. Stopping without submitting leaves the trial incomplete.

Supply `--blind-start` for every trial in a blind comparison. Bonsai can run its own public measurements in either mode.

Once the healthy update has been constructed and verified, supply its two local directories and a frozen guard suite. [Selected control](target-runs.md)

```sh
.venv/bin/python -m quiblet.causal_case \
  /path/to/healthy-original /path/to/healthy-updated \
  /path/to/guard-suite.json data/generated/pair-c \
  --case-group smollm2 --max-new-tokens 128 --standalone-healthy --blind-start
.venv/bin/python -m quiblet.causal_case qualify data/generated/pair-c/case
.venv/bin/python -m quiblet --cases-root data/generated/pair-c --check
```

Choose the generation allowance when designing the suite. To start the investigation after qualification, run `caffeinate -i .venv/bin/python -m quiblet --cases-root data/generated/pair-c`. The healthy label and thresholds stay with the checker.

## Public benchmark and repair checks

For a measured start, run the preparation command without `--blind-start`. It writes a read-only `development-benchmark.json` into each case bundle with both checkpoints' answers to every FIT and VERIFY question. The opening counts summarize FIT. The preparation log shows completed questions and cache hits; repeating an interrupted command with the same inputs reuses completed batches from `.public-baselines` beside the case root.

Bonsai’s `scores()` tool reads saved public grades. Choose `split="fit"` (practice, the default) or `split="verify"` (public verification). `view="losses"` and `view="gains"` compare the two original checkpoints question by question. `view="failures"` lists questions the updated model missed, or the candidate missed if you supply a result number. `scores(id=...)` shows the prompt, grading rule and answers. Use the returned next offset for more entries. For a long reply or rule, request `scores(id=..., field="updated_answer")` or `field="check"` and follow the returned character offset. In Python, `json.loads((SCORES_DIR / "fit.json").read_text())` after `import json` reads every complete row. A blind start includes the public questions and grading rules only.

`benchmark(patch="fix.safetensors")` checks a saved file on clean updated weights across the full practice split. With measured endpoints, each pair of counts shows the observed number and the number eligible. A result of `[0, 0]` means no eligible examples. Metric changes are relative to the updated checkpoint. Use `scores(result=N, view="fixes")` for newly correct answers or `view="newly_wrong"` for answers the patch broke. Each result’s `rows_file` is available under `SCORES_DIR`. The protected final split stays outside both tools.

Filters such as `ids`, `behavior` and `limit` restrict the rows returned. On a new catalog case the first nonempty patch measurement runs the entire requested split in its frozen order, even for one ID. The same applies to a limited strategy test on each split. The receipt separates reported questions from new generations. An identical patch can reuse a completed split.


For the selected sample, `correct` counts correct patched answers. When saved baselines are available the same response includes `reference_correct` and `updated_correct`. For open-ended work the Python lab supports live model edits, `case.predict(custom_rows)`, and `case.score(custom_rows, answers)`. A submitted strategy also gets `SCORES_DIR` with the current case’s public FIT and VERIFY rows. Replaying on a fresh target rebuilds these files from that target’s public inputs. Candidate result files belong to the original investigation.

To exercise the whole repair program, `test(strategy="repair.py")` builds the patch and evaluates both public splits. These formal tests reuse the host's earlier measurements for the same patch. The investigator's editable workspace cache is excluded from submitted code and the independent checker. Final checking uses unseen examples after the program reproduces the selected weights.
