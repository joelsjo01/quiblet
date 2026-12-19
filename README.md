# Quiblet

**Can a language model learn to fix another model’s regressions while preserving the gains?**

Quiblet gives **Bonsai 2.5 27B**, the investigator, a target model’s weights before and after fine-tuning. Bonsai designs experiments in Python and writes a repair program. An independent checker reruns the program from clean weights and grades the repaired model on unseen questions.

[Run a small repair](#try-the-workflow-locally) · [Train Bonsai](#train-bonsai-locally) · [Bring your own target](#prepare-and-qualify-a-target) · [Research findings](#what-we-know)

## A patch that fixed every regression and erased every gain

In an early Llama 3.2 3B experiment with the previous investigator, fine-tuning changed the verdict on 12 of 48 unseen questions. Follow those 12 questions through a patch Bonsai wrote.

![Ten answers went from correct to wrong to correct. Two went from wrong to correct to wrong. The patch recovered 10 of 10 losses and retained 0 of 2 gains.](docs/repair-example.svg)

On those 12 questions, the patched model scored eight more correct answers than the fine-tuned model. It also lost **both** answers the update had taught it. Bonsai saved this candidate but never submitted it. A [follow-up evaluation](docs/lessons.md#what-bonsai-actually-achieved) exposed the trade-off.

Quiblet measures **recovery**, **gain retention** and **damage to previously stable answers** separately. The training system runs locally. Whether reinforcement learning improves unaided repairs on unfamiliar models [remains open](#what-we-know).

## Try the workflow locally

The first experiment builds two tiny checkpoints on your machine. It uses real weight edits and independent grading. You can run it without a model download, an API key or a running chat.

Start in the repository root. The tested setup uses **macOS on Apple Silicon and Python 3.14**. PyTorch runs the target in one environment. Inspect runs the graders in another.

```sh
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
python3.14 -m venv .venv-inspect
.venv-inspect/bin/python -m pip install -r requirements-inspect.lock
```

### 1. See what rollback costs

On this constructed case, the original and fine-tuned models both score **48/72**. They disagree on which 48 answers are right. Evaluate three conventional choices on a separate set of questions. Use fresh output directories for each experiment.

```sh
PYTHONPATH=. .venv/bin/python tests/learning_fixture.py artifacts/readme-case
.venv/bin/python -m quiblet.learning.comparison \
  artifacts/readme-case/registry.json fixture artifacts/readme-controls --fractions 0.5
```

Open `artifacts/readme-controls/controls.json` and compare the `families` counts under each method in `results`. You should see the following trade-offs.

| Choice | Losses recovered ↑ | Gains retained ↑ | Stable answers broken ↓ |
| --- | ---: | ---: | ---: |
| Keep the update | 0 / 24 | 24 / 24 | 0 / 24 |
| Roll back every weight | 24 / 24 | 0 / 24 | 0 / 24 |
| Blend the two checkpoints equally | 0 / 24 | 0 / 24 | 0 / 24 |

### 2. Try a selective repair

This tiny model stores the relevant behaviors in different columns of its output matrix. The [example program](tests/learning_fixture.py) restores just one column. Inside the workspace, a strategy looks like this.

```python
from pathlib import Path
from lab import ResearchCase
from safetensors.torch import save_file

def investigate(case_dir, output_dir):
    case = ResearchCase(Path(case_dir))
    name = "lm_head.weight"
    head = case.weight(name, "updated").clone()
    head[:, 1] = case.weight(name, "reference")[:, 1]

    patch = Path(output_dir) / "patch.safetensors"
    save_file({name: head}, patch)
    return str(patch)
```

Run the [end-to-end test](tests/test_learning_assessment.py). It scripts the investigator’s decisions, executes the program, freezes the selected version and replays it on clean weights. It also checks that changing the program after submission invalidates the result.

```sh
.venv/bin/python -m pytest -q -rs \
  tests/test_learning_assessment.py::test_real_private_grade_and_session_integrity
```

Expect **1 passed**. The scripted repair recovered **24/24** losses, retained **24/24** gains and broke **0/24** stable answers. The difficult part on a real model is discovering which changes to make.

## How Bonsai investigates

Bonsai can inspect tensors and activations, run its own PyTorch experiments, debug a script and invent a repair method. Standalone investigations can also use public web research. Learning studies disable web tools.

| Tool | What Bonsai can learn or do |
| --- | --- |
| `scores(view="losses")` | Read practice questions the original got right and the update missed. |
| `benchmark(patch="fix.safetensors")` | Check all practice questions. See losses recovered, gains kept and stable answers broken. |
| `scores(result=N, view="newly_wrong")` | Inspect the errors introduced by benchmark result `N`. |
| `test(strategy="repair.py")` | Run a reusable program on both public splits and save its exact source. |
| `finish(test=N)` | Submit the frozen version from test `N` for independent checking. |

A benchmark measures a file. A submission must **recreate the weights**. Submitting an empty patch explicitly keeps the update. Stopping without submitting is recorded separately.

Long investigations outgrow the prompt. Quiblet keeps scripts, notes and full tool output on disk. When it rebuilds context, Bonsai sees recent work, measured patch versions, remaining failures and the commands that produced them. Overwriting a patch makes the old score stale. [How context rebuilds work](docs/04-training-research.md#carrying-experiments-across-context-rebuilds)

## Train Bonsai locally

The foreground runner alternates investigator inference, target execution, grading and optimization. To fit the 16 GB M4 used for development, Quiblet freezes the [Bonsai 2.5 27B MLX weights](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit/tree/aa432fd0e17612f6684e728d4d3c42b6656bcabb) and trains 540,672 parameters in a separate rank-8 LoRA adapter.

Add the MLX environment and download the pinned investigator once. The download command verifies the files in `data/cache/investigators/bonsai-2.5-27b-mlx`. Recreate step 1 in a fresh directory if your study was prepared with a previous model. Each adapter, training cache and optimizer state belongs to one base checkpoint.

```sh
python3.14 -m venv .venv-mlx
.venv-mlx/bin/python -m pip install -r requirements-mlx.lock
.venv/bin/python -m quiblet.investigator download

.venv/bin/python -m quiblet.learning check artifacts/readme-case/study.json
.venv/bin/python -m quiblet.learning run artifacts/readme-case/study.json artifacts/readme-study
.venv/bin/python -m quiblet.learning status artifacts/readme-study
```

This calibration trains on the verified scripted demonstration. Inspect `artifacts/readme-study/jobs/fit/update/checkpoint.json` for the adapter, optimizer, label counts and memory use. Run `status` from another terminal at any time. To pause, create `artifacts/readme-study/PAUSE`. Once paused, remove the marker and repeat the same `run` command with the original code and inputs.

### Where reinforcement learning enters

1. **Demonstrate.** A teacher starts from scratch or takes over a saved student investigation. Only independently successful repairs supply supervised examples. The student’s earlier mistakes stay in context and receive no imitation loss.
2. **Remove help.** Two student attempts start from the same state with separate workspaces, equal budgets and different sampling seeds. The checker scores each outcome independently.
3. **Learn from the difference.** Score recovery on the declared regressions, retention on the declared gains and damage on all stable answers. For eligible repairs that pass preservation checks, the reward is `(success + recovery × retention × (1 − damage)) / 2`. Each attempt’s reward serves as the other’s baseline in REINFORCE leave-one-out (RLOO). The default update needs different rewards on at least two training cases. Infrastructure failures invalidate the pair.
4. **Compare.** Evaluate frozen, supervised and RL investigators on fresh cases. A second supervised fit uses successful student actions from the same attempts to test whether RL adds value beyond more imitation.

For a bounded two-attempt trial, add `--pair` to the **fixture creation** command and use new case and study directories throughout. This constructed test explicitly allows one case. The earlier short trial tied at zero and correctly skipped the update. Hosted teaching is optional and disabled by default.

[Study configuration and supervision](docs/04-training-research.md#operating-the-local-study) · [Reward and eligibility](quiblet/learning/assessment.py) · [Optimizer](quiblet/learning/update.py)

## Prepare and qualify a target

Bring two compatible local Transformers checkpoints and a [behavior suite](docs/cases.md). The tested target path uses Llama-style causal models with FP16 safetensors. No real pair comes prequalified. Choose thresholds and question families before running. Replace the three input paths below.

```sh
.venv/bin/python -m quiblet.causal_case \
  /path/to/original /path/to/fine-tuned /path/to/suite.json data/generated/my-case \
  --case-group my-update --max-new-tokens 128

.venv/bin/python -m quiblet.causal_case qualify data/generated/my-case/update
.venv/bin/python -m quiblet.causal_case qualify data/generated/my-case/healthy
.venv/bin/python -m quiblet --cases-root data/generated/my-case --check
```

By default, preparation measures both checkpoints on the public `fit` and `verify` questions. Use `--blind-start` during preparation to study discovery without the opening scores. Qualification uses separate examples. The launcher checks the case and opening prompt before a long run.

**Run the conventional comparison first.** Quiblet selects a blend on public questions, freezes the choice and compares it with rollback and the unchanged update on private questions.

```sh
.venv/bin/python -m quiblet.causal_case compare-blends \
  data/generated/my-case/update artifacts/my-blend --reference-fractions 0.25 0.5 0.75
```

**Launch the investigator** when both cases qualify and the setup check passes. This command uses all three environments and the Bonsai checkpoint.

```sh
caffeinate -i .venv/bin/python -m quiblet \
  --cases-root data/generated/my-case --output artifacts/my-run
```

The [default budget](configs/investigator_bonsai_from_scratch.json) allows 24 hours for investigation and two hours for checking. Follow `artifacts/my-run/run.log`, then read `artifacts/my-run/SUMMARY.txt`. Ctrl-C requests a controlled stop.

### Screen a checkpoint pair in minutes

On Apple Silicon, point Quiblet at a trusted local [catalog](docs/target-runs.md#the-general-benchmark). It checks both checkpoints on every development question, prints losses and gains by task and prepares the public case for Bonsai.

```sh
.venv-mlx/bin/python -m quiblet screen artifacts/qwen05b-baseline artifacts/screen-final
```

This example uses the local TactLM archive. Catalogs, grader programs and checkpoints are excluded from Git. To try a new pair, pass `--original DIR --updated DIR` with verified local checkpoint directories. A fresh public catalog needs `"discovery": true` in its profile. Keep the host store outside the investigator workspace.

**On the 16 GB M4**, screening both 0.5B checkpoints and preparing the case took **4m18s** for 349 questions each across 16 tasks. A cold repeat during repository testing took **5m46s** and reproduced all 698 answers. A partial sample had reversed the direction of the math result. Quiblet selects the batch settings and keeps the question order fixed for repairs. Larger models need separate timing. [Measurements and limitations](docs/04-training-research.md#fast-checkpoint-discovery)

Rerun the same command after an interruption. Only complete groups are reusable. The optional `--seconds` budget requests cancellation once Python regains control. The printed host directory contains `report.json` with individual rule failures and signs of repetition or truncation. These are leads for investigation.

### Check a repair across domains

Use the printed `cases` path to start an exploratory investigation when ready. This separate step can run for a full day and checks a frozen, successfully replayed submission on reserved questions.

```sh
caffeinate -i .venv/bin/python -m quiblet.screen_run /path/to/cases artifacts/investigation --repair-assignment
```

Inside the investigation, `test(strategy="repair.py")` grades a reusable program on public fit and verification examples. Inspect its frozen version with `scores(test=N, split="verify")` and submit it with `finish(test=N)`. The optional `benchmark(patch="fix.safetensors")` grades a saved patch on fit by default. Its results use `scores(result=N)` and cannot be submitted. For catalog cases, requesting fewer rows can still cost a full split.

A screen creates an **exploratory** case. Training requires separate qualification on fresh, disjoint questions. Keep previously exposed targets such as TactLM in development.

### Compare the harness with Bonsai frozen

For one [public development run](docs/harness-experiments.md#one-day-with-the-integrated-workspace), give frozen Bonsai up to 24 active hours on the staged TactLM pair. It starts with no supplied code, can use as many turns as fit and may finish early. It runs locally with no hosted calls, training or access to reserved evaluation. Keep the Mac connected to power with the lid open.

```sh
caffeinate -i .venv/bin/python -u -m quiblet.harness day /path/to/cases/update artifacts/harness-day
.venv/bin/python -m quiblet.harness status artifacts/harness-day
```

Read `report.json` for progress, costs and the public replay outcome. Audit the completed run with `.venv/bin/python -m tools.bonsai_results artifacts/harness-day` before changing the source. Public replay checks whether the selected code regenerated the patch. A selective repair claim requires an independent development panel. The [matched pilot](docs/harness-experiments.md#operating-a-comparison) compares two openings.

## What we know

The [integrated workspace](docs/04-training-research.md#decision-after-the-full-day) is the default for Bonsai 2.5 and new learning studies. The measured outcome so far is one unsuccessful full-day attempt on an exposed case. [Runtime validation](docs/04-training-research.md#bonsai-25-investigator) checks the implementation.

| Evidence | Finding |
| --- | --- |
| [Bonsai 2.5, 18 December](docs/04-training-research.md#decision-after-the-full-day) | 441 completed decisions, 175 successful executions, zero formal tests and no submission before the deadline. |
| [Earlier 24-hour TactLM investigation](docs/04-training-research.md#what-the-latest-investigation-changes) | Bonsai made 303 turns and submitted no repair. An assisted blend recovered 6/8 losses and kept 4/6 gains on selected public questions. |
| [Local training trials](docs/04-training-research.md#what-happened-in-the-local-trial) | Two pairs of real student attempts produced no submissions. The short pair tied. The longer pair ran out of time. |
| [M4 implementation audit](docs/04-training-research.md#independent-audit-on-15-december) | All 313 tests passed. A 201-label supervised update peaked at 9.57 GB of MLX allocations. The optimizer checks used synthetic advantages. |

Three updates qualified for the [supervised training review](docs/04-training-research.md#supervised-training-review). Mixing 75% of the original weights with 25% of the specialist weights worked on both Qwen3 cases. None of the three blends passed the public test on SmolLM2 tracebacks.

| Independent check | Lost answers restored | New correct answers kept | Stable answers damaged |
| --- | ---: | ---: | ---: |
| [Arithmetic](docs/04-training-research.md#first-qualified-training-case) | 123/135 additions | 103/114 multiplications | 17/826 |
| [Order extraction](docs/04-training-research.md#order-results) | 139/141 dates and 79/92 years | 131/138 date conversions | 1/519 |
| [Tracebacks](docs/04-training-research.md#traceback-results), 25% original | 0/139 quoted lines and 5/44 lookups | 90/118 locations | 0/314 |

A scripted teacher reproduced the Qwen3 repairs. Bonsai has yet to find either independently. The unsuccessful traceback repair supplies no teaching examples. For development, the [Gemma grammar specialist](docs/04-training-research.md#gemma-results) needed a different blend. The public-selected 50% blend recovered all 155 lost quotations on independent questions, kept 156 of 173 new corrections and damaged none of 321 stable answers. Gemma supplies no teaching examples or training rewards.

The [file lookup specialist](docs/04-training-research.md#file-path-result) resolved only 76 of 216 paths. Both [SmolLM2 JSON studies](docs/04-training-research.md#json-follow-up-result) were inconclusive. Both updates remain outside training. In a [separate exploratory comparison](docs/04-training-research.md#the-best-fixed-fraction-changed) the 50% blend preserved all 128 JSON repairs while the 75% blend preserved only 10.

[Research plan](docs/PROJECT.md) · [Next experiment](docs/next_task.md) · [Earlier findings](docs/lessons.md) · [Training study](docs/04-training-research.md)
