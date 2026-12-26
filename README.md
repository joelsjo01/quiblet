# Quiblet

**Can a language model learn to repair another model’s regressions while preserving its new skills?**

Quiblet gives [Bonsai 2.5 27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit) two versions of a target model and a Python workspace. Bonsai’s task is to investigate what changed, write a program that edits the target’s weights and test it. An independent checker runs the program again from clean checkpoints and grades the result on unseen questions.

[Try a repair](#try-a-repair) · [Architecture](#architecture) · [Learning](#how-bonsai-learns) · [Models and data](#models-and-data) · [Results](#results)

## What counts as a repair?

A banking specialist learned to classify customer requests. It also started returning intent labels when asked to copy a support ticket ID. Rolling back the update would restore ticket copying at the cost of the new classification skill.

Two programs used the same public examples to repair ticket copying. The [independent check](docs/models.md#verified-repairs) scored each trade-off separately.

| Banking repair | Lost answers restored ↑ | New gains kept ↑ | Stable answers broken ↓ | Verdict |
| --- | ---: | ---: | ---: | --- |
| Blend the original and updated weights | 94/172 | 98/105 | 13/257 | Failed |
| [Edit the last feed-forward projection](tools/diversity_programs/margin.py) | **136/172** | **99/105** | **1/257** | Passed |

The blend exceeded the 5% damage limit and introduced new ticket-copying errors. Both repairs were scripted. Quiblet tests whether Bonsai can design and select a repair on a different model without that help.

## Architecture

```mermaid
flowchart LR
    A["Target checkpoints<br/>Original + updated"] --> B["Bonsai<br/>Python workspace"]
    B -->|Run a program| C["Public tests"]
    C -->|Scores and errors| B
    B -->|Submit a tested version| D["Independent checker<br/>Clean replay"]
    D --> E["Recovery<br/>Retention<br/>Damage"]
```

1. **Build a case.** [Qualify the update](docs/cases.md) on separate examples. It must show a gain worth keeping and a regression worth repairing. Define acceptable side effects before the investigation.
2. **Investigate.** Bonsai reads public answers, inspects weights and writes Python edits. A formal `test` runs the program on a fresh copy of the updated model and measures the patch on both public splits.
3. **Verify.** With `finish`, Bonsai submits the exact version saved by a test. The [checker](quiblet/learning/assessment.py) rebuilds the patch and checks the target against private examples. If every tested repair is inadequate, Bonsai can stop without submitting. This earns no repair credit.

### Why the workspace matters

Early investigators got stuck rereading files or losing track of which edit produced a score. Quiblet gives one investigator a [persistent workspace](quiblet/research_workspace.py). Scripts and logs stay on disk. When the prompt fills up, [context rebuilding](quiblet/continuity.py) brings back recent experiments, failing examples and the matching patch versions. Editing a patch makes its old score stale.

In a [24-hour run on TactLM](docs/04-training-research.md#decision-after-the-full-day), Bonsai made 441 decisions and repeated 99 of 183 file reads without running a formal test. The [guided repair workspace](quiblet/edit_program.py) opens with the target’s tensor names and shapes. Bonsai can inspect a fresh model with `python(code)` or measure a complete edit with `test(code)`. Only a test creates a selectable patch. Guided studies allow six test attempts. Bonsai can submit any valid attempt or stop.

## How Bonsai learns

Quiblet trains the **investigator** through [LoRA adapters](quiblet/learning/adapter.py) in Bonsai’s final block. Bonsai’s base weights and the target checkpoints stay fixed.

### Supervised fine-tuning

A model that rarely submits a program gets little feedback about repair quality. The [teaching pipeline](tools/teaching) records how to test an edit, change approach after a failure, return to a stronger earlier attempt or stop when every tested edit fails.

The [first study](docs/04-training-research.md#paired-supervised-pilot) taught the same actions from a fresh workspace and after four of Bonsai’s own turns. Only verified teacher calls and their end tokens receive training loss. Earlier mistakes provide context.

The [edit study](docs/04-training-research.md#learning-to-test-and-submit-a-weight-edit) used six lessons with 21 decisions and 2,323 labeled tokens. It compared two adapters with **675,840 trainable parameters each**. One trained only the feed-forward projections. The other split the same budget between feed-forward projections and attention queries.

### Reinforcement learning

Several programs can solve a case. Reinforcement learning (RL) lets Bonsai try its own approaches and learn from what the repaired target actually does.

Quiblet runs two unaided attempts from the same starting state with different sampling seeds and equal budgets. [REINFORCE leave-one-out (RLOO)](quiblet/learning/batches.py) compares each attempt’s reward with the other’s. The difference tells the optimizer which actions to encourage and which to discourage. A tie gives no learning signal. By default, two distinct training cases must produce informative pairs before an update.

For repairs that pass the preservation checks, the [reward](docs/04-training-research.md#what-gets-rewarded) is `(success + recovery × retention × (1 − damage)) / 2`. Success is 1 if every required check passes and 0 otherwise. A confirmed preservation failure scores zero. Worker failures are excluded.

A separate supervised comparison reuses successful actions from the same attempts to measure what RL adds beyond imitation. The current RL trainer supports feed-forward adapters only.

## Models and data

The [v1 supervised dataset](docs/04-training-research.md#repair-coverage-and-decision-quality) contains **292 decisions** and **51,230 labeled tokens** from 15 training targets. Its 152 demonstrations include 41 distinct, independently verified repairs. The labeled edits span 11 broad methods. The [results below](#results) come from the earlier six-lesson study. [Verify or rebuild v1 locally](docs/running.md#verify-the-supervised-dataset).

The table below describes the earlier pilot. Of 21 candidate cases, 14 produced verified repairs. The pilot used **12 checkpoint pairs** across four model families. Each has a demonstration and a correction. The two training sets each contain **74 teacher decisions** and **11,903 labeled tokens**.

| Role | Starting model | Updated targets |
| --- | --- | --- |
| Investigator | [Bonsai 2.5 27B · MLX 2-bit](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit) | [Trainable adapter](quiblet/learning/adapter.py) |
| Training | [Qwen3 0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | [Multiplication](https://huggingface.co/puravmanot/qwen3-0.6b-three-digit-multiplication-grpo) · [Orders](https://huggingface.co/kukutx/qwen3-0.6b-order-extract) |
| Training | [Qwen3 0.6B · Unsloth](https://huggingface.co/unsloth/Qwen3-0.6B) | [Banking](https://huggingface.co/mikan-research/banking77-qwen3-0.6b-lora) · [Entity extraction](https://huggingface.co/mikan-research/fewnerd-qwen3-0.6b-grpo-lora) |
| Training | [SmolLM2 135M Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) | [Action routing](https://huggingface.co/ishaanranjan/slm-agent-action-router-smollm2-135m) · [Tracebacks](https://huggingface.co/ishaanranjan/slm-agent-trace-localizer-smollm2-135m) · [Evidence judging](https://huggingface.co/ishaanranjan/slm-agent-evidence-judge-smollm2-135m) |
| Training | [SmolLM2 360M Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) | [Action routing](https://huggingface.co/ishaanranjan/slm-agent-action-router-smollm2-360m) · [Tracebacks](https://huggingface.co/ishaanranjan/slm-agent-trace-localizer-smollm2-360m) |
| Training | [LFM2 350M](https://huggingface.co/LiquidAI/LFM2-350M) | [Extraction](https://huggingface.co/LiquidAI/LFM2-350M-Extract) · [Japanese personal data](https://huggingface.co/LiquidAI/LFM2-350M-PII-Extract-JP) |
| Training | [Granite 4.0 350M](https://huggingface.co/ibm-granite/granite-4.0-350m) | [Text to JSON](https://huggingface.co/barha/granite-text-to-json-350m-lora) |
| Verified alternatives | [Qwen3](https://huggingface.co/Qwen/Qwen3-0.6B) · [SmolLM2 135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) | [SQL](https://huggingface.co/distil-labs/distil-qwen3-0.6b-text2sql) · [Search queries](https://huggingface.co/ishaanranjan/slm-agent-search-query-gen-smollm2-135m) |
| Development only | [Gemma 3 270M IT](https://huggingface.co/unsloth/gemma-3-270m-it) | [Grammar correction](https://huggingface.co/akashsomanai/grammar-corrector-gemma-3-270m-it) |

The [case catalog](docs/models.md) lists all 21 candidates, exact model revisions, question sources, repair methods and independent scores. The repository includes the builders and graders. Model weights, generated questions and study archives stay local.

## Try a repair

The tested environment is **macOS on Apple Silicon with Python 3.14**. The example creates two tiny checkpoints locally, executes a scripted repair and verifies it on separate examples. It needs no Bonsai download or API key. Run from the repository root.

```sh
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
python3.14 -m venv .venv-inspect
.venv-inspect/bin/python -m pip install -r requirements-inspect.lock

.venv/bin/python -m pytest -q -rs \
  tests/test_learning_assessment.py::test_real_private_grade_and_session_integrity
```

Expect **1 passed**. The [example program](tests/learning_fixture.py) restores one column of the output matrix. It recovers 24/24 losses, retains 24/24 gains and breaks 0/24 stable answers in this constructed case.

Quiblet is designed for local runs on the 16 GB M4 used for development. MLX runs Bonsai, PyTorch supports target experiments and Inspect runs in a separate grading environment. Quiblet alternates memory-intensive phases. The investigator’s web tools are disabled during learning.

[Run the baselines](docs/running.md#compare-three-baselines) · [Install Bonsai](docs/running.md#install-bonsai) · [Bring your own target](docs/running.md#prepare-a-target) · [Run the tests](docs/running.md#development-checks)

## Results

In [18 matched investigations](docs/04-training-research.md#learning-to-test-and-submit-a-weight-edit), each version of Bonsai tried three familiar training cases twice in the same guided workspace. Only the adapter that trained attention queries submitted changed weights in all six attempts.

| Investigator | Submitted changed weights | Passed independent checks |
| --- | ---: | ---: |
| Frozen Bonsai | 2/6 | 1/6 |
| Feed-forward only | 3/6 | 1/6 |
| Feed-forward + attention queries | **6/6** | **2/6** |

Bonsai passed only on extraction. A simple weight blend passed both extraction and arithmetic. On routing, both submissions from the attention adapter erased all 164 new gains.

In a [separate workspace comparison](docs/04-training-research.md#workspace-comparison-with-the-investigator-held-fixed), disposable inspection eliminated empty tests, but Bonsai spent 304 of 365 turns in the two inspection variants using Python. The only verified repair matched a simple blend. The revised workspace makes repeated work visible and keeps the remaining budget and public results in view.

**Next step** — Keep the attention and feed-forward adapter as the leading candidate. Continue supervised training to teach Bonsai when to change methods or decline a harmful edit before moving to RL.

[Research plan](docs/PROJECT.md) · [Harness experiments](docs/harness-experiments.md) · [Training design and evidence](docs/04-training-research.md)
