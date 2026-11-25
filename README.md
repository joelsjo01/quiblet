# Quiblet

**Can a language model repair what another model's update broke while keeping what the update taught it?** Quiblet tests that question on the model's actual weights.

Bonsai, the investigator, can read the target's weights, run Python experiments, research methods and write a repair. It submits a program that produces replacement weights. Quiblet runs the program again, applies the weights to a clean target and tests it on questions Bonsai has never seen.

**Research status.** Bonsai has produced real weight changes. In an earlier Llama experiment, one saved candidate recovered all 10 regressions on 48 unseen questions and lost both answers newly learned by the fine-tune. Bonsai never submitted that candidate. That trade-off is why Quiblet measures recovery and preservation separately. Training an investigator that generalizes across targets remains the research goal. [Measured results and lessons](docs/lessons.md)

## A repair run

| When | What happens |
| --- | --- |
| Before the investigation | Define the behaviors that should improve, recover or stay stable. Check the update and a healthy control on private qualification questions. Weak evidence can stop the run here. |
| At the first turn | Bonsai gets both checkpoints, a tokenizer, labeled practice questions and a workspace. By default it sees which public answers improved or regressed. A blind start measures whether it can discover the problem itself. |
| While investigating | One Bonsai writes and revises experiments, compares answers, changes weights and tests candidates. Files and notes persist across turns. It can use the public research tool to find papers, documentation or workspace dependencies. |
| At submission | Bonsai chooses an exact tested strategy or leaves the weights unchanged. An independent checker measures recovered regressions, retained gains and newly wrong answers, then repeats the check from clean weights. The frozen strategy is also tried on the healthy control. |

The investigator and the target run sequentially. The supported investigator is **Ternary Bonsai 2 27B** in MLX. The target path has been exercised on Llama-style causal language models with floating-point safetensors. The local workflow was developed on an Apple Silicon Mac with 16 GB unified memory. [Investigator checkpoint](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-mlx-2bit)

## Try the workflow locally

Use macOS on Apple Silicon and Python 3.14 for the tested configuration. Run these commands from the checkout. The three environments separate target execution, local investigator inference and Inspect's evaluation dependencies.

```sh
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
python3.14 -m venv .venv-mlx
.venv-mlx/bin/python -m pip install -r requirements-mlx.lock
python3.14 -m venv .venv-inspect
.venv-inspect/bin/python -m pip install -r requirements-inspect.lock
```

**Start with the end-to-end test.** It builds tiny checkpoints locally, feeds scripted actions through the investigator, and exercises real weight editing, grading, submission and independent replay. It needs neither downloaded model weights nor API credentials.

```sh
.venv/bin/python -m pytest -q tests/test_solo.py
```

To run a real investigation, download the pinned Bonsai weights once. The downloader verifies the files and can reuse the existing local copy.

```sh
.venv/bin/python -m quiblet.investigator download data/cache/investigators/bonsai-2-27b-mlx
```

### Prepare and qualify a target

Supply two compatible local Transformers checkpoint directories and a behavior suite. The input paths below are placeholders. Choose the questions, thresholds and generation allowance for the behavior you intend to measure. No real target pair is prequalified in the repository. [Case format and worked test fixture](docs/cases.md)

```sh
.venv/bin/python -m quiblet.causal_case \
  /path/to/original /path/to/fine-tuned /path/to/suite.json data/generated/my-case \
  --case-group my-update --max-new-tokens 128

.venv/bin/python -m quiblet.causal_case qualify data/generated/my-case/update
.venv/bin/python -m quiblet.causal_case qualify data/generated/my-case/healthy
```

Add `--blind-start` during preparation to omit the initial benchmark report. Use a new output directory for a different case or starting condition.

### Check the setup, then launch

```sh
.venv/bin/python -m quiblet --cases-root data/generated/my-case --check

caffeinate -i .venv/bin/python -m quiblet \
  --cases-root data/generated/my-case --output artifacts/my-run
```

The first command renders the actual opening prompt and checks that both tokenizers agree. The second starts the investigation. The default configuration allows up to 24 hours for investigation and two hours for checking. Ctrl-C requests a controlled stop. Follow `artifacts/my-run/run.log` while it works and read `SUMMARY.txt` afterwards. Each run uses a new directory. [Runtime settings](configs/investigator_bonsai_from_scratch.json)

### Compare against conventional repairs

Run the same case with ordinary weight blending. The baseline chooses its blend using public questions, freezes that choice, then compares it with the unchanged update and full rollback on private questions.

```sh
.venv/bin/python -m quiblet.causal_case compare-blends \
  data/generated/my-case/update artifacts/my-blend --reference-fractions 0.25 0.5 0.75
```

## Benchmarks

**Inside Quiblet**, Inspect grades the case's accepted text, numerical or JSON answers. Bonsai sees the opening summary and can read the individual changed answers in `case:development-benchmark.json`. During the investigation it can run `case.benchmark("verify", limit=8, seed=7)` in Python on the current weights. Practice settings can change. Private grading uses the frozen settings.

**For broader evaluations**, run an Inspect catalog task on each checkpoint with the same prompts, settings and scorer. This example measures grade-school math with the two checkpoints served in turn by a local OpenAI-compatible server.

```sh
export LOCAL_BASE_URL=http://127.0.0.1:8080/v1 LOCAL_API_KEY=unused-local
export INSPECT_MLFLOW_ENABLED=false MLFLOW_ENABLE_TELEMETRY=false
.venv-inspect/bin/inspect eval inspect_evals/gsm8k \
  --model openai-api/local/ORIGINAL --log-dir artifacts/inspect/original
.venv-inspect/bin/inspect eval inspect_evals/gsm8k \
  --model openai-api/local/UPDATED --log-dir artifacts/inspect/updated
.venv-inspect/bin/python -m quiblet.benchmark compare \
  artifacts/inspect/original artifacts/inspect/updated --output artifacts/inspect/changes.json
```

Replace the model IDs with those of your server. The final command works offline from saved logs. Its report identifies changed questions and includes the prompts, answers and scores. [Inspect task catalog](https://github.com/UKGovernmentBEIS/inspect_evals)

[Research plan](docs/PROJECT.md) · [Next experiment](docs/next_task.md) · [How Quiblet got here](docs/lessons.md)
