# Running Quiblet locally

Start with the [two Python environments and scripted repair](../README.md#try-a-repair). Run commands from the repository root on Apple Silicon. Use a fresh directory for each experiment. Reuse an output directory only to resume the same run with the same code and inputs.

## Compare three baselines

The [tiny constructed case](../tests/learning_fixture.py) makes the original and updated models equally accurate. Both score 48/72, but they disagree on which answers are right. The first command builds the checkpoints and a study. The second compares them with an equal blend.

```sh
PYTHONPATH=. .venv/bin/python tests/learning_fixture.py artifacts/readme-case
.venv/bin/python -m quiblet.learning.comparison \
  artifacts/readme-case/registry.json fixture artifacts/readme-controls --fractions 0.5
```

Look under `results` → each method → `families` in `artifacts/readme-controls/controls.json`. The last row comes from the separate [scripted test](../tests/test_learning_assessment.py).

| Method | Recovered | Retained | Damaged |
| --- | ---: | ---: | ---: |
| Keep the update | 0/24 | 24/24 | 0/24 |
| Roll back every weight | 24/24 | 0/24 | 0/24 |
| Equal blend | 0/24 | 0/24 | 0/24 |
| Restore one output column | 24/24 | 24/24 | 0/24 |

The fixture deliberately stores the affected behaviors in different columns. This strategy works because we know how we constructed the model.

```python
from pathlib import Path
from lab import ResearchCase
from safetensors.torch import save_file

def investigate(case_dir, output_dir):
    case = ResearchCase(Path(case_dir))
    name = "lm_head.weight"
    head = case.weight(name, "updated").clone()
    head[:, 1] = case.weight(name, "reference")[:, 1]
    save_file({name: head}, Path(output_dir) / "patch.safetensors")
```

The worker provides `lab`, the public case and a fresh output directory. In a real investigation the program must discover what to change from public evidence. See [the case interface](cases.md#public-benchmark-and-repair-checks) for the available measurements.

## Install Bonsai

The host runs the investigation, PyTorch experiments and study controller. Inspect grades in a separate environment. MLX runs the investigator, the adapter optimizer and the fast checkpoint screen. The default [configuration](../configs/investigator_bonsai_from_scratch.json) pins the model revision and limits.

```sh
python3.14 -m venv .venv-mlx
.venv-mlx/bin/python -m pip install -r requirements-mlx.lock
.venv/bin/python -m quiblet.investigator download
```

The download command verifies the checkpoint under `data/cache/investigators/bonsai-2.5-27b-mlx`. A custom configuration must set `team.rebuild_prompt_tokens` below `team.max_prompt_tokens`, with both below `device_context_tokens`. The defaults are 10,000, 15,360 and 65,536 tokens respectively. Full scripts and outputs remain on disk when the live prompt shrinks.

## Train on the tiny case

Use the study created by [the baseline example](#compare-three-baselines). Check the plan first. The check performs no training.

```sh
.venv/bin/python -m quiblet.learning check artifacts/readme-case/study.json
```

To run the scripted teacher and fit a local adapter, use the commands below. This starts real computation on Bonsai. No hosted teacher is needed.

```sh
.venv/bin/python -m quiblet.learning run artifacts/readme-case/study.json artifacts/readme-study
.venv/bin/python -m quiblet.learning status artifacts/readme-study
```

Read `artifacts/readme-study/jobs/fit/update/checkpoint.json` for the adapter, optimizer, label counts and memory use. Run `status` from another terminal during a study. To request a pause, create `artifacts/readme-study/PAUSE`. Once paused, remove the marker and repeat the same `run` command.

For a bounded two-attempt RL trial, add `--pair` when creating the fixture and choose new directories throughout. This calibration permits a single informative case. Equal rewards skip the update. The [study guide](04-training-research.md#operating-the-local-study) describes real training registries, matched attempts, reference policies and supervised controls.

### The twelve-case pilot

The [paired study](04-training-research.md#paired-supervised-pilot) depends on the original local collections, teaching sessions, pinned source snapshot, model cache and reviewed worker inputs. A fresh clone includes the code and [case descriptions](models.md), while these large artifacts stay on the collection machine.

On that machine, `.venv/bin/python -m tools.paired_sft check` reconstructs the examples and validates the job queue without training. The separate `run` action starts or resumes the full comparison. Keep original artifacts immutable. A changed execution release needs its own review before reusing those inputs.

## Prepare a target

Use compatible local checkpoints and a [behavior suite](cases.md). Choose task families and thresholds before inspecting results. Substitute your three paths in the first command. The preparation step measures the original and updated checkpoints on public `fit` and `verify` questions. Use `--blind-start` to omit the opening scores.

```sh
.venv/bin/python -m quiblet.causal_case \
  /path/to/original /path/to/updated /path/to/suite.json data/generated/my-case \
  --case-group my-update --max-new-tokens 128
.venv/bin/python -m quiblet.causal_case qualify data/generated/my-case/update
.venv/bin/python -m quiblet.causal_case qualify data/generated/my-case/healthy
.venv/bin/python -m quiblet --cases-root data/generated/my-case --check
```

Qualification uses separate questions. If both cases qualify, compare conventional choices first. This command chooses among the endpoints and blends on public data, then checks the frozen choice privately.

```sh
.venv/bin/python -m quiblet.causal_case compare-blends \
  data/generated/my-case/update artifacts/my-blend --reference-fractions 0.25 0.5 0.75
```

To launch a standalone investigation after the setup check passes, run the following command. The default budget allows 24 hours for investigation and two hours for checking.

```sh
caffeinate -i .venv/bin/python -m quiblet \
  --cases-root data/generated/my-case --output artifacts/my-run
```

Follow `artifacts/my-run/run.log` and read `artifacts/my-run/SUMMARY.txt` at completion. Ctrl-C requests a controlled stop. Standalone investigations can use public research tools. Learning disables investigator web tools. A [hosted teacher](04-training-research.md#optional-hosted-teacher) is a separate, optional source of supervision.

## Screen a checkpoint pair

For a broad exploratory comparison, supply a trusted local [task catalog](target-runs.md#the-general-benchmark) with its grader programs, a profile and two verified local model directories. A fresh public catalog needs `"discovery": true`. Keep the output store outside the investigator workspace.

```sh
.venv-mlx/bin/python -m quiblet screen /path/to/catalog artifacts/screen \
  --original /path/to/original --updated /path/to/updated
```

The screen evaluates every development question with the same task rules for both checkpoints. Rerun the same command after an interruption to reuse completed groups. Read `report.json` under the printed output directory. A screen can reveal a possible regression. A training case needs independent qualification on disjoint questions.

To investigate the published case, use the printed `cases` path. This can run for a full day.

```sh
caffeinate -i .venv/bin/python -m quiblet.screen_run \
  /path/to/cases artifacts/investigation --repair-assignment
```

To study the workspace itself, follow the [frozen investigator comparisons](harness-experiments.md#operating-a-comparison). A public replay establishes that the program reproduced its patch. It still needs an independent check to establish a repair.

## Development checks

Install all three environments for the full suite. Tests using the optional Banking77 data or Bonsai tokenizer may skip without those caches. Run native worker tests directly on macOS. An enclosing sandbox can block worker isolation.

```sh
python3.14 -m venv .venv-quality
.venv-quality/bin/python -m pip install ruff==0.14.10
.venv-quality/bin/ruff check .
.venv-quality/bin/ruff format --check .
.venv/bin/python -m pytest -q -rs
```

Keep sources unchanged during an experiment. Quiblet verifies the code it started with before accepting results. The [formatter exclusions](../pyproject.toml) preserve the exact bytes of historically measured graders, evaluators and example programs. To change one, preserve its registered version and measure the replacement separately.
