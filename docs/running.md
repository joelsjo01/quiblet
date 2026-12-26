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

## Verify the supervised dataset

The private [v1 dataset](../data/generated/quiblet-sft-v1.json) contains [292 supervised decisions](04-training-research.md#repair-coverage-and-decision-quality). It stays outside Git. Verify a local copy with `.venv/bin/python -B -m tools.sft_dataset`. This checks the entire package against the fingerprint in [the loader](../tools/sft_dataset.py). The original collection folders and model weights are unnecessary for this check.

Use `tools.sft_dataset.load()["items"]` for the optimizer. Keep the sequence order, native token IDs, loss masks and weights unchanged. The other fields identify the investigator, collection settings, cases, demonstrations and audit trail. The original tool histories may include local paths. Review privacy and licenses before sharing.

On the original machine, `.venv/bin/python -B -m tools.sft_dataset --rebuild` reconstructs admission and weighting from six registered collections. It checks the resulting fingerprint and writes only a missing v1 file. Keep original evidence, case bundles, model cache and registered sources for this operation. Neither command starts an optimizer.

## Collect supervised decisions

The [fresh collection](04-training-research.md#rebuilding-the-teaching-set-from-scratch) runs locally on the original machine. It requires the pinned case registries including the additional list-order case, public bundles, independent panels, pilot, model cache and saved query adapter. The collector runs scripted interventions, captures new student histories and independently checks submissions. Earlier teaching runs are unnecessary. No training or API access occurs.

```sh
.venv/bin/python -B -m tools.teaching --name curriculum-3 --check
caffeinate -i .venv/bin/python -Bu -m tools.teaching --name curriculum-3
.venv/bin/python -B -m tools.edit_study status --name curriculum-3
```

Use the status command in another terminal. Keep the registered sources unchanged while collecting. Create `artifacts/edit-study-curriculum-3/PAUSE` for a controlled pause. Once paused, remove only that marker and repeat the same collection command. A new registration needs a fresh output name.

The last investigation is followed by a full audit. Wait for `report.json` in the collection directory. Check `mixture.json` for rejected trajectories, admitted turns, methods, gaps and the digest of `decisions.json`. The latter contains native prompt tokens, labelled responses, masks, weights and evidence identifiers. Keep the registration and original job records for verification. Review the gaps, case and method weights, family and program shortcuts and the distinct successful patches before training. The worker reserves 24 GiB of free space before each job. On macOS, verified byte-identical patches can share disk blocks after execution.

For the December collection, `PYTHONPATH=. .venv/bin/python -B artifacts/teaching-analysis-20261225/coverage.py` checks the completed report against the registration, study and decisions. It shows which methods succeeded on more than one backbone family and which targets with missing answer values contributed repairs. Pass `--first-pair` to verify only the opening comparison after both trials commit. The script reads local analysis files and leaves the collection unchanged.

## Compare supervised adapters

The [edit study](04-training-research.md#learning-to-test-and-submit-a-weight-edit) compares frozen Bonsai, a feed-forward adapter and an equally sized adapter that also trains attention queries. It requires the [original local case registry](models.md#supervised-pilot), model cache, independent panels and measured controls. A fresh clone can use the [tiny case](#train-on-the-tiny-case) instead.

On the collection machine, validate the inputs without starting jobs or inspect the completed December study.

```sh
.venv/bin/python -B -m tools.edit_study check
.venv/bin/python -B -m tools.edit_study status --name 20261224
```

For an authorized training run, choose a new name. The following commands start and inspect a 25-job study with six scripted lessons, a paired fit and 18 unaided investigations. New lessons and all three investigators use the same guided workspace. The [original adapter study](https://github.com/joelsjo01/quiblet/tree/0531e1f44665a809af5ac7e82c7d9bf7c0acc104) used four attempts without disposable inspection.

```sh
.venv/bin/python -B -m tools.edit_study run --name repeat-1
.venv/bin/python -B -m tools.edit_study status --name repeat-1
```

Create `artifacts/edit-study-repeat-1/PAUSE` to request a pause at a safe boundary. After the worker pauses, remove the marker and repeat the same run command. A changed registration requires a new name. The controller checks both saved adapters before reuse. Read `report.json` for the independent outcomes. The query adapter supports supervised inference only.

The [original paired pilot](04-training-research.md#paired-supervised-pilot) requires [its pinned release](https://github.com/joelsjo01/quiblet/tree/2de97ec9d45f5d8ea1a1d7adcee5640715b38f99). Keep the historical registrations and weights intact. The edit study starts from frozen Bonsai and uses the pilot’s case split.

### Guided repair workspace

The [study configuration](../tools/edit_study/design.py) gives Bonsai 32 turns, three active hours and six test attempts. Each tool call uses one turn. The opening shows the public tensor layout. A range such as `model.layers.{0..15}` represents layers 0 through 15. Use the actual parameter names in Python.

| Call | Effect |
| --- | --- |
| `python(code)` | Load a clean updated model. Show a preview and discard edits and files. Read longer logs with `inspect(command=N, stream="stdout", offset=...)`. |
| `test(code)` | Start fresh, execute a complete edit, save changed tensors and measure both public splits. Errors and empty patches count toward the limit. |
| `scores(test=N, split="verify")` | Read a public breakdown. Omit the test number for the baseline. |
| `inspect_test(test=N)` | Read the archived program. Test and command numbers each start at zero. |
| `search(query)` and `recall(id)` | Find prior calls and read their recorded results. The index excludes search and recall calls themselves. |
| `finish(test=N)` or `stop()` | Submit a valid test or end without a submission. Either action needs its own turn. |

The supervisor records a recovery notice on a repeated cycle. If a cycle recurs with the same work state, the session ends without a submission. This is separate from voluntary abstention. The general investigation launcher keeps its persistent file workspace.

### Compare workspaces without training

The [workspace study](04-training-research.md#workspace-comparison-with-the-investigator-held-fixed) requires the saved December query adapter and its fit receipt on the collection machine. The runner compares four tests without disposable inspection, four with inspection and six with inspection. All arms use the current code. [Revision 08ea54f](https://github.com/joelsjo01/quiblet/tree/08ea54f1111b94856036f762e60ec98464e7bd4c) preserves the original workspace-a prompts and supervisor. Use a new name for each comparison. The pause and resume instructions above also apply here. Keep `--workspace` on both check and run.

```sh
.venv/bin/python -B -m tools.edit_study check --workspace
caffeinate -i .venv/bin/python -Bu -m tools.edit_study run --workspace --name workspace-repeat-1
.venv/bin/python -B -m tools.edit_study status --name workspace-repeat-1
```

Read `artifacts/edit-study-workspace-repeat-1/report.json` after completion. It compares paired independent outcomes, preservation failures, public attempts, inspection use and elapsed costs. The original checkpoint stays in its own study directory.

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

With the pinned Bonsai checkpoint installed, run `.venv-mlx/bin/python -B -m tests.test_edit_optimizer` to check reload, gradients and prediction accuracy against native inference on synthetic labels.

Keep sources unchanged during an experiment. Quiblet verifies the code it started with before accepting results. The [formatter exclusions](../pyproject.toml) preserve the exact bytes of historically measured graders, evaluators and example programs. To change one, preserve its registered version and measure the replacement separately.
