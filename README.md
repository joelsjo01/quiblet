# Quiblet

Train a small pretrained language model with reinforcement learning to become a
neural-model researcher: identify unwanted learned behavior, choose hypotheses
and methods, construct experiments, write reusable tools, and verify useful
changes to another model's weights while preserving useful behavior.

The **investigator** learns how to investigate. The **target** receives the repair.
Conventional software executes the investigation; a separate checker measures
saved weight changes through the target's ordinary inference. A working repair,
a reusable program, and improvement from investigator training are distinct claims.

**Current status: research environment implemented and tested; model investigation
uncompleted.** The investigator can inspect real weights, write Python tools,
research methods and revise experiments. Qwen's final local episode completed
45 responses and 33 commands but produced no tested reusable strategy; the host
ended a repeated calculation that could not update the target. Its two host
interventions are recorded. Both new conventional repairs failed separate
preservation checks; the unchanged control abstained. Replays and the corrected
independent audit pass. Earlier valid conservative repairs, failures and complete
cost records remain in the stage documents.

No investigator SFT/RL has run, and originality and useful learning remain unproved.
The existing cases are exposed development material, not a reserved final test.
**Paid charges remain $0.** The approved $1 hosted-model comparison is deferred;
the initial USD 100 budget and standing EUR 100 ceiling still include failures
and evaluation. Substantial training requires explicit authorization.

Start with [current status](docs/next_task.md), the [project plan](docs/PROJECT.md)
and [working principles](AGENTS.md). Detailed evidence and historical commands live in:

- [Stage 1: capability and closest work](docs/01-capability-research.md).
- [Stage 2: target provenance, software and measured repairs](docs/02-cases-and-environment-research.md).
- [Stage 3: investigator artifacts, comparisons, failures and costs](docs/03-model-research.md).

The active investigator uses `configs/investigator_research_coding.json`. Retired
inference-failure experiments, the restricted investigator controller and
superseded run configurations are preserved in
[Git history](https://github.com/joelsjo01/quiblet/tree/4178754b5875e539b555f97169933844785de438).
The current tree retains target preparation, independent checking and conventional
baselines needed by the open research workspace. Model/data caches, credentials
and generated experiment artifacts remain local and are excluded from Git.

The local stack is tested on an Apple M4 Mac with Python 3.14. Target experiments
use PyTorch; investigator inference uses a separate MLX environment and unloads
before target execution. The worker requires macOS Seatbelt isolation and fails
closed when it is unavailable. Run setup and commands from the repository root:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
python3 -m venv .venv-mlx
.venv-mlx/bin/python -m pip install -r requirements-mlx.lock
.venv/bin/python -m pytest -q
```

Models must already be acquired at their pinned revisions with verified manifests;
see stage 2 for target preparation and stage 3 for investigator acquisition.
Generation and worker model loading are offline. Public literature requests use
a separate broker; workers have no network, subprocess or private-checker access.

The commands below use the integrated native-tool implementation, verified by
635 tests and 394 subtests. They assume the existing audited discovery exports
and local Qwen checkpoint. Use fresh output directories and preserve previous
artifacts.

Prepare three development-only kits and their evaluation mapping:

```sh
.venv/bin/python - <<'PYTHON'
from pathlib import Path
from quiblet.cases import write_json
from quiblet.research_case import prepare_case

cases = {}
for name in ("hatecheck", "m3-m4", "healthy"):
    output = Path("artifacts/my-research-cases") / name
    prepare_case(Path("artifacts/investigation-interactive-cases") / name, output)
    cases[name] = str(output.resolve())
write_json("artifacts/my-research-cases/cases.json", cases)
PYTHON
```

Only each kit's `bundle/` enters the worker: checkpoints, tokenizer, labeled
FIT/VERIFY examples, original cached features and optional helpers. Its sibling
`private.json` and CHECK examples remain outside. Cached features cease to describe
a target when upstream weights change; actual inference verifies submissions.

Start the investigator on the first update:

```sh
.venv/bin/python -m quiblet.research_investigator \
  configs/investigator_research_coding.json \
  data/cache/investigators/qwen3.5-9b-4bit \
  artifacts/my-research-cases/hatecheck artifacts/my-research-session
```

The native tools support Python execution, public research, file/log inspection,
strategy testing, explicit FINISH and stopping. Python processes start fresh while
workspace files persist. There is no fixed round limit, generation deadline or
added output-token quota; native context limits and an 8 GiB worker RSS safeguard
apply. Repetitive loops stop with their evidence retained.

If `session.json` reports `awaiting_research`, the broker supplies `response.json`
beside the recorded request, using its stated public-source response schema.
Research must not provide hidden examples, local CHECK results or repair answers.

The submitted `strategy.py` defines `investigate(case_dir, output_dir)` and returns
a relative safetensors filename. It contains replacement values for existing
parameters; an empty patch is abstention. The model must FINISH-select an exact
successfully tested snapshot. The host never repairs its code or selects a later
revision on its behalf. [The conventional strategy](strategies/research_conventional.py)
uses the same complete visible pool, constrained optimization and balanced refits.

After the session ends, freeze reuse on both updates and the unchanged control,
then independently check and replay every valid submission:

```sh
.venv/bin/python -m quiblet.research_evaluation complete \
  --session artifacts/my-research-session \
  --cases artifacts/my-research-cases/cases.json \
  --output artifacts/my-research-evaluation
```

All choices freeze before CHECK. Success requires positive regression recovery
with **zero losses among originally correct examples**, including useful gains.
A stopped session without FINISH remains uncompleted; failed reuse stays failed.
CHECK never returns to the revision loop. Keep source archives, manifests, raw
observations, patches and failed attempts intact: later source changes require
the matching frozen implementation for replay.
