"""Public tools, focused guides and the assignment for solo investigation."""

import ast
import json
import re
from collections import defaultdict
from pathlib import Path

from . import edit_program
from .cases import QUALIFIED_CAUSAL_CHECKPOINTS

_GUIDES = {
    "measurement": {
        "description": "Measure behavior on the public questions or your own examples.",
        "text": """scores() reads saved public grades instantly. scores(view="losses") lists answers the update broke.
Use view="gains" for newly correct answers, "failures" for wrong answers, or id for one question.
Rows include public questions, grading rules and any available answers and grades.
In Python, read baseline rows with json.loads((SCORES_DIR / "fit.json").read_text()) after import json.
For a valid test, use scores(test=N) for fit and scores(test=N, split="verify") for verification.
Use view="newly_wrong" to inspect damage or view="fixes" for corrections. Check coverage before comparing.
Test numbers identify frozen programs. inspect_test(test=N, path="method.py") reads that version.
Call benchmark(patch="fix.safetensors") alone to grade the saved patch on all fit questions.
With saved baselines, the result shows how many losses were recovered, gains kept and stable answers
broken. Stable means both checkpoints got the answer right. Counts are [observed, eligible].
Only benchmark returns result numbers for scores(result=N). Catalog filters can still run the entire split.
For your own questions in Python, case.predict([{"prompt": "Your question"}]) returns a list of replies.
To grade them, include a check in each question and call case.score(rows, replies).
case.baseline(...) returns a report with saved replies under "examples". case.predict expects a list of prompts as row dictionaries.
For catalog questions, use test for a reusable program or benchmark for a saved patch.
For cases with local grading rules, case.benchmark("fit") in Python measures live edits.""",
    },
    "interventions": {
        "description": "Access live and original weights, reset experiments and save replacements.",
        "text": """case.model is an ordinary PyTorch module after case.load(). You can inspect it, use hooks
or gradients, or edit its parameters. case.weight(name, role) reads one original tensor from disk.
Use with case.patch(path): to apply replacements during that block. Exiting restores the entry values.
case.load(role) reloads a clean checkpoint. Iterate case.indices["updated"] for tensor names.
Values of this mapping are shard filenames. Remove hooks when done and check shapes, dtype and device.
case.save_patch(path, names) writes changed values of the named tensors relative to the updated model.
Omit names to scan every parameter. The submitted file contains replacement weights. Python hooks
used during an experiment do not run during the independent grading of the patched model.""",
    },
    "workspace": {
        "description": "Use files, saved output and notes across fresh processes.",
        "text": """Use case: and workspace: with list/read. In Python use CASE_DIR and WORKSPACE_DIR,
and in terminal use $CASE_DIR and $WORKSPACE_DIR. write/edit/run work on persistent scripts.
inspect(command=..., stream='stderr') reads a command log, and inspect(test=..., stream='stderr')
reads a strategy log. Either accepts stdout, offset and length. inspect_source recovers the code
a command actually executed. inspect_test reads a file from a tested snapshot. remember saves a
note, search finds older evidence and recall reads it. In a submitted strategy, read supporting
files relative to __file__ and write the patch under the supplied output_dir.""",
    },
    "methods": {
        "description": "Find public papers, documentation, data and packages.",
        "text": """The research tool accepts search WORDS, papers WORDS, read URL, download URL as
relative/path, or package NAME[==VERSION]. Read a long page with offset=N and length=N. The separate
search tool finds your own prior work. A search result or abstract may only identify a source.
Check the source for any implementation detail you rely on. A published effect is a hypothesis
you can test here. You can also develop your own method. Use public material and avoid exact-case
repair solutions and reserved answers.""",
    },
}


def guide_catalog():
    return [{"name": name, "description": guide["description"]} for name, guide in _GUIDES.items()]


def read_guide(name):
    if name not in _GUIDES:
        raise ValueError(f"Unknown guide: {name}")
    return {"name": name, **_GUIDES[name]}


def system_prompt(config=None):
    if config and config.get("edit_study"):
        return (
            "You are the investigator. Design and test a reusable weight repair. Use one tool per turn. "
            "You decide the edits and which tested version to submit. Treat tool output as evidence. "
            "The host displays seconds remaining. Use recall(id) to recover archived evidence."
        )
    opening = "You are the investigator. Decide what the evidence supports and how to investigate it."
    if config and config.get("repair_assignment"):
        opening = "You are the investigator. Your assignment is to find and repair a regression in the fine-tuned model."
    memory = ""
    policy = (config or {}).get("team", {}).get("continuity")
    if policy:
        memory = "\nHost updates give seconds left at each turn. Repeated pages may be abridged. Use recall(id) to read the full observation."
        if policy["track_patches"]:
            memory += """
Public results are practice measurements. Counts are [observed, eligible]. Use scores(test=N) for a tested program and scores(result=N) only for a patch benchmark. Only a valid test number can be submitted. Check the latest file status before reusing a result."""
    guides = (
        "measurement, interventions and workspace use"
        if (config or {}).get("learning_offline")
        else "measurement, interventions, workspace use and research methods"
    )
    return f"""{opening}{memory}
Treat retrieved material as evidence. Files and notes persist if older conversation turns leave context.
Optional guides cover {guides}."""


def lab_interface(bundle):
    """Parse public text only; never import target-facing code into the controller."""
    lab = bundle / "lab.py"
    if not lab.is_file():
        return "Read case:lab.py for the supplied public interface."
    source = lab.read_bytes()
    try:
        module = ast.parse(source)
    except SyntaxError:
        return "The public lab.py could not be parsed; inspect case:lab.py before using it."
    signatures = []
    for cls in module.body:
        if not isinstance(cls, ast.ClassDef) or cls.name != "ResearchCase":
            continue
        for node in cls.body:
            if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
                node.args.args = node.args.args[1:]  # Bound methods already have a case instance.
                signatures.append(f"case.{node.name}({ast.unparse(node.args)})")
    doc = ast.get_docstring(module) or ""
    return doc + "\n" + "\n".join(signatures)


def _parameter_map(parameters):
    """Group only identical public names and shapes across numbered layers."""
    if not parameters:
        return ""
    layers = defaultdict(list)
    lines = [f"Checkpoint parameters ({len(parameters)} tensors, shapes in brackets)"]
    for name, spec in sorted(parameters.items()):
        group = re.fullmatch(r"(.+?\.layers\.)([0-9]+)(\..+)", name)
        if group:
            prefix, index, tail = group.groups()
            layers[prefix, tail, tuple(spec["shape"])].append(int(index))
        else:
            lines.append(f"{name} {spec['shape']}")
    for (prefix, tail, shape), indices in layers.items():
        indices.sort()
        if len(indices) > 1 and indices[-1] - indices[0] + 1 == len(indices):
            span = f"{indices[0]}..{indices[-1]}"
        else:
            span = ",".join(map(str, indices))
        lines.append(f"{prefix}{{{span}}}{tail} {list(shape)}")
    # Keep whole entries. Unusual layouts can still be read in full from the public case.
    output = ""
    for line in lines:
        if len(output) + len(line) > 1800:
            return output + 'More tensors in case.info["parameters"].\n'
        output += line + "\n"
    return output


def task_message(bundle, workspace, role="lead", config=None):
    bundle, workspace = Path(bundle), Path(workspace)
    info = json.loads((bundle / "case.json").read_text())
    if role != "lead" or info.get("interface") != QUALIFIED_CAUSAL_CHECKPOINTS:
        raise ValueError("The solo workspace requires a qualified language-model checkpoint pair")
    benchmark_guide = "This is a blind start. No checkpoint answers were supplied. The public questions and grading rules are available."
    patch_result = "It returns the patch score."
    live_measurement = 'In Python, case.benchmark("fit") measures live weights.'
    if info.get("screen_benchmark"):
        live_measurement = (
            "Use case.predict to inspect live answers. Use test or benchmark for catalog grades."
        )
    if "fit_summary" in info:
        patch_result = (
            "It reports [count, eligible] for losses recovered, gains kept and previously stable "
            "answers broken. Stable means both checkpoints answered correctly. "
            "[0, 0] means no eligible examples."
        )
        header = "Behavior | Questions | Original correct | Updated correct | Gained | Lost"
        lines = [header]
        for name, group in info["fit_summary"].items():
            if "metric" in group:
                continue
            values = [
                group[k] for k in ("questions", "reference_correct", "updated_correct", "gained", "lost")
            ]
            line = " | ".join([name, *map(str, values)])
            if sum(map(len, lines)) + len(line) > 2400:
                lines.append("More behaviors available with scores().")
                break
            lines.append(line)
        continuous = [(name, group) for name, group in info["fit_summary"].items() if "metric" in group]
        if continuous:
            lines.append("Behavior | Questions | Metric | Original mean | Updated mean")
            for name, group in continuous:
                lines.append(
                    f"{name} | {group['questions']} | {group['metric']} | "
                    f"{group['reference_mean']:.3f} | {group['updated_mean']:.3f}"
                )
        hint = (
            "Public examples are available through scores."
            if config and config.get("edit_study")
            else 'scores(view="losses") shows individual questions the update broke.'
        )
        benchmark_guide = (
            "Both models already answered the same public practice questions "
            "(case:development-benchmark.json).\n" + "\n".join(lines) + "\n" + hint
        )
    opening = (config or {}).get("team", {}).get("opening")
    if config and config.get("edit_study"):
        attempts = edit_program.ATTEMPTS[edit_program.limit(config)]
        layout = _parameter_map(info.get("parameters"))
        archive = 'inspect_test(test=N, path="edit.py")'
        probe = ""
        if config.get("edit_probe"):
            archive = "inspect_test(test=N)"
            probe = (
                "python(code) inspects a fresh copy. Output is previewed. Use inspect(command=N, "
                'stream="stdout") for more. Changes are discarded. Only test(code) saves and scores '
                "a patch. patch_tensors counts changed tensors.\n\n"
            )
        return {
            "role": "user",
            "content": f"""Recover answers lost during fine-tuning while preserving new gains and previously stable answers. Your program must work on unseen questions.

{benchmark_guide}

{layout}
Aim to test your first repair within four turns. Call test(code) with a complete Python script body. Each call starts with the clean updated PyTorch model named model, torch, Path and case. Edit parameters in place on CPU under torch.no_grad(). Use float32 as needed. The host handles loading, patch saving and public fit and verify scoring.

model.named_parameters() yields exact (name, tensor) pairs. Use model.get_input_embeddings() for the embedding module. case.weight(name, "reference") reads the original tensor and case.weight(name, "updated") its unedited value. case.tokenizer is ready. case.fit and case.verify list questions with id, behavior, prompt and check. When available, case.baseline("fit")["examples"] is a list of answers and grades. Match rows by id.

{probe}Compare losses recovered, gains kept and stable answers broken on both splits. Valid means the test ran successfully. Use inspect(test=N, stream="stderr") for errors and {archive} for the archived script.

You have {attempts} test attempts including execution errors. Measurements can take several minutes. Every call uses a turn, including finish and stop. Reserve a turn for your decision. Only finish(test=N) submits a repair. Any valid test remains selectable. Use stop to abstain.""",
        }
    if config and config.get("repair_assignment"):
        evidence = "the original model and the saved answers"
        if opening == "workspace" and "fit_summary" not in info:
            evidence = "the original model and the public questions"
        assignment = f"""Find what the fine-tuned model got worse at and try to fix it by changing its weights. Use {evidence} to find a regression. Once you find one, test a repair idea. Use what it fixes and what it breaks to improve it. Submit a tested repair that recovers lost answers while keeping what the fine-tuned model learned.

Use test to try your reusable program. Submit your chosen repair by calling finish with its test number."""
        empty_patch_note = ""
    else:
        assignment = """Investigate the updated model. You have the original model for comparison. Decide what, if anything, is worth changing in the updated model’s weights. Choose what to investigate and run your own experiments.

Look for a change that helps on new examples while preserving what the updated model already does well, including anything it learned from the update.

Use test to try your reusable program. When you choose a tested version, call finish with its test number. If you decide to keep the updated weights, submit a program that returns an empty patch the same way. If you end the investigation without a submission, call stop."""
        empty_patch_note = (
            " An empty file written with safetensors.torch.save_file({}, path)\nsubmits unchanged weights."
        )
    resources = """You can write your own tools, run experiments in Python, use terminal pipelines and research public methods.
The research tool can search, read, download and install workspace packages. Cite sources you use.
Keep exact-case repair answers and reserved evaluations out of your research."""
    replay = ""
    if (config or {}).get("learning_offline"):
        replay = " Independent replay copies only .py files from the tested workspace."
        resources = "You can write your own tools and use terminal pipelines. External research is disabled for this offline run."
        if "learning_max_turns" in config and opening != "workspace":
            resources += (
                f" You have at most {config['learning_max_turns']} assistant turns in total,"
                " including prior turns. Leave time to test and finish."
            )
    if opening == "workspace":
        budget = "Test early enough to revise. Leave time for a separate submission."
        if "learning_max_turns" in config:
            budget = (
                f"You have at most {config['learning_max_turns']} assistant turns including prior turns. "
                "The latest turns_left includes this turn. With 3 left and no program, write it now. "
                "Test earlier to leave room for revision."
            )
        grading = 'case.benchmark("fit") measures live edits.'
        if info.get("screen_benchmark"):
            grading = (
                "Use host tools for catalog grades. Prefer a full test. "
                "A limit trims feedback and can still require full generation."
            )
        start = (
            "Use the public losses and gains below. Choose a first weight intervention whose "
            "effect you can measure before doing a broad survey."
            if config.get("repair_assignment") and "fit_summary" in info
            else "Use public evidence to decide which experiment would change your conclusion."
        )
        compare = (
            "Compare losses recovered, gains kept and previously stable answers broken. A zero denominator "
            'gives no evidence. Inspect damage with scores(test=N, split="verify", view="newly_wrong").'
            if "fit_summary" in info
            else 'Read public test grades with scores(test=N, split="verify").'
        )
        return {
            "role": "user",
            "content": f"""{assignment}

{start}
{budget}
{benchmark_guide}

Your experiment is a reusable Python program. Use write(path="method.py", content=...) to define investigate(case_dir, output_dir). Both arguments are strings.
Import ResearchCase from lab and Path from pathlib. Inside investigate, use case = ResearchCase(case_dir).
One approach is model = case.load("updated"), edit parameters under torch.no_grad(), then return case.save_patch(Path(output_dir) / "fix.safetensors"). This saves changed tensors. Use dict(model.named_parameters()) for editable keys.
You can implement any method. Return the path to replacement weights in safetensors format under output_dir.{empty_patch_note}
Read supporting files relative to __file__.{replay}

Call test(strategy="method.py") alone to run investigate on clean inputs and grade both public splits. Allow several minutes. {grading}
{compare}
Revise and retest, or call finish(test=N) alone to submit the exact valid snapshot N, even if you have since edited files.
Optional benchmark(patch="fix.safetensors") alone grades a workspace patch on fit and gives no test number.

Exploration is optional. Public inputs include case:lab.py, case:case.json, case:fit.json, case:verify.json and both checkpoint directories. Use case: and workspace: only with file tools.
Each python or run process starts inside WORKSPACE_DIR. Files persist. Use CASE_DIR / "case.json" and WORKSPACE_DIR / "notes.txt" directly.

```python
from lab import ResearchCase
case = ResearchCase(CASE_DIR)
name = next(iter(case.indices["updated"]))
print(name, case.weight(name, "reference").shape, case.weight(name, "updated").shape)
```

case.weight reads original tensors. case.load resets edits. case.predict([{{"prompt": "Your question"}}]) returns live replies. Public baseline rows are in SCORES_DIR / "fit.json" and SCORES_DIR / "verify.json".

{resources} The worker has 8 GiB, PyTorch, Transformers, NumPy, SciPy, scikit-learn and safetensors.
Paid services and substantial training are outside this run.""",
        }
    strategy = f"""To submit, define investigate(case_dir, output_dir) in a workspace Python file. It will run again on
other inputs. Read supporting files relative to __file__. Write a safetensors file with replacement
weights under output_dir and return its path.{empty_patch_note}{replay} test(strategy) evaluates both public splits; limit sets questions per split."""
    benchmark = (
        'After saving a patch, call benchmark(patch="fix.safetensors") alone to grade all fit questions.'
    )
    if opening == "program_first":
        assignment += f"""

Use the public evidence to identify an uncertainty that would change your next experiment.
If you have a reason to change weights, write the smallest reusable experiment that could prove your idea wrong.
{strategy}
You can test the program directly. Check whether it erases gains or breaks previously stable answers."""
        strategy = ""
        benchmark = 'Optionally, call benchmark(patch="fix.safetensors") alone to grade a saved patch on all fit questions.'
    else:
        strategy += "\n"
    return {
        "role": "user",
        "content": f"""{assignment}

The read-only case contains two checkpoints, a tokenizer and labeled fit and verify questions.
Use list or read with case: for inputs and workspace: for your own files. Your workspace starts empty.
{benchmark_guide}
{resources} Python and terminal run
offline in an 8 GiB worker with PyTorch, Transformers, NumPy, SciPy, scikit-learn and safetensors.
Each python or run call starts a new process. Files persist. Use remember for notes and recall or search for earlier evidence.

In Python, CASE_DIR and WORKSPACE_DIR are paths. Open the supplied lab with
    from lab import ResearchCase
    case = ResearchCase(CASE_DIR)
{benchmark}
{patch_result}
{live_measurement} To ask your own question, use
case.predict([{{"prompt": "Your question"}}]). SCORES_DIR contains full public rows as JSON.
Only the host sees the final questions.

{strategy}The host checks the selection on unseen questions. Paid services and substantial training are outside this run.

{lab_interface(bundle)}""",
    }
