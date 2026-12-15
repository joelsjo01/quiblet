"""ResearchCase exposes the tokenizer, fit and verify questions, and ordinary PyTorch weights.
case.load() loads the updated model into case.model. Each load replaces the previous
model and its edits. case.weight(name, role) reads one tensor directly from disk.
"""

from contextlib import contextmanager, ExitStack
import gc
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import random
import sys
import tempfile

from safetensors import safe_open
from safetensors.torch import save_file
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig


if __package__ == "quiblet":
    from .causal_answers import correct
else:
    from causal_answers import correct


CHAT_TEMPLATE_DATE = "26 Jul 2024"  # The Llama template's fallback, also used by BFCL.


class ResearchCase:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.info = json.loads((self.directory / "case.json").read_text())
        self.fit = json.loads((self.directory / "fit.json").read_text())
        self.verify = json.loads((self.directory / "verify.json").read_text())
        self.tokenizer = AutoTokenizer.from_pretrained(self.directory / "updated", local_files_only=True)
        self.tokenizer.padding_side = "left"
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model, self.role = None, None
        self.indices = {}
        torch.set_num_threads(4)
        for role in ("reference", "updated"):
            path = self.directory / role / "model.safetensors.index.json"
            self.indices[role] = json.loads(path.read_text())["weight_map"]

    def load(self, role="updated"):
        """Load a clean model, discarding edits and caches from the previous load."""
        if role not in self.indices:
            raise ValueError("Expected reference or updated")
        self.model = None
        self.role = None
        gc.collect()
        self.model = AutoModelForCausalLM.from_pretrained(
            self.directory / role, local_files_only=True, dtype=torch.float16,
            attn_implementation="sdpa",
        ).eval()
        if stop_ids := self.info["execution"].get("eos_token_ids"):
            # Transformers fills unset generation settings from the model.
            # Use one configuration for all checkpoints in a qualified case.
            self.model.generation_config = GenerationConfig(
                do_sample=False, num_beams=1, use_cache=True, eos_token_id=stop_ids,
                pad_token_id=self.tokenizer.pad_token_id)
        self.role = role
        return self.model

    def weight(self, name, role="updated"):
        """Get a single original weight tensor in execution precision."""
        path = self.directory / role / self.indices[role][name]
        with safe_open(path, framework="pt", device="cpu") as handle:
            return handle.get_tensor(name).to(torch.float16)

    def predict(self, rows, *, max_new_tokens=None):
        """Generate responses in row order with the shared chat template."""
        if max_new_tokens is None:
            max_new_tokens = self.info["execution"]["max_new_tokens"]
        if type(max_new_tokens) is not int or max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be a positive integer")
        if self.model is None:
            self.load()
        outputs = []
        batch_size = self.info["execution"]["batch_size"]
        with torch.inference_mode():
            for start in range(0, len(rows), batch_size):
                batch = rows[start:start + batch_size]
                prompts = [self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": row["prompt"]}],
                    tools=row.get("tools"), tokenize=False, add_generation_prompt=True,
                    date_string=self.info["execution"].get("chat_template_date", CHAT_TEMPLATE_DATE),
                ) for row in batch]
                tokens = self.tokenizer(prompts, add_special_tokens=False, padding=True, return_tensors="pt")
                generated = self.model.generate(
                    **tokens, do_sample=False, use_cache=True, max_new_tokens=max_new_tokens,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
                outputs.extend(self.tokenizer.batch_decode(
                    generated[:, tokens["input_ids"].shape[1]:], skip_special_tokens=True,
                ))
        return outputs

    def score(self, rows, outputs):
        """Return one correctness flag per row."""
        if any(row["check"]["kind"] == "screen" for row in rows):
            raise ValueError("Catalog questions use the host graders. Save your weights and call the benchmark tool, or use your own questions and grading rules with case.score.")
        return [correct(row["check"], answer) for row, answer in zip(rows, outputs, strict=True)]

    def _selection(self, split, behavior, limit, seed, ids, *, frozen=False):
        if split not in ("fit", "verify"):
            raise ValueError("Public benchmark splits are fit and verify")
        if type(seed) is not int:
            raise ValueError("seed must be an integer for reproducible question selection")
        if limit is not None and (type(limit) is not int or limit <= 0):
            raise ValueError("limit must be a positive question count")
        # A saved patch and the baselines refer to the original public questions.
        rows = (json.loads((self.directory / f"{split}.json").read_bytes()) if frozen
                else self.fit if split == "fit" else self.verify)
        indexed = {row["id"]: i for i, row in enumerate(rows)}
        if ids is not None:
            if (not isinstance(ids, (list, tuple)) or not ids or not all(isinstance(k, str) for k in ids)
                    or len(set(ids)) != len(ids) or not set(ids) <= indexed.keys()):
                raise ValueError("ids must contain unique question IDs from this public split")
            if limit is not None or behavior is not None:
                raise ValueError("Use ids alone or select questions with behavior and limit")
            return rows, [indexed[k] for k in ids]
        size = self.info["execution"]["batch_size"]
        starts = list(range(0, len(rows), size))
        if limit is not None:
            # Randomize whole generation batches first. Expanding a check keeps the
            # same examples and generally only incurs work for newly added examples.
            random.Random(seed).shuffle(starts)
        indices = [i for start in starts for i in range(start, min(start + size, len(rows)))
                   if behavior is None or rows[i]["behavior"] == behavior]
        if behavior is not None and not indices:
            raise ValueError(f"No public {split} questions for behavior {behavior!r}")
        return rows, sorted(indices[:limit])

    def _baseline_examples(self, split, rows):
        path = self.directory / "development-benchmark.json"
        if not path.exists():
            return None
        report = json.loads(path.read_bytes())
        saved = report.get("answers", {}).get(split)
        if saved is None:
            return None
        examples = []
        for row in rows:
            result = {"id": row["id"], "behavior": row["behavior"]}
            for role in ("reference", "updated"):
                answer = saved[role][row["id"]]
                result[role + "_answer"] = answer
                if self.info.get("screen_benchmark"):
                    grade = report["grades"][split][role][row["id"]]
                    if "correct" in grade:
                        result[role + "_correct"] = grade["correct"]
                    else:
                        result[role + "_score"] = grade["score"]
                        result["metric"] = grade["metric"]
                else:
                    result[role + "_correct"] = correct(row["check"], answer)
            examples.append(result)
        return examples

    def baseline(self, split="fit", *, behavior=None, limit=None, seed=0, ids=None):
        """Read both checkpoints' saved public answers. No model inference."""
        rows, indices = self._selection(split, behavior, limit, seed, ids, frozen=True)
        examples = self._baseline_examples(split, [rows[i] for i in indices])
        if examples is None:
            raise ValueError("Public baseline answers were not prepared for this case and split")
        binary = [row for row in examples if "updated_correct" in row]
        result = {"split": split, "questions": len(examples), "examples": examples}
        if binary:
            result["correct"] = {role: sum(row[role + "_correct"] for row in binary) for role in ("reference", "updated")}
        if len(binary) != len(examples):
            result["binary_questions"] = len(binary)
            result["means"] = {}
            for metric in sorted({row["metric"] for row in examples if "metric" in row}):
                rows = [row for row in examples if row.get("metric") == metric]
                result["means"][metric] = {role: sum(row[role + "_score"] for row in rows) / len(rows)
                                           for role in ("reference", "updated")}
        return result

    def _saved_patch_answers(self, path, split, rows, indices, tokens):
        path = Path(path).resolve()
        def signature(stat):
            return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns
        with path.open("rb") as data:
            initial = signature(os.fstat(data.fileno()))
            patch_hash = hashlib.file_digest(data, "sha256").hexdigest()
        def unchanged():
            if signature(path.stat()) != initial:
                raise ValueError("The patch file changed during measurement")
        unchanged()
        runtime = [sys.version, platform.system(), platform.release(), platform.machine(),
                   torch.__version__, version("transformers"), version("tokenizers"), version("safetensors"),
                   torch.__config__.show(), torch.backends.mkldnn.enabled,
                   torch.get_float32_matmul_precision(), torch.are_deterministic_algorithms_enabled()]
        case_hash = hashlib.sha256((self.directory / "case.json").read_bytes()).hexdigest()
        code_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        namespace = hashlib.sha256(json.dumps([case_hash, code_hash, runtime, patch_hash, split, tokens]).encode()).hexdigest()
        workspace = Path(getattr(sys.modules["__main__"], "WORKSPACE_DIR", os.environ.get("WORKSPACE_DIR", ".")))
        directory = workspace / ".quiblet-benchmark" / namespace
        directory.mkdir(parents=True, exist_ok=True)
        fresh = None
        size = self.info["execution"]["batch_size"]
        generated = 0
        answers = {}
        with ExitStack() as stack:
            for start in sorted({i // size * size for i in indices}):
                batch = rows[start:start + size]
                # Always use the batch companions, padding and order of the full run.
                key = hashlib.sha256(json.dumps(batch, ensure_ascii=False).encode()).hexdigest()
                cache_file = directory / f"{key}.json"
                if cache_file.exists():
                    record = json.loads(cache_file.read_bytes())
                    values = record["answers"]
                    if (record["key"] != key or not isinstance(values, list) or len(values) != len(batch)
                            or not all(isinstance(v, str) for v in values)
                            or hashlib.sha256(json.dumps(values).encode()).hexdigest() != record["sha256"]):
                        raise ValueError(f"Invalid public answer cache: {cache_file}")
                else:
                    if fresh is None:
                        fresh = ResearchCase(self.directory)
                        fresh.load("updated")
                        stack.enter_context(fresh.patch(path))
                    values = fresh.predict(batch, max_new_tokens=tokens)
                    unchanged()
                    record = {"key": key, "answers": values, "sha256": hashlib.sha256(json.dumps(values).encode()).hexdigest()}
                    with tempfile.NamedTemporaryFile(mode="w", dir=directory, delete=False) as writer:
                        temporary = Path(writer.name)
                        try:
                            json.dump(record, writer)
                            writer.flush()
                            os.replace(temporary, cache_file)
                        finally:
                            temporary.unlink(missing_ok=True)
                    generated += len(batch)
                answers.update(zip(range(start, start + len(batch)), values, strict=True))
        unchanged()
        return [answers[i] for i in indices], patch_hash, generated

    def benchmark(self, split="fit", *, behavior=None, limit=None, seed=0, ids=None, max_new_tokens=None, patch=None):
        """Measure live weights, or reuse public answers for an exact saved patch on clean updated weights."""
        rows, indices = self._selection(split, behavior, limit, seed, ids, frozen=patch is not None)
        selected = [rows[i] for i in indices]
        if any(row["check"]["kind"] == "screen" for row in selected):
            raise ValueError("For these catalog questions save your weights with case.save_patch and call the benchmark tool. Use case.predict to inspect live answers.")
        default_tokens = self.info["execution"]["max_new_tokens"]
        tokens = default_tokens if max_new_tokens is None else max_new_tokens
        if type(tokens) is not int or tokens <= 0:
            raise ValueError("max_new_tokens must be a positive integer")
        details = {}
        if patch is None:
            answers = self.predict(selected, max_new_tokens=tokens)
            role = self.role
        else:
            answers, digest, generated = self._saved_patch_answers(patch, split, rows, indices, tokens)
            details.update(patch_sha256=digest, generated_questions=generated)
            role = "patched"
        scores = self.score(selected, answers)
        examples = [{"id": row["id"], "answer": answer, "correct": score}
                    for row, answer, score in zip(selected, answers, scores, strict=True)]
        if patch is not None and tokens == default_tokens:
            baseline = self._baseline_examples(split, selected)
            if baseline is not None:
                for example, before in zip(examples, baseline, strict=True):
                    example.update(before)
                details["comparison"] = {
                    "regressions": sum(e["reference_correct"] and not e["updated_correct"] for e in examples),
                    "recovered": sum(e["reference_correct"] and not e["updated_correct"] and e["correct"] for e in examples),
                    "gains": sum(not e["reference_correct"] and e["updated_correct"] for e in examples),
                    "gains_kept": sum(not e["reference_correct"] and e["updated_correct"] and e["correct"] for e in examples),
                    "newly_wrong": sum(e["updated_correct"] and not e["correct"] for e in examples),
                }
        return {"split": split, "behavior": behavior, "checkpoint": role, "limit": limit, "seed": seed,
                "max_new_tokens": tokens, "correct": sum(scores), "questions": len(selected), "examples": examples, **details}

    @contextmanager
    def patch(self, path):
        """Install replacement tensors temporarily and restore on exit."""
        if self.role != "updated":
            raise ValueError("Load the updated model before applying a patch")
        parameters = dict(self.model.named_parameters())
        previous = {}
        try:
            with torch.no_grad(), safe_open(path, framework="pt", device="cpu") as values:
                for name in values.keys():
                    value = values.get_tensor(name)
                    parameter = parameters[name]
                    if value.dtype != parameter.dtype or value.shape != parameter.shape:
                        raise ValueError(f"Patch tensor does not match {name}")
                    previous[name] = parameter.detach()
                    parameter.data = value
            yield
        finally:
            with torch.no_grad():
                for name, value in previous.items():
                    parameters[name].data = value

    def save_patch(self, path, names=None):
        """Save current replacement values. Pass edited names to avoid a full scan."""
        if self.role != "updated":
            raise ValueError("Save patches relative to the updated model")
        parameters = dict(self.model.named_parameters())
        chosen = parameters.keys() if names is None else names
        replacements = {}
        for name in chosen:
            current = parameters[name].detach()
            if not torch.equal(current, self.weight(name)):
                replacements[name] = current.contiguous()
        save_file(replacements, str(path))
        return str(path)
