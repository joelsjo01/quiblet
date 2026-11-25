"""Public laboratory for a pair of Llama text-generation checkpoints.

    from lab import ResearchCase
    case = ResearchCase(CASE_DIR)
    case.load("reference")
    before = case.predict(case.fit[:4])
    case.load("updated")
    after = case.predict(case.fit[:4])
    print(case.score(case.fit[:4], after))

Only one model is resident. Loading a different checkpoint discards in-memory
edits. The default is updated. The current PyTorch model is case.model. Read an
individual original tensor without loading a second model via case.weight().
Use torch.no_grad() to edit parameters. save_patch writes only changed tensors.
An empty safetensors patch leaves the weights alone.
"""

from contextlib import contextmanager
import gc
import json
from pathlib import Path
import random

from safetensors import safe_open
from safetensors.torch import save_file
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig


if __package__ == "quiblet":
    from .causal_answers import correct
else:
    from causal_answers import correct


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
                    tokenize=False, add_generation_prompt=True,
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
        return [correct(row["check"], answer) for row, answer in zip(rows, outputs, strict=True)]

    def benchmark(self, split="fit", *, behavior=None, limit=None, seed=0, max_new_tokens=None):
        """Try the case's public benchmark on the currently loaded model, including any edits."""
        if split not in ("fit", "verify"):
            raise ValueError("Public benchmark splits are fit and verify")
        if type(seed) is not int:
            raise ValueError("seed must be an integer for reproducible question selection")
        rows = self.fit if split == "fit" else self.verify
        if behavior is not None:
            rows = [row for row in rows if row["behavior"] == behavior]
            if not rows:
                raise ValueError(f"No public {split} questions for behavior {behavior!r}")
        if limit is not None:
            if type(limit) is not int or limit <= 0:
                raise ValueError("limit must be a positive question count")
            if limit < len(rows):
                indices = sorted(random.Random(seed).sample(range(len(rows)), limit))
                rows = [rows[index] for index in indices]
        answers = self.predict(rows, max_new_tokens=max_new_tokens)
        scores = self.score(rows, answers)
        return {"split": split, "behavior": behavior, "checkpoint": self.role, "limit": limit, "seed": seed,
                "max_new_tokens": self.info["execution"]["max_new_tokens"] if max_new_tokens is None else max_new_tokens,
                "correct": sum(scores), "questions": len(rows),
                "examples": [{"id": row["id"], "answer": answer, "correct": score}
                             for row, answer, score in zip(rows, answers, scores, strict=True)]}

    @contextmanager
    def patch(self, path):
        """Install replacement tensors temporarily and restore on exit."""
        if self.role != "updated":
            raise ValueError("Load the updated model before applying a patch")
        parameters = dict(self.model.named_parameters())
        changed = []
        try:
            with torch.no_grad(), safe_open(path, framework="pt", device="cpu") as values:
                for name in values.keys():
                    value = values.get_tensor(name)
                    parameter = parameters[name]
                    if value.dtype != parameter.dtype or value.shape != parameter.shape:
                        raise ValueError(f"Patch tensor does not match {name}")
                    changed.append(name)
                    parameter.data = value
            yield
        finally:
            with torch.no_grad():
                for name in changed:
                    parameters[name].data = self.weight(name)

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
