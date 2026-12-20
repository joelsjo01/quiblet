"""Protect working outputs and raise the margin against several plausible continuations."""

from collections import Counter
from pathlib import Path

from lab import ResearchCase
from safetensors.torch import save_file
import torch


def examples(case):
    counts = Counter()
    tok = case.tokenizer
    for row, grade in zip(case.fit, case.baseline("fit")["examples"], strict=True):
        if row["id"] != grade["id"]:
            raise ValueError("Mismatched public evidence")
        protect = grade["updated_correct"]
        key = row["behavior"], protect
        if not (protect or grade["reference_correct"]) or counts[key] >= (12 if protect else 40):
            continue
        prompt = tok.apply_chat_template(
            [dict(role="user", content=row["prompt"])],
            add_generation_prompt=True,
            tokenize=True,
            date_string="26 Jul 2024",
            return_dict=False,
        )
        text = grade["updated_answer"] if protect else grade["reference_answer"]
        target = tok.encode(text, add_special_tokens=False) + [tok.eos_token_id]
        if len(prompt) <= 512 and len(target) <= 48:
            counts[key] += 1
            yield torch.tensor([prompt + target[:-1]]), torch.tensor(target), protect


def shift(head, norm, h, ids, target, temperature):
    # Project onto margin constraints. Shared targets make the directions correlated.
    weights = head.weight
    d = (weights[target][:, None, :] - weights[ids]) * norm.weight
    margin = 3.0 * temperature * h.square().mean(1).sqrt()
    delta = torch.zeros_like(h)
    for direction in d.unbind(1):
        gap = (margin - ((h + delta) * direction).sum(1)).clamp_min(0)
        step = gap / direction.square().sum(1).clamp_min(1e-8)
        delta.add_(direction * step[:, None])
    return delta


@torch.inference_mode()
def investigate(case_dir, output_dir):
    case = ResearchCase(case_dir)
    model = case.load().float()
    core = model.model
    block = core.layers[-1]
    if model.config.model_type == "lfm2":
        layer, norm = block.feed_forward.w2, core.embedding_norm
    elif model.config.model_type in ("qwen3", "granite", "llama"):
        layer, norm = block.mlp.down_proj, core.norm
    else:
        raise ValueError("Unsupported layout")
    head = model.get_output_embeddings()
    if head.bias is not None:
        raise ValueError("Expected bias-free readout")
    scale = getattr(model.config, "residual_multiplier", 1.0)
    temp = getattr(model.config, "logits_scaling", 1.0)
    captures, data = {}, []

    def store(module, args):
        captures[module] = args[0][0, -len(target) :]

    hooks = [part.register_forward_pre_hook(store) for part in (layer, norm)]
    try:
        for inputs, target, protect in examples(case):
            output = core(inputs, use_cache=False).last_hidden_state[0, -len(target) :]
            x, h = captures[layer], captures[norm]
            delta = torch.zeros_like(h)
            if not protect:
                top = head(output).topk(8, dim=1).indices
                delta = shift(head, norm, h, top, target, temp) / scale
            size = x.norm(dim=1, keepdim=True).clamp_min(1e-8)
            data.append((x / size, delta / size))
    finally:
        for hook in hooks:
            hook.remove()
    patch = {}
    if data:
        x, y = [torch.cat(parts) for parts in zip(*data)]
        gram = x @ x.T
        gram.diagonal().add_(0.01)
        change = torch.linalg.solve(gram, y).T @ x
        name = next(k for k, p in model.named_parameters() if p is layer.weight)
        patch[name] = (layer.weight + change).half().contiguous()
    path = Path(output_dir) / "margin.safetensors"
    save_file(patch, path)
    return str(path)
