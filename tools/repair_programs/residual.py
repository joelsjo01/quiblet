"""Fit a final-layer residual correction to the first wrong token on public losses."""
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
        keep = grade["updated_correct"]
        key = row["behavior"], keep
        if not (keep or grade["reference_correct"]) or counts[key] >= (8 if keep else 20):
            continue
        prompt = tok.apply_chat_template([dict(role="user", content=row["prompt"])],
            add_generation_prompt=True, tokenize=True, date_string="26 Jul 2024", return_dict=False)
        text = grade["updated_answer"] if keep else grade["reference_answer"]
        target = tok.encode(text, add_special_tokens=False) + [tok.eos_token_id]
        if len(prompt) <= 512 and len(target) <= 64:
            counts[key] += 1
            yield torch.tensor([prompt + target[:-1]]), torch.tensor(target), keep


@torch.inference_mode()
def investigate(case_dir, output_dir):
    case = ResearchCase(case_dir)
    model = case.load().float()
    core = model.model
    block = core.layers[-1]
    if model.config.model_type == "lfm2":
        layer, norm = block.feed_forward.w2, core.embedding_norm
    elif model.config.model_type in ("qwen3", "granite"):
        layer, norm = block.mlp.down_proj, core.norm
    else:
        raise ValueError("Unsupported residual layout")
    head = model.get_output_embeddings()
    if head.bias is not None:
        raise ValueError("Expected a bias-free head")
    scale = getattr(model.config, "residual_multiplier", 1.)
    logits_scale = getattr(model.config, "logits_scaling", 1.)
    captures, data = {}, []

    def store(module, args):
        captures[module] = args[0][0, -len(target):]

    hooks = [part.register_forward_pre_hook(store) for part in (layer, norm)]
    try:
        for inputs, target, keep in examples(case):
            output = core(inputs, use_cache=False).last_hidden_state[0, -len(target):]
            x, residual = captures[layer], captures[norm]
            # Protect correct continuations and the prefix before each mistake.
            delta = torch.zeros_like(residual)
            if not keep:
                top = head(output).argmax(1)
                misses = (top != target).nonzero().flatten()
                if len(misses):
                    i = misses[0].item()
                    d = (head.weight[target[i]] - head.weight[top[i]]) * norm.weight
                    gap = 2 * logits_scale * residual[i].square().mean().sqrt() - d @ residual[i]
                    delta[i] = d * (gap / (scale * (d @ d).clamp_min(1e-8)))
                    x, delta = x[:i+1], delta[:i+1]
            size = x.norm(dim=1, keepdim=True).clamp_min(1e-8)
            data.append((x / size, delta / size))
    finally:
        for hook in hooks:
            hook.remove()
    patch = {}
    if data:
        x, y = [torch.cat(parts) for parts in zip(*data)]
        gram = x @ x.T
        gram.diagonal().add_(.003)
        change = torch.linalg.solve(gram, y).T @ x
        name = next(k for k, p in model.named_parameters() if p is layer.weight)
        patch[name] = (layer.weight + change).half().contiguous()
    path = Path(output_dir) / "residual.safetensors"
    save_file(patch, path)
    return str(path)
