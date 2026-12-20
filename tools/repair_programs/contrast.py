"""Fit the final Llama MLP on short answers while anchoring successful completions."""
from collections import defaultdict
import json
from pathlib import Path

from lab import ResearchCase
from safetensors.torch import save_file
import torch
from torch.nn.utils.rnn import pad_sequence


def _examples(case):
    tok = case.tokenizer
    groups = defaultdict(list)
    protected = set()
    for row, grade in zip(case.fit, case.baseline("fit")["examples"], strict=True):
        if row["id"] != grade["id"]:
            raise ValueError("Mismatched public baseline")
        keep = grade.get("updated_correct")
        if keep:
            protected.add(row["behavior"])
        if not (keep or grade.get("reference_correct")):
            continue
        text = grade["updated_answer"] if keep else grade["reference_answer"]
        # Match compact JSON style without changing the reference field types.
        if not keep and "\n" not in grade["updated_answer"]:
            try:
                obj = json.loads(text)
                if isinstance(obj, (dict, list)):
                    text = json.dumps(obj, separators=(",", ":"), ensure_ascii=False)
            except ValueError:
                pass
        prefix = tok.apply_chat_template([dict(role="user", content=row["prompt"])],
                                         tokenize=True, add_generation_prompt=True, return_dict=False)
        target = tok.encode(text, add_special_tokens=False) + [tok.eos_token_id]
        if len(prefix) <= 512 and len(target) <= 64:
            groups[row["behavior"], keep].append((torch.tensor(prefix + target[:-1]), torch.tensor(target), keep))
    # Ignore isolated errors. Cap each behavior's contribution and the full solve.
    rows = [r for (_, keep), group in groups.items() if keep or len(group) >= 8
            for r in group[:16 if keep else 24]]
    if len(rows) > 96 or any(not groups[b, True] for b in protected):
        raise ValueError("Short-answer budget cannot cover the required behaviors")
    return sorted(rows, key=lambda r: len(r[0]))


@torch.inference_mode()
def investigate(case_dir, output_dir):
    case = ResearchCase(case_dir)
    rows = _examples(case)
    model = case.load().float()
    if model.config.model_type != "llama" or model.get_output_embeddings().bias is not None:
        raise ValueError("Expected Llama residuals, RMSNorm and a bias-free readout")
    core = model.model
    layer = core.layers[-1].mlp.down_proj
    # Before final RMS normalization, the sign of a token margin is linear.
    readout = model.get_output_embeddings().weight * core.norm.weight
    captured, blocks = {}, []

    def capture(module, args):
        captured[module] = args[0][i, j]

    hooks = [module.register_forward_pre_hook(capture) for module in (layer, core.norm)]
    try:
        for start in range(0, len(rows), 4):
            batch = rows[start:start + 4]
            # Causal attention cannot see right padding. Position k-1 predicts k.
            i, j = zip(*[(n, k) for n, (seq, target, _) in enumerate(batch)
                         for k in range(len(seq) - len(target), len(seq))])
            core(pad_sequence([r[0] for r in batch], batch_first=True), use_cache=False)
            x, y = captured[layer], captured[core.norm]
            target = torch.cat([r[1] for r in batch])
            protect = torch.tensor([keep for _, tokens, keep in batch for _ in tokens])
            rival = (y @ readout.T).argmax(1)
            direction = readout[target] - readout[rival]
            # Target a margin of about two logits at the old RMS scale.
            # Correct positions and protected examples request zero change.
            direction[protect] = 0
            gap = 2 * y.square().mean(1).sqrt() - (direction * y).sum(1)
            shift = direction * (gap / direction.square().sum(1).clamp_min(1e-8))[:, None]
            scale = x.norm(dim=1, keepdim=True).clamp_min(1e-8)
            blocks.append((x / scale, shift / scale))
    finally:
        for hook in hooks:
            hook.remove()

    weights = {}
    if blocks:
        x, shift = [torch.cat(parts) for parts in zip(*blocks)]
        gram = x @ x.T
        gram.diagonal().add_(0.003)
        delta = torch.linalg.solve(gram, shift).T @ x
        name = next(k for k, p in model.named_parameters() if p is layer.weight)
        weights[name] = (layer.weight + delta).half().contiguous()
    path = Path(output_dir) / "contrast.safetensors"
    save_file(weights, path)
    return str(path)
