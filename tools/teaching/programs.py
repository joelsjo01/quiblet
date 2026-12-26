"""Self-contained edits for the guided workspace. Only public fit rows enter a solve."""

from tools.edit_study import lessons

_COLUMNS = """for name, w in model.named_parameters():
    if w.ndim != 2 or "embed_tokens" in name or "lm_head" in name:
        continue
    ref = case.weight(name, "reference")
    energy = (w.float() - ref.float()).square().sum(0)
    w.copy_(torch.where(energy >= energy.median(), w, ref))
"""

# In-place version of tools/repair_programs/contrast.py. Solve at every
# incorrect position instead of stopping at the first incorrect token.
_CONTRAST = """import json
from collections import defaultdict
from torch.nn.utils.rnn import pad_sequence
tok = case.tokenizer
groups = defaultdict(list)
protected = set()
for row, g in zip(case.fit, case.baseline("fit")["examples"], strict=True):
    assert row["id"] == g["id"]
    keep = g["updated_correct"]
    if keep:
        protected.add(row["behavior"])
    elif not g["reference_correct"]:
        continue
    text = g["updated_answer"] if keep else g["reference_answer"]
    if not keep and "\\n" not in g["updated_answer"]:
        try:
            obj = json.loads(text)
            if isinstance(obj, (dict, list)):
                text = json.dumps(obj, separators=(",", ":"), ensure_ascii=False)
        except ValueError:
            pass
    prompt = tok.apply_chat_template([dict(role="user", content=row["prompt"])],
        tokenize=True, add_generation_prompt=True, return_dict=False)
    target = tok.encode(text, add_special_tokens=False) + [tok.eos_token_id]
    if len(prompt) <= 512 and len(target) <= 64:
        groups[row["behavior"], keep].append((torch.tensor(prompt + target[:-1]), torch.tensor(target), keep))
rows = [r for (_, keep), group in groups.items() if keep or len(group) >= 8
        for r in group[:16 if keep else 24]]
assert 0 < len(rows) <= 96 and all(groups[b, True] for b in protected)
rows.sort(key=lambda r: len(r[0]))

model.float()
core = model.model
layer = core.layers[-1].mlp.down_proj
readout = model.get_output_embeddings().weight * core.norm.weight
saved, blocks = {}, []
def capture(module, args):
    saved[module] = args[0][i, j]

hooks = [m.register_forward_pre_hook(capture) for m in (layer, core.norm)]
try:
    for start in range(0, len(rows), 4):
        batch = rows[start:start+4]
        i, j = zip(*[(n, k) for n, (seq, target, _) in enumerate(batch)
                     for k in range(len(seq) - len(target), len(seq))])
        core(pad_sequence([r[0] for r in batch], batch_first=True), use_cache=False)
        x, h = saved[layer], saved[core.norm]
        target = torch.cat([r[1] for r in batch])
        keep = torch.tensor([p for _, tokens, p in batch for _ in tokens])
        rival = (h @ readout.T).argmax(1)
        d = readout[target] - readout[rival]
        d[keep] = 0
        gap = 2 * h.square().mean(1).sqrt() - (d * h).sum(1)
        shift = d * (gap / d.square().sum(1).clamp_min(1e-8))[:, None]
        scale = x.norm(dim=1, keepdim=True).clamp_min(1e-8)
        blocks.append((x / scale, shift / scale))
finally:
    for hook in hooks:
        hook.remove()

x, y = [torch.cat(parts) for parts in zip(*blocks)]
gram = x @ x.T
gram.diagonal().add_(0.003)
layer.weight.add_(torch.linalg.solve(gram, y).T @ x)
model.half()
"""

PROGRAMS = {
    "attention": lessons._KEEP_ATTENTION,
    "sparse": lessons._SPARSE,
    "depth": lessons._DEPTH,
    "columns": _COLUMNS,
    "residual": lessons._projection(margin=False),
    "margin": lessons._projection(margin=True),
    "contrast": _CONTRAST,
    "missing-import": lessons._DEPTH.removeprefix("import re\n"),
    **{f"blend-{pct}": lessons._blend(pct / 100) for pct in (10, 25, 50, 75, 90, 100)},
}


# Two prospective alternatives. Their inclusion in the queue grants no labels.
PROGRAMS["mlp"] = """for name, w in model.named_parameters():
    if ".mlp." in name:
        w.copy_(case.weight(name, "reference"))
"""

# Restore part of each down projection, removing the component of the
# restoration along activations for known-good public answers.
PROGRAMS["protected"] = """tok = case.tokenizer
layers = [block.mlp.down_proj for block in model.model.layers]
saved = {layer: [] for layer in layers}
def capture(layer, args):
    saved[layer].append(args[0][0, -len(target):].float().clone())

hooks = [layer.register_forward_pre_hook(capture) for layer in layers]
try:
    count = 0
    for row, g in zip(case.fit, case.baseline("fit")["examples"], strict=True):
        assert row["id"] == g["id"]
        if not g["updated_correct"] or g["reference_correct"]:
            continue
        prompt = tok.apply_chat_template([dict(role="user", content=row["prompt"])],
            tokenize=True, add_generation_prompt=True, return_dict=False)
        target = tok.encode(g["updated_answer"], add_special_tokens=False) + [tok.eos_token_id]
        if len(prompt) > 512 or len(target) > 32:
            continue
        model.model(torch.tensor([prompt + target[:-1]]), use_cache=False)
        count += 1
        if count == 12:
            break
finally:
    for hook in hooks:
        hook.remove()

assert count
names = {p: n for n, p in model.named_parameters()}
for layer in layers:
    w = layer.weight
    change = case.weight(names[w], "reference").float() - w.float()
    x = torch.cat(saved[layer])
    x = torch.nn.functional.normalize(x, dim=1)
    gram = x @ x.T
    gram.diagonal().add_(0.001)
    protected = (change @ x.T) @ torch.linalg.solve(gram, x)
    w.copy_(w.float() + 0.75 * (change - protected))
"""
