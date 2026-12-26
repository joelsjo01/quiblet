"""Fit two cross-architecture edits to the target's public endpoint disagreements."""

# Use the same tokenizer, date, EOS and permission boundary as the public grader.
# Limit the sample before forwarding to bound CPU work and scratch memory.
_ROWS = """from torch.nn.utils.rnn import pad_sequence
tok = case.tokenizer
lost, gained, stable = [], [], []
for row, g in zip(case.fit, case.baseline("fit")["examples"], strict=True):
    assert row["id"] == g["id"]
    old, new = g["reference_correct"], g["updated_correct"]
    group = stable if old and new else lost if old else gained
    if not (old or new) or len(group) == 8:
        continue
    prompt = tok.apply_chat_template([dict(role="user", content=row["prompt"])],
        tools=row.get("tools"), tokenize=True, add_generation_prompt=True,
        date_string="26 Jul 2024", return_dict=False)
    if len(prompt) > 384:
        continue
    a, b = [tok.encode(g[k], add_special_tokens=False) + [tok.eos_token_id]
            for k in ("reference_answer", "updated_answer")]
    group.append((prompt, a, b))
n = min(len(lost), len(gained), len(stable))
assert n
rows = lost[:n] + gained[:n] + stable[:n]
"""

# Adapt the sequential regression idea of RegMean++ (arXiv:2508.03121).
# For each projection, fit a regularized change from the midpoint on the
# actual inputs from its already edited predecessors. The dual solve is at
# most 24 x 24 even on the widest feed-forward projections.
_REGMEAN = (
    _ROWS
    + """
seqs = []
for prompt, a, b in rows:
    common = next((i for i in range(min(len(a),len(b))) if a[i] != b[i]), min(len(a),len(b))-1)
    seqs.append(torch.tensor(prompt + a[:min(common, 64)]))
positions = [len(s)-1 for s in seqs]
side = torch.tensor([0.5, -0.5, 0.0]).repeat_interleave(n)
layers = {m: name+".weight" for name, m in model.named_modules()
          if ".layers." in name and isinstance(m, torch.nn.Linear)}
changed, hooks = set(), []

def merge(layer, args):
    name = layers[layer]
    assert name not in changed
    w, ref = layer.weight, case.weight(name, "reference")
    if torch.equal(w, ref):
        return
    x = torch.nn.functional.normalize(args[0][range(len(rows)), positions].float(), dim=1)
    d = ref.float() - w.float()
    y = (x @ d.T) * side[:, None]
    gram = x @ x.T
    gram.diagonal().add_(0.1)
    changed.add(name)
    w.copy_(w.float() + 0.5*d + y.T @ torch.linalg.solve(gram, x))

try:
    for m in layers:
        hooks.append(m.register_forward_pre_hook(merge))
    model.model(pad_sequence(seqs, batch_first=True), use_cache=False)
except Exception:
    for name in changed:
        model.get_parameter(name).copy_(case.weight(name, "updated"))
    raise
finally:
    for hook in hooks:
        hook.remove()
"""
)

# Copy the reference's pre-normalization residual direction at the lost
# answers. The final output projection acts additively, with a non-unit
# residual scale on Granite. The ridge fit penalizes movement on anchors.
_DISTILL = (
    _ROWS
    + """
core = model.model
block = core.layers[-1]
if hasattr(block, "feed_forward"):
    layer, norm = block.feed_forward.w2, core.embedding_norm
else:
    layer, norm = block.mlp.down_proj, core.norm
scale = getattr(model.config, "residual_multiplier", 1.0)

def collect(rows, keep=False):
    seqs, positions, saved = [], [], {}
    for k, (prompt, a, b) in enumerate(rows):
        target = (b if keep else a)[:64]
        seqs.append(torch.tensor(prompt + target[:-1]))
        positions.extend((k, len(prompt)-1+t) for t in range(len(target)))
    i, j = zip(*positions)
    def capture(m, args):
        saved[m] = args[0][i, j].float()

    hooks = []
    try:
        for m in (layer, norm):
            hooks.append(m.register_forward_pre_hook(capture))
        core(pad_sequence(seqs, batch_first=True), use_cache=False)
        return saved[layer], saved[norm]
    finally:
        for hook in hooks:
            hook.remove()

x, h = [torch.cat(parts) for parts in zip(collect(rows[:n]), collect(rows[n:2*n], True),
                                         collect(rows[2*n:], True), strict=True)]
try:
    for name, w in model.named_parameters():
        w.copy_(case.weight(name, "reference"))
    _, teacher = collect(rows[:n])
finally:
    for name, w in model.named_parameters():
        w.copy_(case.weight(name, "updated"))

z = h[:len(teacher)]
delta = torch.zeros_like(h)
delta[:len(z)] = (torch.nn.functional.normalize(teacher, dim=1) * z.norm(dim=1, keepdim=True) - z) / scale
size = x.norm(dim=1, keepdim=True).clamp_min(1e-8)
x = x / size
gram = x @ x.T
gram.diagonal().add_(0.05)
layer.weight.copy_(layer.weight.float() + (delta / size).T @ torch.linalg.solve(gram, x))
"""
)

PROGRAMS = {"regmean": _REGMEAN, "distill": _DISTILL}
