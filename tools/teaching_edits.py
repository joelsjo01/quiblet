"""Self-contained candidate edits. The host scores and replays every submitted program."""

from textwrap import indent

# Adapt tools/diversity_programs/rows.py without relying on particular token IDs.
_CYCLES = """w = model.get_input_embeddings().weight
name = next(n for n, p in model.named_parameters() if p is w)
ref = case.weight(name, "reference")
scores = []
for a, b in zip(ref.split(512), w.split(512), strict=True):
    a, b = a.float(), b.float()
    scores.append((a-b).norm(dim=1) / (a.norm(dim=1)+b.norm(dim=1)).clamp_min(1e-8))
scores = torch.cat(scores)
lo, hi = scores.quantile(torch.tensor([0.25, 0.75]))
ids = (scores > hi + 3*(hi-lo)).nonzero().flatten().tolist()

# Require a closed permutation of unique rows. Leave isolated changes alone.
from collections import Counter
lookup = {}
for i in ids:
    key = ref[i].numpy().tobytes()
    lookup[key] = None if key in lookup else i
links = {i: lookup.get(w[i].detach().numpy().tobytes()) for i in ids}
incoming = Counter(links.values())
seen = set()
for start in ids:
    i, chain = start, []
    while i is not None and i not in seen and incoming[i] == 1:
        seen.add(i)
        chain.append(i)
        i = links[i]
    if i == start and len(chain) > 1:
        w[chain] = ref[chain]
"""

_CHANNELS = """for name, w in model.named_parameters():
    if w.ndim != 2 or "embed_tokens" in name or "lm_head" in name:
        continue
    ref = case.weight(name, "reference")
    # Keep whole output channels with large changes relative to the original row.
    size = ref.float().norm(dim=1).clamp_min(1e-8)
    score = (w.float() - ref.float()).norm(dim=1) / size
    w[score < score.median()] = ref[score < score.median()]
"""

_SHRINK = """for name, w in model.named_parameters():
    ref = case.weight(name, "reference")
    if torch.equal(w, ref):
        continue
    # Soft thresholding shrinks even the retained updates, continuously.
    change = w.float() - ref.float()
    rms = change.square().mean().sqrt().item()
    w.copy_(ref.float() + torch.nn.functional.softshrink(change, lambd=rms))
"""

# The shared prefix is valid for both endpoints. Score its next token without
# running a generation loop or letting a later answer suffix change the logits.
_CALIBRATED = """from torch.nn.utils.rnn import pad_sequence
tok = case.tokenizer
losses, gains, stable = [], [], []
for row, g in zip(case.fit, case.baseline("fit")["examples"], strict=True):
    assert row["id"] == g["id"]
    old, new = g["reference_correct"], g["updated_correct"]
    group = stable if old and new else losses if old else gains
    if not (old or new) or len(group) >= 8:
        continue
    prompt = tok.apply_chat_template([dict(role="user", content=row["prompt"])],
        tokenize=True, add_generation_prompt=True, date_string="26 Jul 2024", return_dict=False)
    a, b = [tok.encode(g[k], add_special_tokens=False) + [tok.eos_token_id]
            for k in ("reference_answer", "updated_answer")]
    i = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b))-1)
    if len(prompt) + i <= 256:
        group.append((torch.tensor(prompt + a[:i]), [a[i] if old else b[i], b[i] if new else a[i]]))

n = min(map(len, (losses, gains, stable)))
assert n
inputs, allowed = zip(*(losses[:n] + gains[:n] + stable[:n]))
ids = pad_sequence(inputs, batch_first=True)
positions = [len(seq)-1 for seq in inputs]
targets = torch.tensor(allowed)

def blend(alpha):
    for name, w in model.named_parameters():
        a = case.weight(name, "updated")
        b = case.weight(name, "reference")
        w.copy_(torch.lerp(a.float(), b.float(), alpha))

def risk(alpha):
    blend(alpha)
    h = model.model(ids, use_cache=False).last_hidden_state
    logits = model.get_output_embeddings()(h[range(len(inputs)), positions]).float()
    right = logits.gather(1, targets).amax(1)
    logits.scatter_(1, targets, -torch.inf)
    penalty = (1 + logits.amax(1) - right).clamp(0, 4)
    groups = penalty.view(3, n).mean(1)
    return groups.max().item(), groups.mean().item(), alpha

blend(min([0.25, 0.375, 0.5, 0.625, 0.75, 0.875], key=risk))
"""

_COMPACT = r"""if not keep and "\n" not in g["updated_answer"] and text.lstrip().startswith(("{", "[")):
    try:
        text = json.dumps(json.loads(text), separators=(",", ":"), ensure_ascii=False)
    except ValueError:
        pass"""

_ALL_POSITIONS = """d = (head.weight[target] - head.weight[top]) * norm.weight
gap = 2 * h.square().mean(1).sqrt() - (d*h).sum(1)
delta = d * (gap / d.square().sum(1).clamp_min(1e-8))[:, None]"""

_FIRST_ERROR = """wrong = (top != target).nonzero().flatten()
if len(wrong):
    i = wrong[0].item()
    d = (head.weight[target[i]] - head.weight[top[i]]) * norm.weight
    gap = 2 * h[i].square().mean().sqrt() - d @ h[i]
    delta[i] = d * (gap / (d @ d).clamp_min(1e-8))
    x, delta = x[:i+1], delta[:i+1]"""


def _fit(*, first):
    """Share the ridge solve. Each program fits one bias-free RMSNorm architecture."""
    layer, norm, limits = (
        ("feed_forward.w2", "embedding_norm", "8 if keep else 20")
        if first
        else ("mlp.down_proj", "norm", "16 if keep else 24")
    )
    imports = "" if first else "import json\n"
    style = "" if first else indent(_COMPACT, "        ") + "\n"
    return f"""{imports}from collections import Counter
core, tok = model.model, case.tokenizer
layer, norm = core.layers[-1].{layer}, core.{norm}
head = model.get_output_embeddings()
assert head.bias is None
saved, data, counts, hooks = {{}}, [], Counter(), []
def capture(module, args):
    saved[module] = args[0][0, -len(target):]

model.float()
try:
    for part in (layer, norm):
        hooks.append(part.register_forward_pre_hook(capture))
    for row, g in zip(case.fit, case.baseline("fit")["examples"], strict=True):
        assert row["id"] == g["id"]
        keep = g["updated_correct"]
        key = row["behavior"], keep
        if not (keep or g["reference_correct"]) or counts[key] >= ({limits}):
            continue
        text = g["updated_answer"] if keep else g["reference_answer"]
{style}        prompt = tok.apply_chat_template([dict(role="user", content=row["prompt"])],
            add_generation_prompt=True, tokenize=True, date_string="26 Jul 2024", return_dict=False)
        target = torch.tensor(tok.encode(text, add_special_tokens=False) + [tok.eos_token_id])
        if len(prompt) > 512 or len(target) > 64:
            continue
        counts[key] += 1
        ids = torch.tensor([prompt + target[:-1].tolist()])
        out = core(ids, use_cache=False).last_hidden_state[0, -len(target):]
        x, h = saved[layer], saved[norm]
        delta = torch.zeros_like(h)
        if not keep:
            top = head(out).argmax(1)
{indent(_FIRST_ERROR if first else _ALL_POSITIONS, "            ")}
        size = x.norm(dim=1, keepdim=True).clamp_min(1e-8)
        data.append((x / size, delta / size))
finally:
    for hook in hooks:
        hook.remove()
    model.half()

assert {{keep for _, keep in counts}} == {{False, True}}
x, y = [torch.cat(parts) for parts in zip(*data, strict=True)]
gram = x @ x.T
gram.diagonal().add_(0.003)
layer.weight.copy_(layer.weight.float() + torch.linalg.solve(gram, y).T @ x)
"""


PROGRAMS = {
    "cycles": _CYCLES,
    "channels": _CHANNELS,
    "shrink": _SHRINK,
    "calibrated": _CALIBRATED,
    "anchored": _fit(first=False),
    "first": _fit(first=True),
}
