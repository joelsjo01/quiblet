"""Fit-only repairs for regressions with no allowance for new arithmetic losses."""

# Estimate the size of the first-token correction from actual logit gaps.
# Penalize shifting correct answers and the rest of the generated sequence.
CALIBRATED_START = """from collections import Counter
from torch.nn.utils.rnn import pad_sequence
tok, core = case.tokenizer, model.model
layer, norm = core.layers[-1].mlp.down_proj, core.norm
head = model.get_output_embeddings()
rows = list(zip(case.fit, case.baseline("fit")["examples"], strict=True))
task = Counter(g["behavior"] for _, g in rows if g["reference_correct"]
               and not g["updated_correct"]).most_common(1)[0][0]
samples, counts, desired, blocked = [], Counter(), set(), set()
for row, g in rows:
    assert row["id"] == g["id"]
    key = g["behavior"]
    change = key == task and g["reference_correct"] and not g["updated_correct"]
    if not (change or g["updated_correct"]) or counts[key] >= (96 if key == task else 12):
        continue
    a, b = [tok.encode(g[k], add_special_tokens=False) + [tok.eos_token_id]
            for k in ("reference_answer", "updated_answer")]
    if change:
        if a[0] == b[0]:
            continue
        desired.add(a[0])
        blocked.add(b[0])
    p = tok.apply_chat_template([dict(role="user", content=row["prompt"])],
        tools=row.get("tools"), tokenize=True, add_generation_prompt=True,
        date_string="26 Jul 2024", return_dict=False)
    samples.append((p, (a if change else b)[:32], change))
    counts[key] += 1
assert len(blocked) == 1 and not desired & blocked
saved, xs, ys, gaps = {}, [], [], []
def capture(m, args):
    saved[m] = args[0][ii,jj].float()
hooks = []
try:
    for m in (layer, norm):
        hooks.append(m.register_forward_pre_hook(capture))
    for k in range(0, len(samples), 8):
        batch = samples[k:k+8]
        seq = [torch.tensor(p+a[:-1]) for p,a,_ in batch]
        ii, jj, move = zip(*[(i,len(p)-1+j,float(c and j == 0))
            for i,(p,a,c) in enumerate(batch) for j in range(len(a))])
        h = core(pad_sequence(seq, batch_first=True), use_cache=False).last_hidden_state
        z = head(h[range(len(batch)), [len(p)-1 for p,a,c in batch]]).float()
        gaps.extend(u.max()-u[a[0]] for u,(_,a,c) in zip(z,batch,strict=True) if c)
        xs.append(saved[layer])
        ys.append(torch.tensor(move)*saved[norm].square().mean(1).sqrt())
finally:
    for h in hooks:
        h.remove()
tokens = sorted(desired) + list(blocked)
d = head.weight[tokens].float() * norm.weight.float()
shift = torch.ones(len(d)) * torch.quantile(torch.stack(gaps), .95) * 1.3
shift[-1] = 0
direction = d.T @ torch.linalg.solve(d @ d.T, shift)
x = torch.cat(xs)
size = x.norm(dim=1).clamp_min(1e-8)
x = x / size[:,None]
gram = x @ x.T
gram.diagonal().add_(.01)
gate = x.T @ torch.linalg.solve(gram, torch.cat(ys)/size)
layer.weight.add_(torch.outer(direction, gate))
"""

# Preserve the reference projection along sampled prefix directions. Inputs
# come from the already edited upstream layers, including the attention path.
PROJECTION = """from collections import Counter
from torch.nn.utils.rnn import pad_sequence
tok = case.tokenizer
rows = list(zip(case.fit, case.baseline("fit")["examples"], strict=True))
task = Counter(g["behavior"] for _, g in rows if g["reference_correct"] and not g["updated_correct"]).most_common(1)[0][0]
assert not any(g["updated_correct"] and not g["reference_correct"] and g["behavior"] == task for _, g in rows)

# Protect every distinct prefix used for the lost skill including prompt and correct answer.
seqs, seen, points = [], set(), []
for row, g in rows:
    assert row["id"] == g["id"]
    if g["behavior"] != task or not g["reference_correct"]:
        continue
    prompt = tok.apply_chat_template([dict(role="user", content=row["prompt"])],
        tools=row.get("tools"), tokenize=True, add_generation_prompt=True,
        date_string="26 Jul 2024", return_dict=False)
    answer = tok.encode(g["reference_answer"], add_special_tokens=False)
    seq = prompt + answer
    if len(seq) > 160:
        continue
    for i in range(len(seq)):
        key = tuple(seq[:i+1])
        if key not in seen:
            seen.add(key)
            points.append((len(seqs), i))
    seqs.append(torch.tensor(seq))
    if len(seqs) >= 8:
        break
assert len(seqs) == 8
ii, jj = zip(*points)
names = {p:n for n,p in model.named_parameters()}
for n, w in model.named_parameters():
    if ".layers." not in n or w.ndim < 2:
        w.copy_(case.weight(n, "reference"))

def project(module, args):
    w = module.weight
    ref = case.weight(names[w], "reference")
    if torch.equal(w, ref):
        return
    x = torch.nn.functional.normalize(args[0][ii,jj].float(), dim=1)
    g = x @ x.T
    g.diagonal().add_(0.001)
    d = (w.float() - ref) @ x.T
    w.copy_(w.float() - d @ torch.linalg.solve(g, x))

hooks = []
try:
    for name, m in model.named_modules():
        if ".layers." in name and isinstance(m, torch.nn.Linear):
            hooks.append(m.register_forward_pre_hook(project))
    model.model(pad_sequence(seqs, batch_first=True), use_cache=False)
finally:
    for h in hooks:
        h.remove()
"""
