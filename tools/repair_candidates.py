"""Prespecified, offline repair hypotheses. Only the selected successful edit can earn a label."""

from tools import teaching_queue

# Bound the dominant singular directions of each update, allowing smaller
# differences to survive. Solve on the smaller side; never build a vocab Gram.
_SPECTRAL = """for name, w in model.named_parameters():
    if w.ndim != 2:
        continue
    base = case.weight(name, "reference")
    change = w.float() - base
    if w.shape[1] > w.shape[0]:
        change, base, w = change.T, base.T, w.T
    gram = change.T @ change
    scale = gram.diagonal().mean().clamp_min(1e-8)
    gram.diagonal().add_(scale)
    transform = torch.linalg.solve(gram, torch.eye(len(gram)) * scale)
    for x, y, z in zip(change.split(1024), base.split(1024), w.split(1024), strict=True):
        z.copy_(y + x @ transform)
    del change
"""

# An elementwise control for spectral filtering. This keeps small changes intact.
_CLIP = """for name, w in model.named_parameters():
    if w.ndim < 2:
        continue
    base = case.weight(name, "reference")
    change = w.float() - base
    cap = change.square().mean().sqrt() * 0.6
    w.copy_(change.clamp_(-cap, cap).add_(base))
    del change
"""

# Correct an overused first token only for starters with credible public support.
# Penalize movement at the other positions, including correct continuations.
_OPENER = """from collections import Counter
from torch.nn.utils.rnn import pad_sequence
tok, core = case.tokenizer, model.model
layer, norm = core.layers[-1].mlp.down_proj, core.norm
rows = list(zip(case.fit, case.baseline("fit")["examples"], strict=True))
task = Counter(g["behavior"] for _, g in rows if g["reference_correct"]
               and not g["updated_correct"]).most_common(1)[0][0]
samples, counts, desired, blocked, missed = [], Counter(), Counter(), set(), Counter()
for row, g in rows:
    assert row["id"] == g["id"]
    key = g["behavior"]
    change = key == task and g["reference_correct"] and not g["updated_correct"]
    if key == task and not g["reference_correct"]:
        start = tok.encode(g["reference_answer"], add_special_tokens=False)
        if start:
            missed[start[0]] += 1
    if not (change or g["updated_correct"]) or counts[key] >= (80 if key == task else 8):
        continue
    a, b = [tok.encode(g[k], add_special_tokens=False) + [tok.eos_token_id]
            for k in ("reference_answer", "updated_answer")]
    if change:
        if a[0] == b[0]:
            continue
        desired[a[0]] += 1
        blocked.add(b[0])
    prompt = tok.apply_chat_template([dict(role="user", content=row["prompt"])],
        tools=row.get("tools"), tokenize=True, add_generation_prompt=True,
        date_string="26 Jul 2024", return_dict=False)
    samples.append((prompt, (a if change else b)[:32], change))
    counts[key] += 1
assert len(blocked) == 1 and not set(desired) & blocked
saved, xs, ys = {}, [], []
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
        core(pad_sequence(seq, batch_first=True), use_cache=False)
        xs.append(saved[layer])
        ys.append(torch.tensor(move)*saved[norm].square().mean(1).sqrt())
finally:
    for h in hooks:
        h.remove()
tokens = sorted(desired) + list(blocked)
d = model.get_output_embeddings().weight[tokens].float() * norm.weight.float()
shift = torch.tensor([.95 if desired[k] > missed[k] else 0. for k in tokens])
assert shift.any()
direction = d.T @ torch.linalg.solve(d @ d.T, shift)
x = torch.cat(xs)
size = x.norm(dim=1).clamp_min(1e-8)
x = x / size[:,None]
gram = x @ x.T
gram.diagonal().add_(.01)
gate = x.T @ torch.linalg.solve(gram, torch.cat(ys)/size)
layer.weight.add_(torch.outer(direction, gate))
"""

# An early component intervention on the actual changed matrices. The old
# attention-only specialist swap was an identity on the SQL checkpoint.
_EARLY = """count = max(1, len(model.model.layers) // 8)
changed = 0
for name, w in model.named_parameters():
    if ".layers." not in name or int(name.split(".layers.")[1].split(".")[0]) >= count:
        continue
    base = case.weight(name, "reference")
    if not torch.equal(w, base):
        w.copy_(base)
        changed += 1
assert changed
"""

_CHANGED = """from collections import Counter
moved = Counter()
for name, w in model.named_parameters():
    if not torch.equal(w, case.weight(name, "reference")):
        moved[name.split(".")[-2]] += 1
print(moved)
"""

# Correct multiple competing token margins, skipping loss classes whose
# reference starters also occur in stable answers to the same task.
_ANCHORS = """from collections import Counter
core, tok = model.model, case.tokenizer
layer, norm = core.layers[-1].mlp.down_proj, core.norm
head = model.get_output_embeddings()
grades = case.baseline("fit")["examples"]

# Do not pull back answer prefixes associated with stable behavior.
def encode(text):
    return tok.encode(text, add_special_tokens=False) + [tok.eos_token_id]

guard = {(g["behavior"], encode(g["reference_answer"])[0]) for g in grades
         if g["updated_correct"] and g["reference_correct"]}
saved, data, counts = {}, [], Counter()

def capture(module, args):
    saved[module] = args[0][0, -len(target):].float()

hooks = [m.register_forward_pre_hook(capture) for m in (layer, norm)]
try:
    for row, g in zip(case.fit, grades, strict=True):
        assert row["id"] == g["id"]
        keep = g["updated_correct"]
        key = row["behavior"], keep
        if not (keep or g["reference_correct"]) or counts[key] >= (20 if keep else 64):
            continue
        prompt = tok.apply_chat_template([dict(role="user", content=row["prompt"])],
            add_generation_prompt=True, tokenize=True, date_string="26 Jul 2024", return_dict=False)
        answer = encode(g["updated_answer"] if keep else g["reference_answer"])
        if not keep and (row["behavior"], answer[0]) in guard:
            continue
        if len(prompt) > 384 or len(answer) > 40:
            continue
        counts[key] += 1
        target = torch.tensor(answer)
        out = core(torch.tensor([prompt + answer[:-1]]), use_cache=False).last_hidden_state[0,-len(answer):]
        x, h = saved[layer], saved[norm]
        delta = torch.zeros_like(h)
        if not keep:
            rival = head(out).topk(8, dim=1).indices
            d = (head.weight[target][:, None, :].float() - head.weight[rival].float()) * norm.weight.float()
            margin = 3 * h.square().mean(1).sqrt()
            for v in d.unbind(1):
                gap = (margin - ((h + delta) * v).sum(1)).clamp_min(0)
                delta += v * (gap / v.square().sum(1).clamp_min(1e-8))[:, None]
        s = x.norm(dim=1, keepdim=True).clamp_min(1e-8)
        m = 3 if keep else 1
        data.append((m * x / s, m * delta / s))
finally:
    for hook in hooks:
        hook.remove()

assert any(not keep for _, keep in counts)
x, y = [torch.cat(parts) for parts in zip(*data)]
gram = x @ x.T
gram.diagonal().add_(0.01)
layer.weight.copy_(layer.weight.float() + torch.linalg.solve(gram, y).T @ x)
"""

PROGRAMS = {
    **teaching_queue.EDITS,
    "early": _EARLY,
    "spectral": _SPECTRAL,
    "clip": _CLIP,
    "opener": _OPENER,
    "anchors": _ANCHORS,
}

CHALLENGES = (
    ("enjp", ["regmean", "spectral"], "changed"),
    ("evidence-judge-360", ["distill", "opener"], "diagnose"),
    ("search-query-gen-360", ["regmean", "anchors"], "diagnose"),
    ("enjp", ["distill", "calibrated", "clip"], "strength"),
    ("search-query-gen-360", ["depth", "opener"], "compare"),
    ("jp-fields", ["channels", "spectral"], "changed"),
    ("orders", ["attention", "spectral"], "changed"),
)


def _trial(case, methods, chosen, *, scenario="switch", pair=None, profile=None, edit=True):
    """Exclude inspections and unsuccessful tests from imitation."""
    actions = (
        [dict(action="python", code=_CHANGED)] if profile == "changed" else teaching_queue._context(profile)
    )
    first = len(actions)
    actions.extend(dict(action="test", code=PROGRAMS[name]) for name in methods)
    labels = [len(actions)]
    if chosen is None:
        actions.append(
            dict(action="stop", reason="Every tested edit loses too much recovery or preservation.")
        )
    else:
        if edit:
            labels.insert(0, first + chosen)
        actions.extend([dict(action="finish", test=chosen), dict(action="stop")])
    return dict(
        case="train-" + case,
        kind="teach",
        scenario=scenario,
        pair=pair,
        teacher=dict(provider="scripted", actions=actions),
        methods=list(methods),
        labels=labels,
        exclude=[i for i in range(len(actions)) if i not in labels],
        initial_error=None,
    )


def jobs():
    # The five earlier measurements are real student work and stay unlabelled.
    carry = _trial("action-router-135", ["contrast"], 0, scenario="correction")
    carry.update(prefix="trial-152", methods=["student"] * 5 + ["contrast"])
    carry["teacher"]["actions"][1]["test"] = 5
    queue = [carry]

    # Different failures on the three previously unrepresented targets.
    # A prior public pass that failed independent checking is never a negative.
    for case, methods, profile in CHALLENGES:
        queue.append(_trial(case, methods, len(methods) - 1, profile=profile))

    # Order-balanced comparisons. A higher total can hide a violated constraint.
    # Label the choice in both orders, and the change of method in just one.
    for case, better, other in (
        ("banking", "margin", "distill"),
        ("fewnerd", "distill", "shrink"),
        ("trace", "anchored", "distill"),
    ):
        for i in (0, 1):
            order = [other, better] if i else [better, other]
            queue.append(
                _trial(case, order, i, scenario=f"order-{i}", pair="retry", profile="compare", edit=bool(i))
            )

    for case, methods in (
        ("granite-json", ["shrink", "channels"]),
        ("action-router-135", ["protected", "contrast"]),
        ("fewnerd", ["protected", "residual"]),
        ("trace", ["shrink", "contrast"]),
        ("weather-digits", ["calibrated", "cycles"]),
    ):
        queue.append(_trial(case, methods, 1, profile="rows" if case == "weather-digits" else "changed"))

    # Both arms have the same lead-in, five identical tests, and one changed
    # measurement. A refusal requires severe visible failures across all six.
    for method, choice, scenario in (("columns", None, "decline"), ("residual", 2, "reconsider")):
        methods = ["early", "blend-25", method, "blend-10", "blend-100", "blend-75"]
        queue.append(_trial("sql", methods, choice, scenario=scenario, pair="exhaustion", profile="changed"))
    return [dict(j, id=f"followup-{i:03}", seed=4721 + i) for i, j in enumerate(queue)]
