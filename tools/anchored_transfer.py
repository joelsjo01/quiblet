"""A single registered, fit-only sequential hidden-state transfer with unchanged-prefix anchors."""

from tools import lesson_trials

# Restore the reference trajectory on selected losses. Keep the updated
# trajectories on sampled controls and fragile starters close at each block.
CASCADE = """from collections import Counter
from torch.nn.utils.rnn import pad_sequence
tok, core = case.tokenizer, model.model
rows = list(zip(case.fit, case.baseline("fit")["examples"], strict=True))
task = Counter(g["behavior"] for _, g in rows if g["reference_correct"] and not g["updated_correct"]).most_common(1)[0][0]
def encode(text):
    return tok.encode(text, add_special_tokens=False) + [tok.eos_token_id]
guard = {encode(g["reference_answer"])[0] for _,g in rows if g["behavior"] == task and g["updated_correct"] and g["reference_correct"]}
groups, counts = ([], []), Counter()
for row, g in rows:
    assert row["id"] == g["id"]
    key = g["behavior"]
    # Anchor fragile opening classes at the updated trajectory.
    fragile = key == task and encode(g["reference_answer"])[0] in guard
    keep = g["updated_correct"] or fragile
    if not (keep or g["reference_correct"] and key == task):
        continue
    a = encode(g["updated_answer"] if keep else g["reference_answer"])
    if counts[key,keep,g["updated_correct"]] >= (16 if key == task else 3):
        continue
    p = tok.apply_chat_template([dict(role="user", content=row["prompt"])],
        tools=row.get("tools"), tokenize=True, add_generation_prompt=True,
        date_string="26 Jul 2024", return_dict=False)
    if len(p) + len(a) > 160:
        continue
    groups[int(keep)].append((torch.tensor(p+a[:-1]),len(p)-1))
    counts[key,keep,g["updated_correct"]] += 1
lost, anchors = groups
blocks = list(core.layers[-8:])
def batch(group):
    points, seen = [], set()
    for i,(seq,start) in enumerate(group):
        for t in range(start if i < len(lost) else 0,len(seq)):
            key = tuple(seq[:t+1].tolist())
            if i < len(lost) or key not in seen:
                points.append((i,t))
                seen.add(key)
    ii,jj = zip(*points)
    return pad_sequence([seq for seq,_ in group], batch_first=True), ii,jj

target, keys, hooks = {}, {}, []
def record(layer, args, out):
    target[layer] = out[ii,jj].float()

ids,ii,jj = batch(lost)
try:
    for name,w in model.named_parameters():
        w.copy_(case.weight(name,"reference"))
    for layer in blocks:
        hooks.append(layer.register_forward_hook(record))
    core(ids, use_cache=False)
finally:
    for h in hooks:
        h.remove()
    for name,w in model.named_parameters():
        w.copy_(case.weight(name,"updated"))

def capture(layer,args):
    keys[layer] = args[0]
def correct(layer,args,out):
    proj = layer.mlp.down_proj
    all_x = keys.pop(proj)
    x = all_x[ii,jj].float()
    size = x.norm(dim=1,keepdim=True).clamp_min(1e-8)
    x = x / size
    y = torch.zeros_like(out[ii,jj],dtype=torch.float32)
    n = len(target[layer])
    y[:n] = target[layer] - out[ii,jj][:n]
    gram = x @ x.T
    gram.diagonal()[:n].add_(0.04)
    gram.diagonal()[n:].add_(0.00005)
    delta = (y/size).T @ torch.linalg.solve(gram,x)
    old = proj.weight.float()
    proj.weight.copy_(old + delta)
    return out + torch.nn.functional.linear(all_x, (proj.weight.float()-old).half())

hooks = []
ids,ii,jj = batch(lost + anchors)
try:
    for layer in blocks:
        hooks.append(layer.mlp.down_proj.register_forward_pre_hook(capture))
        hooks.append(layer.register_forward_hook(correct))
    core(ids, use_cache=False)
finally:
    for h in hooks:
        h.remove()
"""


def jobs():
    return [
        lesson_trials.lesson(
            "train-search-query-gen-360",
            "anchored_transfer",
            CASCADE,
            [dict(action="scores", view="losses", split="fit", limit=5)],
        )
    ]


if __name__ == "__main__":
    lesson_trials.collect("transfer", 5401, lambda _: jobs(), [__file__])
