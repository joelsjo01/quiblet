"""A fit-only continuation edit, tested in isolation from the broader projection."""

from tools import lesson_trials

# Preserve complete updated trajectories in classes where the reference
# starter already occurs on a stable answer. A target of zero change is a
# locality constraint, never positive supervision for a wrong response.
GUARDED = """from collections import Counter
from torch.nn.utils.rnn import pad_sequence
tok, core = case.tokenizer, model.model
layer, norm = core.layers[-1].mlp.down_proj, core.norm
head = model.get_output_embeddings()
rows = list(zip(case.fit, case.baseline("fit")["examples"], strict=True))
task = Counter(g["behavior"] for _, g in rows if g["reference_correct"]
               and not g["updated_correct"]).most_common(1)[0][0]
def encode(text):
    return tok.encode(text, add_special_tokens=False) + [tok.eos_token_id]
guard = {encode(g["reference_answer"])[0] for _,g in rows if g["behavior"] == task
         and g["updated_correct"] and g["reference_correct"]}

samples, counts = [], Counter()
for row, g in rows:
    assert row["id"] == g["id"]
    key = g["behavior"]
    a = encode(g["reference_answer"])
    keep = g["updated_correct"] or (key == task and a[0] in guard)
    if not keep and not (key == task and g["reference_correct"]):
        continue
    ans = encode(g["updated_answer"]) if keep else a
    if len(ans) > 48 or counts[key] >= (96 if key == task else 8):
        continue
    p = tok.apply_chat_template([dict(role="user",content=row["prompt"])],
        tools=row.get("tools"), tokenize=True, add_generation_prompt=True,
        date_string="26 Jul 2024", return_dict=False)
    if len(p) <= 384:
        samples.append((torch.tensor(p+ans[:-1]), ans, keep))
        counts[key] += 1
saved, data, hooks = {}, [], []
def capture(m, args):
    saved[m] = args[0][ii,jj].float()
try:
    for m in (layer, norm):
        hooks.append(m.register_forward_pre_hook(capture))
    for k in range(0, len(samples), 8):
        group = samples[k:k+8]
        ii, jj, words, keep = zip(*[(i,len(s)-len(a)+j,v,c)
            for i,(s,a,c) in enumerate(group) for j,v in enumerate(a)])
        ids = pad_sequence([s for s,_,_ in group], batch_first=True)
        out = core(ids,use_cache=False).last_hidden_state[ii,jj]
        x,h = saved[layer], saved[norm]
        target = head.weight[list(words)].float()
        y = torch.zeros_like(h)
        for rival in head(out).topk(4).indices.T:
            d = (target - head.weight[rival].float()) * norm.weight.float()
            gap = (2.5*h.square().mean(1).sqrt()-((h+y)*d).sum(1)).clamp_min(0)
            y += d * (gap / d.square().sum(1).clamp_min(1e-8))[:,None]
        y[torch.tensor(keep)] = 0
        size = x.norm(dim=1,keepdim=True).clamp_min(1e-8)
        data.append((x/size,y/size))
finally:
    for hook in hooks:
        hook.remove()
x,y = [torch.cat(parts) for parts in zip(*data)]
assert y.any()
gram = x @ x.T
gram.diagonal().add_(.001)
layer.weight.copy_(layer.weight.float()+torch.linalg.solve(gram,y).T @ x)
"""


def jobs():
    return [
        lesson_trials.lesson(
            "train-search-query-gen-360", "guarded_margin", GUARDED, [dict(action="scores", view="summary")]
        )
    ]


if __name__ == "__main__":
    lesson_trials.collect("guarded", 5301, lambda _: jobs(), [__file__])
