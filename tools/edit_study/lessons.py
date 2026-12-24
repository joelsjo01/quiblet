"""Public edit comparisons chosen from the twelve-case teaching collection.

These are scripts to run again under the new contract. No historical grade
enters a prompt or substitutes for fresh independent verification.
"""

import json
from textwrap import indent

from quiblet.cases import verified_bytes
from quiblet.learning import cases as registry
from tools.feedback_screen.inputs import CASE_IDS, REGISTRATION
from tools.paired_sft import pilot

# Keep large specialist updates. The cutoff is local to each weight matrix.
_SPARSE = """for name, weight in model.named_parameters():
    ref = case.weight(name, "reference")
    change = (weight.float() - ref.float()).abs()
    rms = change.square().mean().sqrt()
    weight.copy_(torch.where(change > 2 * rms, weight, ref))
"""

_KEEP_ATTENTION = """for name, weight in model.named_parameters():
    if ".self_attn." not in name:
        weight.copy_(case.weight(name, "reference"))
"""

_DEPTH = """import re
last = len(model.model.layers) - 1
for name, weight in model.named_parameters():
    match = re.search(r"(?:^|\\.)layers\\.(\\d+)\\.", name)
    if match:
        alpha = 0.2 + 0.7 * int(match[1]) / last
        ref = case.weight(name, "reference")
        weight.copy_(torch.lerp(weight.float(), ref.float(), alpha))
"""


def _blend(alpha):
    return f"""for name, weight in model.named_parameters():
    ref = case.weight(name, "reference")
    weight.copy_(torch.lerp(weight.float(), ref.float(), {alpha}))
"""


# In-place versions of the two Qwen3 teaching programs in
# tools/repair_programs/residual.py and tools/diversity_programs/margin.py.
_FIRST_ERROR = """top = head(output).argmax(1)
wrong = (top != target).nonzero().flatten()
if len(wrong):
    i = wrong[0].item()
    d = (head.weight[target[i]] - head.weight[top[i]]) * norm.weight
    gap = 2 * h[i].square().mean().sqrt() - d @ h[i]
    delta[i] = d * (gap / (d @ d).clamp_min(1e-8))
    x, delta = x[:i+1], delta[:i+1]"""

_MARGIN = """ids = head(output).topk(8, dim=1).indices
directions = (head.weight[target][:, None, :] - head.weight[ids]) * norm.weight
margin = 3.0 * h.square().mean(1).sqrt()
for d in directions.unbind(1):
    gap = (margin - ((h + delta) * d).sum(1)).clamp_min(0)
    step = gap / d.square().sum(1).clamp_min(1e-8)
    delta.add_(d * step[:, None])"""


def _projection(*, margin):
    protect, recover, length, ridge = (12, 40, 48, 0.01) if margin else (8, 20, 64, 0.003)
    return f"""from collections import Counter
# Fit a small residual edit from public fit answers. Anchor correct completions.
model.float()
core = model.model
layer, norm = core.layers[-1].mlp.down_proj, core.norm
head = model.get_output_embeddings()
tok = case.tokenizer
counts, saved, data = Counter(), {{}}, []

def capture(module, args):
    saved[module] = args[0][0, -len(target):]

hooks = [part.register_forward_pre_hook(capture) for part in (layer, norm)]
try:
    for row, grade in zip(case.fit, case.baseline("fit")["examples"], strict=True):
        assert row["id"] == grade["id"]
        keep = grade["updated_correct"]
        key = row["behavior"], keep
        if not (keep or grade["reference_correct"]) or counts[key] >= ({protect} if keep else {recover}):
            continue
        prompt = tok.apply_chat_template([dict(role="user", content=row["prompt"])],
            add_generation_prompt=True, tokenize=True, date_string="26 Jul 2024", return_dict=False)
        answer = grade["updated_answer"] if keep else grade["reference_answer"]
        target = torch.tensor(tok.encode(answer, add_special_tokens=False) + [tok.eos_token_id])
        if len(prompt) > 512 or len(target) > {length}:
            continue
        counts[key] += 1
        inputs = torch.tensor([prompt + target[:-1].tolist()])
        output = core(inputs, use_cache=False).last_hidden_state[0, -len(target):]
        x, h = saved[layer], saved[norm]
        delta = torch.zeros_like(h)
        if not keep:
{indent(_MARGIN if margin else _FIRST_ERROR, "            ")}
        size = x.norm(dim=1, keepdim=True).clamp_min(1e-8)
        data.append((x / size, delta / size))
finally:
    for hook in hooks:
        hook.remove()

x, y = [torch.cat(parts) for parts in zip(*data)]
gram = x @ x.T
gram.diagonal().add_({ridge})
layer.weight.add_(torch.linalg.solve(gram, y).T @ x)
model.half()
"""


def _test(code):
    return dict(action="test", code=code)


def _finish(test):
    return dict(action="finish", test=test)


def lessons():
    """Choose from measured public alternatives. Offsets in exclude are context only."""
    # Stage a worse revision on Granite and a missing import on JP. Exclude
    # both actions from the loss, retaining their results in later prompts.
    rows = [
        (
            "train-granite-json",
            [
                _test(_blend(0.5)),
                _test(_SPARSE),
                dict(action="scores", test=1, split="verify", view="newly_wrong", limit=2),
                _finish(0),
            ],
            [1],
        ),
        (
            "train-orders",
            [
                dict(action="scores", view="gains", limit=2),
                _test(_KEEP_ATTENTION),
                _test(_SPARSE),
                _finish(1),
            ],
            [],
        ),
        (
            "train-jp-fields",
            [
                _test(_DEPTH.removeprefix("import re\n")),
                _test(_DEPTH),
                dict(action="scores", test=1, split="verify", view="newly_wrong", limit=2),
                _test(_blend(0.75)),
                _finish(2),
            ],
            [0],
        ),
        (
            "train-banking",
            [
                dict(action="scores", view="losses", limit=2),
                _test(_projection(margin=True)),
                _test(_blend(0.25)),
                _finish(0),
            ],
            [],
        ),
        (
            "train-fewnerd",
            [
                _test(_DEPTH),
                dict(action="scores", test=0, view="newly_wrong", limit=2),
                _test(_projection(margin=False)),
                _finish(1),
            ],
            [],
        ),
        (
            "train-evidence-judge-135",
            [
                # Reproduce the local student check's three reads under the
                # study clock. Train only on what the teacher does next.
                dict(action="scores", view="losses", split="fit", limit=8),
                dict(action="scores", split="verify", view="losses", limit=8),
                dict(action="scores", split="verify", view="gains", limit=8),
                _test(_blend(0.5)),
                _finish(0),
            ],
            [0, 1, 2],
        ),
    ]
    return [
        dict(
            id=f"teach-{i:02}",
            case=name,
            actions=actions,
            exclude=exclude,
            initial_error="NameError: name 're' is not defined" if name == "train-jp-fields" else None,
        )
        for i, (name, actions, exclude) in enumerate(rows, 1)
    ]


def cases():
    """Revalidate the complete original split before issuing any teaching case."""
    saved = json.loads(verified_bytes(pilot.OUTPUT / "registration.json", REGISTRATION))
    plan = registry.validate_plan(saved["plan"]["cases"])
    requested = [lesson["case"] for lesson in lessons()]
    train = {c["id"]: c for c in plan["cases"] if c["split"] == "train"}
    if (
        len(requested) != len(set(requested))
        or set(requested).intersection(CASE_IDS)
        or not set(requested) <= train.keys()
    ):
        raise ValueError("Expected distinct original training cases outside the comparison")
    return {name: train[name] for name in requested}
