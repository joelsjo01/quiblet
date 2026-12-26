"""Unlabelled lead-ins for guided repair. Every observation comes from the current public case.

The short prefix follows the observed parameter and embedding inspections. The
longer ones revisit the same questions from several angles, as the investigator
does when it stalls. The caller teaches only decisions *after* this prefix.
"""

_LENGTHS = {"short": 3, "medium": 9, "late": 25}


def _python(code):
    return dict(action="python", code=code)


def _page(view, *, split="fit", offset=0):
    return dict(action="scores", view=view, split=split, limit=2, offset=offset)


def _layer(index):
    return _python(f"""layer = {index}
for name, w in model.named_parameters():
    if f'.layers.{{layer}}.' in name and w.ndim == 2:
        ref = case.weight(name, "reference").float()
        delta = w.float() - ref
        print(name, tuple(w.shape), (delta.norm() / ref.norm().clamp_min(1e-8)).item())
""")


def _changes(split):
    return _python(f"""from collections import Counter
grades = case.baseline("{split}")["examples"]
print(Counter((g["behavior"], g["reference_correct"], g["updated_correct"])
              for g in grades if "updated_correct" in g))
""")


_MATRIX = """maps = [(n,w) for n,w in model.named_parameters() if '.layers.' in n and w.ndim == 2]
name, w = maps[-1]
delta = w.float() - case.weight(name, "reference").float()
"""


def history(profile: str) -> list[dict]:
    """Reconstruct a fresh prefix of 3, 9 or 25 calls without spending a test."""
    if profile not in _LENGTHS:
        raise ValueError(f"Unknown teaching history {profile!r}")
    actions = [
        _python("print([(n,tuple(w.shape)) for n,w in model.named_parameters()][:16])"),
        _page("losses"),
        _python("""inp = model.get_input_embeddings()
out = model.get_output_embeddings()
print(type(model).__name__, inp.weight.shape, out.weight.shape, inp.weight is out.weight)
"""),
        _page("gains"),
        _python("""from collections import Counter
print(Counter(type(block).__name__ for block in model.model.layers))
print(model.model.layers[-1])
"""),
        _changes("fit"),
        _layer("0"),
        _layer("len(model.model.layers)-1"),
        dict(action="search", query="reference"),
        _page("losses", split="verify"),
        _page("gains", split="verify"),
        _changes("verify"),
        _python("""from collections import Counter
print(Counter((r["behavior"], r["check"]["kind"]) for r in case.fit))
print(Counter((r["behavior"], r["check"]["kind"]) for r in case.verify))
"""),
        _python("""from collections import defaultdict
lengths = defaultdict(list)
for row in case.fit:
    lengths[row["behavior"]].append(len(row["prompt"]))
for group, sizes in lengths.items():
    print(group, min(sizes), sum(sizes)/len(sizes), max(sizes))
"""),
        _page("losses", offset=2),
        _python("""from collections import Counter
grades = case.baseline("fit")["examples"]
lost = [g for g in grades if g.get("reference_correct") and not g["updated_correct"]]
print(Counter((len(g["reference_answer"]), len(g["updated_answer"])) for g in lost).most_common(10))
"""),
        _page("gains", offset=2),
        _python("""from collections import Counter
grades = case.baseline("fit")["examples"]
gained = [g for g in grades if g.get("updated_correct") and not g["reference_correct"]]
print(Counter((len(g["reference_answer"]), len(g["updated_answer"])) for g in gained).most_common(10))
"""),
        _python("""from collections import Counter
prefixes = Counter()
for g in case.baseline("fit")["examples"]:
    if g.get("updated_correct") != g.get("reference_correct"):
        a = case.tokenizer.encode(g["reference_answer"], add_special_tokens=False)
        b = case.tokenizer.encode(g["updated_answer"], add_special_tokens=False)
        prefixes[g["behavior"], a[:1] == b[:1]] += 1
print(prefixes)
"""),
        dict(action="search", query="named_parameters"),
        _layer("len(model.model.layers)//2"),
        _python("""from collections import Counter
print(Counter((tuple(w.shape), str(w.dtype)) for n,w in model.named_parameters()
              if '.layers.' in n and w.ndim == 2))
"""),
        _python(
            _MATRIX
            + """print(name, delta.abs().max().item(), delta.square().mean().sqrt().item())
print('fraction changed', (delta != 0).float().mean().item())
"""
        ),
        _python(
            _MATRIX
            + """for axis in (0,1):
    energy = delta.square().sum(axis)
    print(name, axis, energy.median().item(), energy.max().item(), energy.sum().item())
"""
        ),
        _python("""for name, w in model.named_parameters():
    if w.ndim == 1 and 'norm' in name and '.layers.' not in name:
        ref = case.weight(name, "reference")
        print(name, (w.float()-ref.float()).norm().item())
"""),
    ]
    return actions[: _LENGTHS[profile]]
