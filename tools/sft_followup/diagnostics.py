"""Teacher-forced training diagnostics. A header preference is not an executed test."""

import math
from statistics import fmean

# Pinned Bonsai 2.5 tokenizer.json (87a7830d63fc). BPE fuses '=test' into one
# token, while the other four teacher actions have a separate '=' token.
_PREFIX = (248058, 198, 27, 1628)  # <tool_call>\n<function
_TEST = 51742
_NAMES = {12305: "python", 4775: "write", 28321: "remember", 29166: "finish"}


def selection(labels):
    """Return the action and exclusive end of the branch in unmasked labels[4:stop]."""
    if tuple(labels[:4]) == _PREFIX:
        if tuple(labels[4:6]) == (_TEST, 29):
            return "test", 5
        if len(labels) >= 7 and labels[4] == 28 and labels[5] in _NAMES and labels[6] == 29:
            return _NAMES[labels[5]], 6
    raise ValueError("Unexpected Bonsai teacher action header")


def _summary(rows):
    positives = [r for r in rows if r["action"] == "test"]
    negatives = [r for r in rows if r["action"] != "test"]
    if not positives or not negatives:
        raise ValueError("Expected both test and non-test decisions")
    return dict(
        positives=len(positives),
        negatives=len(negatives),
        hits=sum(r["top_token"] == _TEST for r in positives),
        false_positives=sum(r["top_token"] == _TEST for r in negatives),
        positive_mean_margin=fmean(r["test_margin"] for r in positives),
        negative_mean_margin=fmean(r["test_margin"] for r in negatives),
    )


def score(tail, params, items, dims, choices, chunk):
    """Rescore original per-token weights and raw logits before any sampling filters."""
    import mlx.core as mx

    from quiblet.learning.adapter import token_logp
    from quiblet.learning.update import feature_rows

    loss = mx.array(0.0)
    rows, odds = [], {}
    for i, item in enumerate(items):
        labels = item["tokens"]
        action, stop = selection(labels)
        choice = choices.get(str(i))
        if choice and (
            action != "finish"
            or not stop < choice["offset"] < len(labels)
            or labels[choice["offset"]] != choice["target"]
            or {choice["target"], choice["other"]} != {15, 16}  # 0 or 1
        ):
            raise ValueError("Changed repair choice labels")
        data = feature_rows(item, dims.hidden_size, dims.vocab_size, False)
        top = []
        margin = None
        for start in range(0, len(labels), chunk):
            part = slice(start, start + chunk)
            ids = data["tokens"][part]
            logits = tail(params, data["h"][part])
            loss = loss - item["weight"] * token_logp(logits, ids).sum()
            mx.eval(loss)
            end = start + len(ids)
            for position in range(max(start, 4), min(end, stop)):
                scores = logits[position - start]
                top.append(scores.argmax().item())
                if position == 4:
                    rival = max(scores[:_TEST].max().item(), scores[_TEST + 1 :].max().item())
                    margin = scores[_TEST].item() - rival
            if choice and start <= choice["offset"] < end:
                scores = logits[choice["offset"] - start]
                odds[choice["case"]] = scores[choice["target"]].item() - scores[choice["other"]].item()
        if margin is None or not math.isfinite(margin):
            raise ValueError("Missing or non-finite test margin")
        rows.append(
            dict(
                case=item["case"],
                action=action,
                target=labels[4],
                top_token=top[0],
                test_margin=margin,
                branch_top1=top == list(labels[4:stop]),
            )
        )
    if len(odds) != len(choices) or not all(map(math.isfinite, [loss.item(), *odds.values()])):
        raise ValueError("Incomplete or non-finite training diagnostics")
    return dict(loss=loss.item(), rows=rows, test=_summary(rows), choice_log_odds=odds)
