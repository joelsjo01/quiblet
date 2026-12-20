"""Standalone content checker. The screen also rejects every truncated generation."""

import json
from pathlib import Path
import re
import sys


def _unique(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("Duplicate field")
    return result


def _invalid(value):
    raise ValueError(value)


def _json(text):
    return json.loads(text, object_pairs_hook=_unique, parse_constant=_invalid)


def _strict(x, y):
    if type(x) is not type(y):
        return False
    if isinstance(x, list):
        return len(x) == len(y) and all(_strict(i, j) for i, j in zip(x, y))
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(_strict(x[k], y[k]) for k in x)
    return x == y


def _plain(text):
    text = text.strip().casefold().removesuffix(".").strip()
    for symbol in ("**", "`", '"', "'"):
        if len(text) > 2 * len(symbol) and text.startswith(symbol) and text.endswith(symbol):
            text = text[len(symbol) : -len(symbol)].strip()
    return text


def _short(text):
    # Reject arbitrary mentions, contradictions, alternatives and bare negations.
    return _plain(
        re.sub(
            r"^(?:(?:the |my )?(?:correct )?(?:answer|result|choice|value|label|intent)"
            r"(?: is\s+|\s*[:=]\s*)|(?:i choose|it is|it's)\s+)",
            "",
            text.strip(),
            flags=re.I,
        )
    )


def _integer(text, target, prefix=""):
    # Accept only the requested integer or the same equation with its result.
    # Equivalent multiplication and minus glyphs are common across tokenizers.
    if type(target) is not int:
        raise ValueError("Expected integer")
    value = _short(text).replace("−", "-")
    match = re.fullmatch(prefix + r"([+-]?[0-9]{1,14})", value)
    return dict(valid=bool(match), correct=bool(match and int(match[1]) == target))


def grade(expected, answer):
    text = answer.strip() if isinstance(answer, str) else ""
    if not text:
        return dict(valid=False, correct=False)
    if isinstance(expected, str):
        return dict(valid=True, correct=text == expected)
    if isinstance(expected, list):
        if not expected or any(type(x) is not str or not x for x in expected):
            raise ValueError("Expected complete alternative strings")
        return dict(valid=True, correct=text in expected)
    if set(expected) == {"text"}:
        return dict(valid=True, correct=_plain(text) == _plain(expected["text"]))
    if set(expected) == {"pair"}:
        pair = expected["pair"]
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or not all(type(x) is str and x.strip() for x in pair)
        ):
            raise ValueError("Expected two nonempty names")
        a, b = [re.escape(_plain(x)) for x in pair]
        pattern = rf"{a}(?:\s*[,、，&/：:–—-]\s*|\s+and\s+|\s+){b}"
        value = _plain(text.removeprefix("- ")).removesuffix("。")
        return dict(valid=True, correct=bool(re.fullmatch(pattern, value)))
    if set(expected) == {"number"}:
        return _integer(text, expected["number"])
    if set(expected) == {"choice", "options"}:
        if not isinstance(expected["options"], list) or not all(
            isinstance(o, str) for o in expected["options"]
        ):
            raise ValueError("Expected complete choices")
        options = [_plain(o) for o in expected["options"]]
        target = _plain(expected["choice"])
        if len(set(options)) != len(options) or len(options) < 2 or not all(options) or target not in options:
            raise ValueError("Ambiguous choices")
        value = _short(text)
        return dict(valid=value in options, correct=value == target)
    if set(expected) == {"equation", "result"}:
        a, op, b = expected["equation"]
        if (
            type(a) is not int
            or type(b) is not int
            or type(expected["result"]) is not int
            or {"+": a + b, "-": a - b, "*": a * b}.get(op) != expected["result"]
        ):
            raise ValueError("Wrong equation")
        symbol = "[*×x]" if op == "*" else re.escape(op)
        return _integer(text, expected["result"], rf"(?:{a}\s*{symbol}\s*{b}\s*=\s*)?")
    if set(expected) == {"fenced_json"}:
        expected = expected["fenced_json"]
        match = re.fullmatch(r"```json[ \t]*\r?\n(.+?)\r?\n```", text, flags=re.DOTALL)
        if match:
            text = match[1]
    if set(expected) == {"name", "arguments"}:
        match = re.fullmatch(r"<tool_call>\s*(.*?)\s*</tool_call>", text, flags=re.DOTALL)
        if match:
            text = match[1]
    try:
        value = _json(text)
        return dict(valid=isinstance(value, dict), correct=_strict(expected, value))
    except (ValueError, RecursionError):
        return dict(valid=False, correct=False)


def main():
    questions = {}
    for line in Path(__file__).with_name("inputs.jsonl").read_text().splitlines():
        row = _json(line)
        if row["id"] in questions:
            raise ValueError("Repeated input ID")
        questions[row["id"]] = row["task"], row["expected"]
    for line in sys.stdin:
        request = _json(line)
        task, expected = questions[request["id"]]
        print(json.dumps({"id": request["id"], "task": task, **grade(expected, request["answer"])}))


if __name__ == "__main__":
    main()
