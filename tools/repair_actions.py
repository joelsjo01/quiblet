"""READ examples for the record and constructed task generators."""

import ast
import json

# Keep all packages seen in the original SmolLM2 study out of future panels.
EXPOSED_PACKAGES = {
    "sympy",
    "networkx",
    "fsspec",
    "mpmath",
    "pydantic",
    "anyio",
    "Pygments",
    "numpy",
    "narwhals",
    "torch",
    "transformers",
}
_REQUEST = "Repair the malformed tool call and return only the corrected JSON.\nBroken reply:\n"


def read_payload(name, data):
    """Request the first public definition, leaving space for both quotes and EOS."""
    definitions = (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
    symbol = next(
        (
            node
            for node in ast.parse(data).body
            if isinstance(node, definitions) and not node.name.startswith("_")
        ),
        None,
    )
    if symbol is None:
        return None
    answer = {"action": "READ", "path": name, "offset": symbol.lineno - 1, "limit": 40}
    if len(json.dumps(answer).encode()) + 4 < 96:
        return answer


def repair_prompt(answer):
    damaged = json.dumps(answer).replace('"path"', "path").replace(', "limit"', ' "limit"')
    return _REQUEST + damaged


def copy_task(answer):
    obj = dict(answer, offset=str(answer["offset"]), limit=str(answer["limit"]))
    prompt = (
        "Copy the following JSON exactly. Preserve all types, including quoted numbers. "
        "Output only JSON.\n" + json.dumps(obj)
    )
    return prompt, obj
