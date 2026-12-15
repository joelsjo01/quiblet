"""Answer contracts for Quiblet's labeled checkpoint cases, shared with their public lab."""

from decimal import Decimal
from fractions import Fraction
from functools import lru_cache
import json
import re


_FINAL = re.compile(r"(?:final\s+)?answer:\s*(.*)", re.IGNORECASE)
_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d{1,3})?"
_RATIO = re.compile(rf"({_NUMBER})(?:\s*/\s*({_NUMBER}))?")
_LATEX_FRAC = re.compile(r"\\(?:d?frac)\{([^{}]+)\}\{([^{}]+)\}")


def _number(value):
    value = value.strip().strip("$").strip().replace("−", "-")
    if value.startswith(r"\boxed{") and value.endswith("}"):
        value = value[7:-1].strip()
    if fraction := _LATEX_FRAC.fullmatch(value):
        value = "/".join(fraction.groups())
    match = _RATIO.fullmatch(value)
    if not match or len(value) > 128:
        raise ValueError("Expected a numeric answer")
    return Fraction(match[1]) / (Fraction(match[2]) if match[2] is not None else 1)


def _numeric_answer(text, check):
    lines = [line.strip().strip("*").strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return False

    def parse(line):
        value = match[1].strip().strip("*").strip() if (match := _FINAL.fullmatch(line)) else line
        if check.get("units"):
            unit = next((u for u in sorted(check["units"], key=len, reverse=True) if value.endswith(" " + u)), None)
            if unit is None:
                raise ValueError("Missing accepted unit")
            value = value[:-len(unit)].strip()
        return _number(value)

    expected = _number(check["answer"])
    final = parse(lines[-1])
    tolerance = max(_number(check.get("absolute_tolerance", "0")),
                    abs(expected) * _number(check.get("relative_tolerance", "0")))
    return abs(final - expected) <= tolerance and all(
        parse(line) == final for line in lines[:-1] if _FINAL.fullmatch(line))


def _object(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return value


def _bad_constant(value):
    raise ValueError(f"Invalid JSON constant: {value}")


_DECODER = json.JSONDecoder(parse_float=Decimal, parse_constant=_bad_constant, object_pairs_hook=_object)


def _json(text):
    return _DECODER.decode(text)


def _same_json(a, b):
    if type(b) in (int, Decimal):
        return type(a) in (int, Decimal) and a == b
    if type(a) != type(b):
        return False
    if isinstance(b, dict):
        return a.keys() == b.keys() and all(_same_json(a[key], value) for key, value in b.items())
    if isinstance(b, list):
        return len(a) == len(b) and all(_same_json(x, y) for x, y in zip(a, b))
    return a == b


@lru_cache(maxsize=1)
def _validator_type():
    from jsonschema import Draft202012Validator, validators

    # JSON integers include 1.0. Keep fractional values exact while checking them.
    def integer(checker, value):
        return type(value) is int or isinstance(value, Decimal) and value == value.to_integral_value()

    return validators.extend(Draft202012Validator,
        type_checker=Draft202012Validator.TYPE_CHECKER.redefine("integer", integer))


@lru_cache(maxsize=128)
def _schema_validator(serialized):
    from jsonschema.exceptions import SchemaError
    from referencing import Registry
    from referencing.exceptions import Unresolvable
    from referencing.jsonschema import DRAFT202012

    schema = _json(serialized)
    validator_type = _validator_type()
    try:
        validator_type.check_schema(schema)
    except SchemaError as error:
        raise ValueError("Invalid draft 2020-12 schema: " + error.message) from error
    registry = Registry()  # No retrieval function, including for file: and https: URLs.
    resource = DRAFT202012.create_resource(schema)
    pending = [(resource, registry.resolver_with_root(resource))]
    while pending:
        item, resolver = pending.pop()
        value = item.contents
        if isinstance(value, bool):
            continue
        if "$schema" in value and value["$schema"] != "https://json-schema.org/draft/2020-12/schema":
            raise ValueError("Only JSON Schema draft 2020-12 is supported")
        for keyword in ("$ref", "$dynamicRef"):
            if keyword in value:
                ref = value[keyword]
                if not ref.startswith("#"):
                    raise ValueError("Schemas may reference only local fragments")
                try:
                    resolver.lookup(ref)
                except Unresolvable as error:
                    raise ValueError(f"Unresolved schema reference {ref}") from error
        pending.extend((child, resolver.in_subresource(child)) for child in item.subresources())
    return validator_type(schema, registry=registry)


def _schema(value):
    return _schema_validator(json.dumps(value, sort_keys=True, allow_nan=False))


def _call(value):
    return (isinstance(value, dict) and set(value) == {"name", "parameters"}
            and isinstance(value["name"], str) and bool(value["name"].strip())
            and isinstance(value["parameters"], dict))


def validate_tools(tools, calls=()):
    if not isinstance(tools, list):
        raise ValueError("A tools field must be a list of function definitions")
    definitions = {}
    for tool in tools:
        if not isinstance(tool, dict):
            raise ValueError("Expected a function definition")
        if tool.get("type") == "function":
            tool = tool.get("function")
        if (not isinstance(tool, dict) or not isinstance(tool.get("name"), str)
                or not tool["name"].strip() or tool["name"] in definitions or "parameters" not in tool):
            raise ValueError("Each function needs a unique name and a parameters schema")
        definitions[tool["name"]] = _schema(tool["parameters"])
    for call in calls:
        if (call["name"] not in definitions or not definitions[call["name"]].is_valid(
                _json(json.dumps(call["parameters"], allow_nan=False)))):
            raise ValueError("Expected call must match an offered function and its argument schema")


def _calls(text):
    # Llama emits an object, an array, or several objects separated by ';' or ','.
    # Parse each complete value, so delimiters inside string arguments remain data.
    text = text.strip()
    value, end = _DECODER.raw_decode(text)
    if isinstance(value, list):
        return value if not text[end:].strip() and all(_call(call) for call in value) else None
    calls = []
    while _call(value):
        calls.append(value)
        rest = text[end:].lstrip()
        if not rest:
            return calls
        if rest[0] not in ";,":
            break
        text = rest[1:].lstrip()
        value, end = _DECODER.raw_decode(text)
    return None


def validate(check):
    kind = check.get("kind")
    fields = set(check) - {"kind"}
    if kind == "exact" and fields == {"answers"}:
        answers = check["answers"]
        if isinstance(answers, list) and answers and all(isinstance(a, str) and a.strip() for a in answers):
            return
    if kind == "number" and {"answer"} <= fields <= {"answer", "units", "absolute_tolerance", "relative_tolerance"}:
        units = check.get("units", [])
        if (isinstance(units, list) and all(isinstance(u, str) and u and u.strip() == u for u in units)
                and all(_number(check.get(k, "0")) >= 0 for k in ("absolute_tolerance", "relative_tolerance"))):
            _number(check["answer"])
            return
    if kind == "json":
        if fields == {"answer_json"} and isinstance(check["answer_json"], str):
            _json(check["answer_json"])
            return
        if fields == {"answer"}:
            json.dumps(check["answer"], allow_nan=False)
            return
    if kind == "json_schema" and fields == {"schema"}:
        _schema(check["schema"])
        return
    if (kind == "tool_calls" and fields == {"calls"}
            and isinstance(check["calls"], list) and all(map(_call, check["calls"]))):
        json.dumps(check["calls"], allow_nan=False)
        return
    raise ValueError("Invalid causal answer contract; expected exact, number, json, json_schema or tool_calls")


def correct(check, text):
    try:
        if check["kind"] == "exact":
            return text.strip() in check["answers"]
        if check["kind"] == "number":
            return _numeric_answer(text, check)
        if check["kind"] == "json":
            expected = check["answer_json"] if "answer_json" in check else json.dumps(check["answer"])
            return _same_json(_json(text), _json(expected))
        if check["kind"] == "json_schema":
            return _schema(check["schema"]).is_valid(_json(text))
        if check["kind"] == "tool_calls":
            remaining = _calls(text)
            if remaining is None or len(remaining) != len(check["calls"]):
                return False
            for expected in _json(json.dumps(check["calls"])):
                match = next((i for i, call in enumerate(remaining) if _same_json(call, expected)), None)
                if match is None:
                    return False
                remaining.pop(match)
            return True
    except (ArithmeticError, ValueError, RecursionError):
        return False
    raise ValueError("Unknown causal answer contract")
