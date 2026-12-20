"""Reproduce the two released home automation chat interfaces on fresh simulated requests.

The six functions are text schemas only. No generated model output is executed.
Both model cards use the Distil Labs tool schema. SmolLM2 embeds it in one
system message, while Qwen3 receives a system message and native tools.
"""

import ast
import hashlib
import json
import random
from functools import cache
from pathlib import Path

from quiblet.cases import digest, read_json, write_json
from quiblet.research_workspace import copy_asset
from tools import domain_sources as domain, domain_tasks, fetch_specialization as fetch, staging

CARDS = domain.MODELS.parent / "benchmarks/home-cards"
PINS = {
    "home-qwen": dict(bytes=8307, sha256="134a75ba32b1519374569931171856288043e82b942de9f66cf89447b9bfba43"),
    "home-smol": dict(bytes=7434, sha256="0bc22b7805af18d9bb2edf60fb06d6ae5b4ae43bc1b32634c2d6ba16a083a0a7"),
}
SLUGS = tuple(PINS)
REQUEST = "[Home request]\n"
TEMPLATE = "chat_template.jinja"


def _card(slug, download):
    """Parse only the first Python example. Never run imported model code."""
    path = CARDS / (slug + ".md")
    if download:
        pin = domain._sources()[slug]
        url = f"https://huggingface.co/{pin['source']}/resolve/{pin['revision']}/README.md"
        fetch.fetch_file(path, url, PINS[slug])
    else:
        fetch._verify(path, PINS[slug])
    example = path.read_text().split("```python", 1)[1].split("```", 1)[0]
    return {
        stmt.targets[0].id: stmt.value for stmt in ast.parse(example).body if isinstance(stmt, ast.Assign)
    }


def _interface(slug, download=False):
    primary = _card("home-qwen", download)
    system = ast.literal_eval(primary["messages"])[0]["content"]
    tools = ast.literal_eval(primary["TOOLS"])
    if slug == "home-smol":
        # The published expression joins the serialized tools with newlines.
        expr = _card("home-smol", download)["system"]
        system += ast.literal_eval(expr.left.left.right)
        system += "\n".join(json.dumps(t) for t in tools) + ast.literal_eval(expr.right)
        tools = None
    return system, tools


def _template(system, tools):
    # The catalog passes a single user message. Ordinary controls go through
    # the original template unchanged and never receive home instructions.
    prefix = json.dumps(REQUEST)
    setup = "{%- set tools = " + json.dumps(tools) + " -%}" if tools else ""
    return (
        "{%- if messages|length == 1 and messages[0].role == 'user' and "
        "messages[0].content.startswith(" + prefix + ") -%}"
        "{%- set messages = [{'role':'system','content':" + json.dumps(system) + "},"
        "{'role':'user','content':messages[0].content["
        + str(len(REQUEST))
        + ":]}] -%}"
        + setup
        + "{%- endif -%}"
    )


def models(slug, *, download=False, rows=None):
    if slug not in SLUGS:
        raise ValueError("Unknown smart home model")
    system, tools = _interface(slug, download)
    prefix = _template(system, tools)
    result = {}
    for role, name in domain.models(slug, download=download).items():
        source = Path(name)
        folder = source.with_name(source.name + "-home")
        original = read_json(source / fetch.RECEIPT)
        template = (prefix + (source / TEMPLATE).read_text()).encode()
        spec = dict(bytes=len(template), sha256=hashlib.sha256(template).hexdigest())
        expected = dict(
            original,
            files={**original["files"], TEMPLATE: spec},
            interface=slug,
            interface_source_sha256=digest(source / fetch.RECEIPT),
        )
        with staging.cached_stage(folder, fetch.verify_receipt, expected) as stage:
            if stage:
                stage.mkdir()
                for item in original["files"]:
                    if item != TEMPLATE:
                        copy_asset(source / item, stage / item)
                (stage / TEMPLATE).write_bytes(template)
                write_json(stage / fetch.RECEIPT, expected)
        result[role] = str(folder)
    if rows is not None:
        pins = domain._sources()
        encoders = staging.tokenizers(
            [domain._raw(pins[domain.PARENTS[slug]]), domain._raw(pins[slug]), *result.values()]
        )
        _verify_prompts(encoders, rows, system, tools)
    return result


def _verify_prompts(encoders, rows, system, tools):
    for text in staging.prompts(rows):
        user = text.removeprefix(REQUEST)
        if not user.strip() or REQUEST in user or "<|" in user:
            raise ValueError("Invalid smart home conversation")
        messages = [{"role": "user", "content": user}]
        options = dict(enable_thinking=False) if tools else {}
        if text.startswith(REQUEST):
            messages.insert(0, {"role": "system", "content": system})
            if tools:
                options["tools"] = tools
        staging.matching_tokens(encoders, text, native=messages, options=options)


_REQUESTS = (
    "Please {}.",
    "Could you {}?",
    "I need you to {}.",
    "Can you {}?",
    "Would you please {}?",
    "I would like you to {}.",
    "Right now, {}.",
)
_FORMS = {
    "toggle_lights": (
        "turn {state} the {room} lights",
        "switch the {room} lights {state}",
        "set the lights in the {room} to {state}",
        "turn the lights {state} in the {room}",
        "switch {state} the lights in the {room}",
        "set the {room} lights to {state}",
    ),
    "set_thermostat": (
        "set the thermostat to {temperature} in {mode} mode",
        "use {mode} mode at {temperature} degrees on the thermostat",
        "put the thermostat in {mode} mode at {temperature} degrees",
        "set a target of {temperature} degrees with the thermostat in {mode} mode",
        "change the thermostat to {mode} mode and {temperature} degrees",
        "set the thermostat to {temperature} degrees Fahrenheit using {mode} mode",
    ),
    "lock_door": (
        "{state} the {door} door",
        "{state} the {door} door remotely",
        "{state} the door at the {door}",
        "{state} my {door} door",
        "{state} our {door} door",
        "{state} the {door} door for me",
    ),
    "get_device_status": (
        "check the status of {device} in the {room}",
        "report the current state of {device} in the {room}",
        "tell me the status of {device} in the {room}",
        "look up the state of {device} in the {room}",
        "get the status of {device} in the {room}",
        "show me the state of {device} in the {room}",
    ),
    "set_scene": (
        "activate the {scene} scene",
        "start the {scene} scene",
        "switch to the {scene} scene",
        "trigger the {scene} scene",
        "run the {scene} scene",
        "enable the {scene} scene",
    ),
}


@cache
def _requests():
    choices = {name: [] for name in _FORMS}
    for _, name, args in domain_tasks._commands():
        if name in choices:
            choices[name].append(args)
    rng = random.Random("home-requests-v1")
    forms = [(i, request) for request in _REQUESTS for i in range(6)]
    rng.shuffle(forms)
    items = []
    for index, (form, request) in enumerate(forms):
        block = []
        for name, count in zip(_FORMS, (6, 6, 4, 4, 4), strict=True):
            options = choices[name]
            if index == 0:
                rng.shuffle(options)
            for j in range(count):
                args = options[(index * count + j) % len(options)]
                fields = {k: str(v).replace("_", " ") for k, v in args.items()}
                if name == "get_device_status":
                    fields["device"] = {
                        "all": "all devices",
                        "thermostat": "the thermostat",
                        "lights": "the lights",
                    }[args["device_type"]]
                text = request.format(_FORMS[name][form].format(**fields))
                block.append((REQUEST + text, name, args))
        rng.shuffle(block)
        items.extend(block)
    return items


def example(slug, index):
    """One clearly requested simulated action. Each 24-item block uses a different phrasing."""
    if slug not in SLUGS or type(index) is not int or not 0 <= index < 504:
        raise ValueError("Invalid home request or index")
    text, name, args = _requests()[index + 504 * SLUGS.index(slug)]
    return text, dict(name=name, arguments=args.copy())
