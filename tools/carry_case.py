"""Confirm a discovered arithmetic tradeoff before attempting an offline repair."""

import hashlib
import json
import random
import shutil
from collections import Counter, defaultdict

from quiblet.cases import digest, publish_json, read_json, write_json
from quiblet.supervision import fingerprint
from tools import (
    arithmetic,
    arithmetic_screen as discovery,
    catalog_endpoints,
    catalog_inputs,
    fetch_specialization as fetch,
    grade_boxes,
    staging,
)

SEED = 2026121801
DATE = staging.DATE
DISCOVERY_FAMILIES = "ea95d7ab91dbb232dea364b77d066a22b8f84fb4f2dc0e279ba880ae9d784e21"
LABELS = dict(
    id="train-carry",
    kind="natural",
    family="qwen3",
    lineage="qwen3-06b",
    mechanism="multiplication-grpo",
    split="train",
)
SIZES = dict(products=224, sums_a=224, sums_b=320, differences=384)
CONTRACT = catalog_inputs.contract(
    "products", loss_limits={"sums_a": 0.15}, guard_floors={"sums_b": 0.60, "differences": 0.60}
)


def exclusions():
    blocked = arithmetic.exclusions(discovery.OPERANDS)
    families = {r["family"] for r in arithmetic.questions(blocked)}
    if fingerprint(sorted(families)) != DISCOVERY_FAMILIES:
        raise ValueError("The original discovery operands changed")
    return blocked | {tuple(map(int, key.split("-"))) for key in families}


def _development(family):
    # Mirror checkpoint_screen.freeze so sizes denote actually measured questions.
    lottery = hashlib.sha256(("quiblet-dev-v1/arithmetic/" + family).encode()).digest()
    return int.from_bytes(lottery[:4], "big") % 3 == 0


def panels(excluded):
    rng = random.Random(SEED)
    used = set(excluded)
    result = {"public": [], "independent": []}
    for rows in result.values():
        for task, size in SIZES.items():
            counts = Counter()
            while counts.total() < 2 * size:
                a, b = rng.sample(range(100, 1000), 2)
                pair = tuple(sorted((a, b)))
                if pair in used:
                    continue
                family = fingerprint(["operands", *pair])[:24]
                dev = _development(family)
                if counts[dev] >= size:
                    continue
                if task == "products":
                    op, expected = "*", a * b
                elif task == "differences":
                    a, b = pair if counts[dev] % 2 else pair[::-1]
                    op, expected = "-", a - b
                else:
                    if (
                        a % 10 + b % 10 >= 10
                        or a % 100 + b % 100 >= 100
                        or (a + b >= 1000) != (task == "sums_a")
                    ):
                        continue
                    op, expected = "+", a + b
                counts[dev] += 1
                used.add(pair)
                messages = arithmetic.messages(dict(style="boxed", expression=f"{a} {op} {b}"))
                rows.append(
                    dict(
                        id="item-" + family,
                        family=family,
                        task=task,
                        prompt=messages[1]["content"],
                        expected=expected,
                    )
                )
        rng.shuffle(rows)
    return result


def _models(stage, rows):
    """Adapt only the chat template to the catalog's one-user-message interface."""
    from transformers import AutoTokenizer

    system = arithmetic.messages(dict(style="boxed", expression=""))[0]
    prefix = "{% set enable_thinking = false %}{% set messages = [" + json.dumps(system) + "] + messages %}"
    encoders, derived = [], []
    for role, pin in read_json(fetch.ARITHMETIC)["models"].items():
        source = discovery.MODELS / pin["source"].split("/")[-1]
        fetch.verify_receipt(source, pin)
        encoder = AutoTokenizer.from_pretrained(source, local_files_only=True)
        encoders.append(encoder)
        target = stage / "models" / role
        target.mkdir(parents=True)
        for name in pin["files"]:
            shutil.copyfile(source / name, target / name)
        config = target / "tokenizer_config.json"
        settings = read_json(config)
        settings.pop("chat_template", None)
        write_json(config, settings)
        (target / "chat_template.jinja").write_text(prefix + encoder.chat_template)
        files = staging.files(target)
        for name, spec in pin["files"].items():
            if name not in ("tokenizer_config.json", "chat_template.jinja") and files[name] != spec:
                raise ValueError("Checkpoint changed during staging")
        publish_json(
            target / fetch.RECEIPT,
            {
                **pin,
                "files": files,
                "derived_from": digest(source / fetch.RECEIPT),
                "system": system,
                "enable_thinking": False,
            },
        )
        derived.append(AutoTokenizer.from_pretrained(target, local_files_only=True))
    if (
        derived[0].chat_template != derived[1].chat_template
        or derived[0].get_vocab() != derived[1].get_vocab()
    ):
        raise ValueError("Different staged templates or vocabularies")

    def render(messages):
        ids = discovery._render(encoders, [system, *messages], DATE)
        if staging.matching_tokens(derived, messages[0]["content"]) != ids:
            raise ValueError("Changed non-thinking prompt")
        return ids

    return staging.distinct_prompts(rows, render)


def _panels():
    fetch.verify_receipt(discovery.OPERANDS, read_json(fetch.ARITHMETIC)["operands"])
    return panels(exclusions())


def qualify(pairs):
    """Require the directional differences to survive treating format changes as ties."""
    from quiblet.causal_evaluation import _delta

    pairs = list(pairs)
    checks, details = catalog_endpoints.endpoint_score(pairs, SIZES, CONTRACT)
    numeric = defaultdict(list)
    diagnostics = defaultdict(Counter)
    for row, original, updated in pairs:
        task = row["task"]
        numbers = []
        for role, record in (("original", original), ("updated", updated)):
            grade = record["grade"]
            completed = record["finish"] == "stop"
            counts = diagnostics[task]
            counts[role + "_single_box"] += grade["single_box"]
            counts[role + "_truncated"] += not completed
            counts[role + "_invalid"] += completed and not grade["valid"]
            numbers.append(grade["correct"] if completed and grade["valid"] else None)
        numeric[task].append(numbers if None not in numbers else [False, False])
    for task, rule in CONTRACT["behaviors"].items():
        details[task].update(diagnostics[task])
        if rule["role"] != "guard":
            a, b = zip(*numeric[task], strict=True)
            before, after = (a, b) if rule["role"] == "gain" else (b, a)
            change = _delta(before, after, CONTRACT["alpha"], rule["min_change"])
            checks[f"{task}/numeric"] = change["status"]
            details[task]["criteria"]["numeric"] = change
    return {"status": catalog_endpoints.status(checks), "checks": checks, "details": details}


def _qualify(session, prompt_hash):
    return qualify(catalog_endpoints.records(session, prompt_hash, grade_boxes.grade))


STUDY = catalog_inputs.Study(
    labels=LABELS,
    rules=CONTRACT,
    pack="arithmetic",
    grader=grade_boxes,
    max_tokens=discovery.MAX_TOKENS,
    seed=SEED,
    sizes=SIZES,
    panels=_panels,
    stage_models=_models,
    qualify=_qualify,
    dependencies=(__file__, arithmetic, discovery, fetch.ARITHMETIC),
)


if __name__ == "__main__":
    catalog_inputs.main(__doc__, STUDY)
