"""Register fresh training targets and disjoint discovery, public and checking inputs."""

import json
import random
import tempfile
import time
import unicodedata
from pathlib import Path

from quiblet.cases import digest, publish_json
from tools import (
    catalog_endpoints,
    catalog_inputs,
    catalog_study,
    content_grade,
    diversity_pilot,
    expansion_cases as base,
    fetch_specialization as fetch,
    path_questions,
)


def normalized(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def labels(recipe):
    slug, kind = recipe["slug"], recipe["source"]
    providers, _ = diversity_pilot.source(slug, kind)
    if kind == "existing":
        return base.labels(slug)
    family, lineage, mechanism = providers.LABELS[slug]
    return dict(
        id="train-" + slug, kind=kind, family=family, lineage=lineage, mechanism=mechanism, split="train"
    )


def answer_text(expected):
    """Check the answer the investigator must generate, excluding alternative distractors."""
    if isinstance(expected, str):
        return expected
    if isinstance(expected, list):
        return max(expected, key=len)
    if set(expected) == {"choice", "options"}:
        return expected["choice"]
    if set(expected) == {"pair"}:
        return ", ".join(expected["pair"])
    if set(expected) in ({"number"}, {"text"}):
        return str(next(iter(expected.values())))
    if set(expected) == {"equation", "result"}:
        return str(expected["result"])
    return json.dumps(expected.get("fenced_json", expected), ensure_ascii=False)


def panels(recipe):
    slug, tasks = recipe["slug"], recipe["tasks"]
    _, module = diversity_pilot.source(slug, recipe["source"])
    seen = set()

    def example(task, index):
        prompt, answer = diversity_pilot.example(slug, task, index, module)
        key = normalized(prompt)
        if not key or key in seen:
            raise ValueError(f"{slug}/{task}: repeated discovery or trial input at {index}")
        seen.add(key)
        if not content_grade.grade(answer, answer_text(answer))["correct"]:
            raise ValueError(f"{slug}/{task}: invalid reference at {index}")
        return prompt, answer

    for task in tasks:
        for i in [*range(24), *range(456, 504)]:
            example(task, i)
    data = {}
    for panel, ranges in base.RANGES.items():
        rows = []
        for split, indices in zip(("development", "heldout"), ranges, strict=True):
            keys = path_questions._slots(panel, split, pack=base.PACK, seed="diverse-1-" + slug)
            for task in tasks:
                for i in indices:
                    key = next(keys)
                    prompt, expected = example(task, i)
                    rows.append(
                        dict(
                            task=task,
                            prompt=prompt,
                            expected=expected,
                            family=key,
                            id="item-" + key,
                            source=dict(index=i, task=task),
                        )
                    )
        random.Random("diverse-1/" + panel + "/" + slug).shuffle(rows)
        data[panel] = rows
    return data


def register(output, recipe):
    begin = time.monotonic()
    slug, tasks = recipe["slug"], recipe["tasks"]
    sources, _ = diversity_pilot.source(slug, recipe["source"])
    data = panels(recipe)
    rows = [row for group in data.values() for row in group]
    models = sources.models(slug, rows=rows)
    prompts = catalog_inputs.prompts(models, data, base.CAP, answer_text)
    rules = base.contract(*tasks)
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "case"
        catalog_inputs.write_panels(
            stage,
            data,
            models,
            rules=rules,
            split="train",
            grader=content_grade,
            pack=base.PACK,
            max_tokens=base.CAP,
        )
        publish_json(
            stage / "registration.json",
            dict(
                version=1,
                recipe=recipe,
                labels=labels(recipe),
                contract=rules,
                max_stable_damage=catalog_study.STABLE_LIMIT,
                reference_fractions=catalog_study.FRACTIONS,
                prompts=prompts,
                inputs=base.inputs(stage),
                model_receipts={role: digest(Path(path) / fetch.RECEIPT) for role, path in models.items()},
                preparation_seconds=time.monotonic() - begin,
            ),
        )
        stage.rename(output)
    return digest(output / "registration.json")


def qualify(case, pin):
    reg = base.verify(case, pin)
    sessions = {}
    for name, (indices, _) in base.RANGES.items():
        sessions[name] = catalog_study.measure(case, name)
        records = catalog_endpoints.records(sessions[name], reg["prompts"][name], content_grade.grade)
        sizes = dict.fromkeys(reg["recipe"]["tasks"], len(indices))
        score = catalog_endpoints.summarize(
            records, sizes, reg["contract"], lambda r: str(r["source"]["index"] // 24)
        )
        publish_json(case / f"{name}-qualification.json", score)
        base.verify(case, pin)
        if score["status"] != "pass":
            return None, f"{name}-{score['status']}"
    return catalog_study.registry(case, **sessions, registration=reg), "qualified"
