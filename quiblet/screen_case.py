"""Give an investigator the public slice of one completed checkpoint screen."""

import argparse
import hashlib
import json
import shutil
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

from . import causal_answers, causal_case, causal_lab, checkpoint_screen as screen
from .cases import digest, read_json, write_json
from .screen_protocol import public_splits


def _inputs(session, manifest):
    inputs = {}
    for name, pack in manifest["profile"]["packs"].items():
        directory = session / pack["path"]
        for filename, expected in manifest["sources"][name].items():
            if digest(directory / filename) != expected:
                raise ValueError(f"Frozen benchmark file changed: {name}/{filename}")
        extras = {}
        if "answers.json" in manifest["sources"][name]:
            extras = read_json(directory / "answers.json")
        if "references.jsonl" in manifest["sources"][name]:
            extras = {
                r["id"]: r
                for line in (directory / "references.jsonl").read_text().splitlines()
                if (r := json.loads(line))
            }
        for line in (directory / "inputs.jsonl").read_text().splitlines():
            raw = json.loads(line)
            key = raw["id"]
            if key in inputs:
                raise ValueError(f"Duplicate benchmark question: {key}")
            check = {"kind": "screen"}
            for field in (
                "expected",
                "expected_letter",
                "choices",
                "references",
                "instruction_id_list",
                "kwargs",
            ):
                if field in raw:
                    check[field] = raw[field]
            if extras:
                extra = extras[key]
                for field in ("tests", "setup", "values", "canonical"):
                    if field in extra:
                        check[field] = extra[field]
                if raw["task"] == "cruxeval_o":
                    check["expected"] = extra["answer"]
            if len(check) == 1:
                raise ValueError(f"Missing public scoring rule: {key}")
            inputs[key] = {
                "id": key,
                "behavior": raw["task"],
                "prompt": raw["prompt"],
                "check": check,
                "max_new_tokens": pack["max_tokens"],
            }
    return inputs


def _summary(rows, grades):
    groups = defaultdict(list)
    for row in rows:
        groups[row["behavior"]].append(row["id"])
    summary = {}
    for behavior, keys in sorted(groups.items()):
        pairs = [(grades["reference"][k], grades["updated"][k]) for k in keys]
        if "correct" in pairs[0][0]:
            before, after = zip(*[(a["correct"], b["correct"]) for a, b in pairs], strict=True)
            summary[behavior] = dict(
                questions=len(keys),
                reference_correct=sum(before),
                updated_correct=sum(after),
                gained=sum(b and not a for a, b in zip(before, after, strict=True)),
                lost=sum(a and not b for a, b in zip(before, after, strict=True)),
            )
        else:
            metrics = {g["metric"] for pair in pairs for g in pair}
            if len(metrics) != 1:
                raise ValueError(f"Different metrics for {behavior}")
            summary[behavior] = dict(
                questions=len(keys),
                metric=metrics.pop(),
                reference_mean=sum(a["score"] for a, b in pairs) / len(keys),
                updated_mean=sum(b["score"] for a, b in pairs) / len(keys),
            )
    return summary


def _extract(session, manifest):
    rendered = read_json(session / "rendered-inputs.json")
    if hashlib.sha256(json.dumps(rendered).encode()).hexdigest() != manifest["rendered_inputs_sha256"]:
        raise ValueError("Frozen input tokens changed")
    inputs = _inputs(session, manifest)
    keys = [r["id"] for r in rendered]
    if (
        len(set(keys)) != len(keys)
        or set(keys) != set(inputs)
        or Counter(r["task"] for r in rendered) != manifest["task_counts"]
    ):
        raise ValueError("Frozen rendered and source questions differ")
    split = public_splits(rendered)
    public = {"fit": [], "verify": []}
    answers = {s: {r: {} for r in causal_case.ROLES} for s in public}
    grades = {s: {r: {} for r in causal_case.ROLES} for s in public}
    endpoint_hashes = {r: {} for r in ("original", "updated")}
    heldout = []
    for row in rendered:
        key = row["id"]
        public_row = {**inputs[key], "family": row["family"]}
        if public_row["behavior"] != row["task"]:
            raise ValueError(f"Task label mismatch for {key}")
        part = split.get(row["family"])
        if part is None:
            heldout.append(key)
            if "protocol" in manifest:
                # Only legacy full-catalog runs have frozen reserved answers.
                continue
        else:
            public[part].append(public_row)
        for role, saved_role in (("reference", "original"), ("updated", "updated")):
            file = screen.answerfile(session, saved_role, row)
            data = file.read_bytes()
            endpoint_hashes[saved_role][key] = hashlib.sha256(data).hexdigest()
            rec = json.loads(data)
            grade = rec["grade"]
            if (
                any(rec[f] != row[f] for f in ("id", "task", "family", "split", "pack"))
                or rec["role"] != saved_role
                or grade["id"] != key
                or grade["task"] != row["task"]
                or rec["prompt_tokens"] != len(row["tokens"])
            ):
                raise ValueError(f"Saved answer does not match the screen: {key}")
            if part:
                answers[part][role][key] = rec["answer"]
                grades[part][role][key] = grade
    if not heldout or any(
        {r["behavior"] for r in rows} != set(manifest["task_counts"]) for rows in public.values()
    ):
        raise ValueError("A public split misses a domain, or the protected split is empty")
    if "protocol" in manifest and endpoint_hashes != manifest["endpoints"]:
        raise ValueError("Public answers changed while extracting the census")
    return (
        public,
        {"summary": _summary(public["fit"], grades["fit"]), "answers": answers, "grades": grades},
        heldout,
        endpoint_hashes,
    )


def _public_inputs(session):
    manifest = read_json(session / "manifest.json")
    profile = manifest["profile"]
    if "learning_split" in profile:
        raise ValueError("An independent learning panel cannot become a public case")
    if "protocol" in manifest:
        from .screen_selection import _frozen_inputs

        checked, _ = _frozen_inputs(session)
        if checked != manifest:
            raise ValueError("Public census changed while preparing the case")
    else:
        status = read_json(session / "status.json")
        total = sum(manifest["task_counts"].values())
        if (
            profile != read_json(session / "profile.json")
            or status["status"] != "finished"
            or status["scored"] != {"original": total, "updated": total}
        ):
            raise ValueError("A finished, fully scored original/updated comparison is required")
    return manifest, _extract(session, manifest)


def _binding(session, public, heldout, endpoint_hashes):
    return {
        "directory": str(session),
        "manifest_sha256": digest(session / "manifest.json"),
        "endpoint_files_sha256": endpoint_hashes,
        "public_ids": {s: [r["id"] for r in rows] for s, rows in public.items()},
        "heldout_ids": heldout,
    }


def _stage(session, output, final):
    started = time.monotonic()
    manifest, (public, report, heldout, endpoint_hashes) = _public_inputs(session)
    profile = manifest["profile"]
    binding = _binding(session, public, heldout, endpoint_hashes)
    case = output / "update"
    bundle = case / "bundle"
    bundle.mkdir(parents=True)
    sources, specs, model_hashes = {}, {}, {}
    for role, source_role in (("reference", "original"), ("updated", "updated")):
        source = screen.modeldir(profile, source_role)
        receipt = source / "quiblet-download.json"
        if digest(receipt) != manifest["models"][source_role]["receipt_sha256"]:
            raise ValueError(f"{role} model download identity changed")
        width = read_json(source / "config.json")["vocab_size"]
        sources[role], specs[role] = causal_case._stage_checkpoint(source, bundle / role, vocabulary=width)
        model_hashes[role] = causal_case.tree_hash(bundle / role)
    if specs["reference"] != specs["updated"]:
        raise ValueError("The two checkpoints have different parameter shapes")
    tokenizers = [
        causal_lab.AutoTokenizer.from_pretrained(bundle / role, local_files_only=True)
        for role in causal_case.ROLES
    ]
    if (
        tokenizers[0].get_vocab() != tokenizers[1].get_vocab()
        or tokenizers[0].chat_template != tokenizers[1].chat_template
    ):
        raise ValueError("Staged checkpoints differ in tokenizer vocabulary or chat template")
    expected = {r["id"]: r["tokens"] for r in read_json(session / "rendered-inputs.json")}
    for rows in public.values():
        for row in rows:
            messages = [{"role": "user", "content": row["prompt"]}]
            for tokenizer in tokenizers:
                rendered = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, date_string=profile["template_date"]
                )
                if tokenizer.encode(rendered, add_special_tokens=False) != expected[row["id"]]:
                    raise ValueError(f"Staged tokenizer changed the benchmark input for {row['id']}")
    for module, name in ((causal_lab, "lab.py"), (causal_answers, "causal_answers.py")):
        shutil.copyfile(module.__file__, bundle / name)
    for part, rows in public.items():
        write_json(bundle / f"{part}.json", rows)
    execution = {
        "batch_size": 4,
        "max_new_tokens": max(r["max_new_tokens"] for r in public["fit"]),
        "eos_token_ids": manifest["stop_ids"],
        "chat_template_date": profile["template_date"],
    }
    settings = execution
    if "protocol" in manifest:
        # The local investigation lab uses a separate, smaller PyTorch batch.
        settings = {**execution, "batch_size": manifest["protocol"]["width"]}
    write_json(bundle / "development-benchmark.json", {**report, "split": "fit", "settings": settings})
    files = {f.relative_to(bundle).as_posix(): digest(f) for f in bundle.rglob("*") if f.is_file()}
    write_json(
        bundle / "case.json",
        {
            "version": 1,
            "interface": causal_case.QUALIFIED_INTERFACE,
            "case_id": "causal-checkpoint-pair",
            "screen_benchmark": True,
            "parameters": specs["updated"],
            "execution": execution,
            "files": files,
            "fit_summary": report["summary"],
        },
    )
    manifest_hash = binding["manifest_sha256"]
    write_json(
        case / "qualification.json", {"status": "exploratory", "baseline_manifest_sha256": manifest_hash}
    )
    write_json(case / "check.json", {"baseline_manifest_sha256": manifest_hash, "ids": heldout})
    write_json(
        case / "private.json",
        {
            "version": 2,
            "backend": "causal",
            "case_group": "paired-screen",
            "case_id": "paired-screen-update",
            "healthy": False,
            "bundle": str(final / "update" / "bundle"),
            "bundle_sha256": digest(bundle / "case.json"),
            "models": model_hashes,
            "sources": sources,
            "source_sha256": causal_case._sources(),
            "qualification_sha256": digest(case / "qualification.json"),
            "check_sha256": digest(case / "check.json"),
            "screen": binding,
            "preparation_seconds": time.monotonic() - started,
        },
    )
    causal_case.validate_public_case(bundle)


def prepare(session, destination):
    session, destination = Path(session).resolve(), Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".screen-case-", dir=destination.parent) as tmp:
        staged = Path(tmp) / "cases"
        _stage(session, staged, destination)
        staged.rename(destination)
    return destination / "update"


def validate_existing(session, destination):
    """Reuse only an intact, locally staged case for this exact public comparison."""
    session, destination = Path(session).resolve(), Path(destination)
    case = destination.resolve() / "update"
    if destination.is_symlink() or case.is_symlink() or (case / "private.json").is_symlink():
        raise ValueError("Expected a local case directory without links")
    private, info = causal_case.load_private(case / "private.json")
    bundle = case / "bundle"
    if (
        Path(private["bundle"]) != bundle
        or not info.get("screen_benchmark")
        or private["healthy"]
        or private.get("screen", {}).get("directory") != str(session)
    ):
        raise ValueError("Existing case does not belong to this public screen")
    manifest, (public, report, heldout, hashes) = _public_inputs(session)
    binding = _binding(session, public, heldout, hashes)
    baseline = read_json(bundle / "development-benchmark.json")
    if (
        private["screen"] != binding
        or any(read_json(bundle / f"{split}.json") != rows for split, rows in public.items())
        or any(baseline[k] != value for k, value in report.items())
        or ("protocol" in manifest and baseline["settings"]["batch_size"] != manifest["protocol"]["width"])
    ):
        raise ValueError("Existing case differs from the frozen public comparison")
    return case


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("screen", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    stage = validate_existing if args.destination.exists() else prepare
    print(stage(args.screen, args.destination))
