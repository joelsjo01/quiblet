"""Measure original, updated and repaired weights on one frozen set of catalog tasks."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import fcntl
import hashlib
from importlib.metadata import version
from itertools import zip_longest
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import traceback


ROOT = Path(__file__).resolve().parents[1]
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                  HF_HUB_DISABLE_TELEMETRY="1", INSPECT_MLFLOW_ENABLED="false")


def read(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as writer:
        json.dump(obj, writer, ensure_ascii=False)
        writer.write("\n")
    os.replace(writer.name, path)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def tensor_digest(path, name):
    # A tied output head may be stored twice. MLX uses only the input copy.
    with path.open("rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        tensor = json.loads(f.read(size))[name]
        start, end = tensor["data_offsets"]
        f.seek(8 + size + start)
        h = hashlib.sha256()
        remaining = end - start
        while remaining:
            data = f.read(min(4 * 1024**2, remaining))
            if not data:
                raise ValueError("Short tensor file")
            h.update(data)
            remaining -= len(data)
        return {"dtype":tensor["dtype"], "shape":tensor["shape"], "sha256":h.hexdigest()}


def modeldir(profile, role):
    return ROOT / profile["models"]["updated" if role == "repaired" else role]


def freeze(session, profile):
    from transformers import AutoTokenizer

    by_task = defaultdict(list)
    sources, revisions, encoders, seen = {}, {}, {}, set()
    for name, spec in profile["packs"].items():
        pack = session / spec["path"]
        sources[name] = {f:digest(pack/f) for f in ("inputs.jsonl", "grading.py", *spec.get("receipts", []))}
        for line in (pack/"inputs.jsonl").read_text().splitlines():
            row = json.loads(line)
            if row["id"] in seen or not row["prompt"]:
                raise ValueError(f"Duplicate question or empty prompt: {row['id']}")
            seen.add(row["id"])
            row["pack"] = name
            # Related prompts, including translations of the same passage, stay together.
            family = str(row.get("family") or row["id"])
            row["family"] = name + "/" + family
            lottery = hashlib.sha256(("quiblet-dev-v1/" + row["family"]).encode()).digest()
            row["split"] = "development" if int.from_bytes(lottery[:4],"big") % 3 == 0 else "heldout"
            by_task[row["task"]].append(row)
    if set(profile["primary"]) - by_task.keys() or any(not rows for rows in by_task.values()):
        raise ValueError("Missing primary tasks")
    stop = None
    for role in ("original","updated"):
        d = modeldir(profile,role)
        receipt = d / "quiblet-download.json"
        revisions[role] = {"path":profile["models"][role], "receipt_sha256":digest(receipt)}
        files = read(receipt)["files"]
        for name,record in files.items():
            if Path(name).name != name or digest(d/name) != record["sha256"]:
                raise ValueError(f"{role} checkpoint file differs from verified download: {name}")
        if any(file.name not in files for file in d.glob("model*.safetensors")):
            raise ValueError(f"{role} has unexpected model weights")
        config = read(d/"config.json")
        if config.get("quantization_config"):
            raise ValueError("Expected floating-point weights")
        eos = read(d/"generation_config.json").get("eos_token_id",config["eos_token_id"])
        current = sorted(eos if isinstance(eos,list) else [eos])
        if stop is not None and current != stop:
            raise ValueError("Different checkpoint generation stop IDs")
        stop = current
        if config.get("tie_word_embeddings"):
            index = d/"model.safetensors.index.json"
            if index.exists():
                names = read(index)["weight_map"]
            else:
                from safetensors import safe_open
                with safe_open(d/"model.safetensors",framework="numpy") as handle:
                    names = dict.fromkeys(handle.keys(),"model.safetensors")
            if "lm_head.weight" in names:
                copies = [tensor_digest(d/names[n],n) for n in ("lm_head.weight","model.embed_tokens.weight")]
                if copies[0] != copies[1]:
                    raise ValueError(f"{role} input and output embeddings differ")
                revisions[role]["verified_tied_embedding"] = copies[0]
        encoders[role] = AutoTokenizer.from_pretrained(str(d),local_files_only=True)
    prompts = []
    for group in zip_longest(*by_task.values()):
        for row in group:
            if row is None:
                continue
            messages = [{"role":"user","content":row["prompt"]}]
            ids = [t.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,
                                         date_string=profile["template_date"],return_dict=False)
                   for t in encoders.values()]
            if ids[0] != ids[1]:
                raise ValueError(f"Checkpoint token inputs differ for {row['id']}")
            prompts.append({**{k:row[k] for k in ("id","task","pack","family","split")}, "tokens":ids[0]})
    manifest = {"profile":profile, "sources":sources,"models":revisions,"stop_ids":stop,
                "runner_sha256":digest(Path(__file__)), "dtype":"float16, unquantized",
                "versions":{s:version(s) for s in ("mlx","mlx-lm","transformers")},
                "task_counts":dict(Counter(r["task"] for r in prompts)),
                "rendered_inputs_sha256":hashlib.sha256(json.dumps(prompts).encode()).hexdigest()}
    path = session/"manifest.json"
    if path.exists() and manifest != read(path):
        raise ValueError("Session inputs, models, runner or settings changed")
    save(path,manifest)
    save(session/"rendered-inputs.json",prompts)
    return prompts


def answerfile(out, role, row):
    return out/role/(hashlib.sha256(row["id"].encode()).hexdigest()+".json")


def worker(session, out, role, rows):
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm import load
    from mlx_lm.generate import BatchGenerator

    manifest = read(session/"manifest.json")
    profile = manifest["profile"]
    mx.set_cache_limit(384 * 1024**2)
    model, tokenizer = load(str(modeldir(profile,role)),lazy=True)
    model.set_dtype(mx.float16)
    if role == "repaired":
        patch = out/"patch.safetensors"
        if digest(patch) != out.parent.name:
            raise ValueError("Frozen replacement weights changed")
        current = dict(tree_flatten(model.parameters()))
        replacements = []
        for name,value in mx.load(str(patch)).items():
            if name not in current or value.shape != current[name].shape or not mx.issubdtype(value.dtype,mx.floating):
                raise ValueError(f"Incompatible replacement weight {name}")
            value = value.astype(mx.float16)
            if not mx.all(mx.isfinite(value)).item():
                raise ValueError(f"Non-finite replacement weight {name}")
            replacements.append((name,value))
        model.load_weights(replacements,strict=False)
    mx.eval(model.parameters())
    print(now(),role,"loaded",flush=True)
    cap = [profile["packs"][r["pack"]]["max_tokens"] for r in rows]
    gen = BatchGenerator(model,stop_tokens=[[i] for i in manifest["stop_ids"]],
                         completion_batch_size=6,prefill_batch_size=3,prefill_step_size=256)
    uids = gen.insert([r["tokens"] for r in rows],max_tokens=cap)
    jobs = dict(zip(uids,rows,strict=True))
    outputs = defaultdict(list)
    try:
        while responses := gen.next_generated():
            for resp in responses:
                if resp.finish_reason != "stop":
                    outputs[resp.uid].append(resp.token)
                if resp.finish_reason:
                    row = jobs.pop(resp.uid)
                    tokens = outputs.pop(resp.uid,[])
                    save(answerfile(out,role,row),{**{k:row[k] for k in ("id","task","pack","family","split")},
                         "role":role,"answer":tokenizer.decode(tokens,skip_special_tokens=True),
                         "tokens":tokens,"prompt_tokens":len(row["tokens"]),"finish":resp.finish_reason,
                         "utc":now(),"peak_gpu_bytes":mx.get_peak_memory()})
                    print(now(),role,row["id"],len(tokens),resp.finish_reason,flush=True)
        if jobs:
            raise ValueError("Generation ended early")
    finally:
        gen.close()


def grading_pass(session,profile,out,roles):
    batches = defaultdict(list)
    for role in roles:
        for path in (out/role).glob("*.json"):
            row = read(path)
            if "grade" not in row:
                batches[row["pack"]].append((path,row))
    for name,items in batches.items():
        spec = profile["packs"][name]
        grader = session/spec["path"]/"grading.py"
        interpreter = ROOT/spec.get("interpreter",".venv-inspect/bin/python")
        request = "".join(json.dumps({"id":r["id"],"answer":r["answer"]})+"\n" for _,r in items)
        proc = subprocess.run([str(interpreter),str(grader)],input=request,capture_output=True,text=True)
        if proc.returncode:
            raise RuntimeError(f"Grader {name} exited {proc.returncode}: {proc.stderr[-3000:]}")
        grades = [json.loads(s) for s in proc.stdout.splitlines() if s.strip()]
        for (path,row),grade in zip(items,grades,strict=True):
            binary = type(grade.get("correct")) is bool
            score = grade.get("score")
            numeric = type(score) in (float,int) and math.isfinite(score) and 0 <= score <= 1 and bool(grade.get("metric"))
            if grade["id"] != row["id"] or grade["task"] != row["task"] or not (binary or numeric):
                raise ValueError(f"Invalid grade for {row['id']}")
            save(path,{**row,"grade":grade})


def observed(out,role):
    return {r["id"]:r for path in (out/role).glob("*.json") if "grade" in (r:=read(path))}


def binomial_upper(count, size, tail):
    if count == size:
        return 1.
    if count == 0:
        return -math.expm1(math.log(tail)/size)
    coefficients = [math.comb(size,i) for i in range(count+1)]
    low,high = 0.,1.
    for _ in range(45):
        p = (low+high)/2
        cdf = sum(c * p**i * (1-p)**(size-i) for i,c in enumerate(coefficients))
        if cdf > tail:
            low = p
        else:
            high = p
    return high


def comparison(a,b,ids,final):
    import numpy as np

    binary = "correct" in a[ids[0]]["grade"]
    field = "correct" if binary else "score"
    gained = lost = before = after = 0
    grouped = defaultdict(list)
    for i in ids:
        left,right = a[i]["grade"][field],b[i]["grade"][field]
        gained += right > left
        lost += right < left
        before += left
        after += right
        grouped[a[i]["family"]].append(float(right)-float(left))
    detail = {"questions":len(ids),"difference":(after-before)/len(ids),
              "before_at_token_limit":sum(a[i]["finish"]=="length" for i in ids),
              "after_at_token_limit":sum(b[i]["finish"]=="length" for i in ids)}
    if binary:
        detail.update(before_correct=before,after_correct=after,newly_correct=gained,newly_wrong=lost)
        for key,values in (("before",a),("after",b)):
            grades = [values[i]["grade"] for i in ids]
            if "valid" in grades[0]:
                detail[key+"_invalid_format"] = sum(not g["valid"] for g in grades)
            for diagnostic in ("inspect_correct","explicit_correct","loose_correct"):
                if diagnostic in grades[0]:
                    detail[key+"_"+diagnostic] = sum(bool(g[diagnostic]) for g in grades)
    else:
        detail.update(metric=a[ids[0]]["grade"]["metric"],before_mean=before/len(ids),after_mean=after/len(ids))
    if final and binary and len(grouped) == len(ids):
        # Bound both types of disagreement simultaneously, including when zero
        # losses were seen. A zero-width bootstrap interval would imply false certainty.
        size = len(ids)
        l_gain = 1 - binomial_upper(size-gained,size,.0125)
        l_loss = 1 - binomial_upper(size-lost,size,.0125)
        detail["paired_interval_95"] = [l_gain-binomial_upper(lost,size,.0125),
                                        binomial_upper(gained,size,.0125)-l_loss]
        detail["newly_wrong_fraction_upper_95"] = binomial_upper(lost,size,.05)
    elif final:
        sums = np.array([sum(group) for group in grouped.values()])
        sizes = np.array([len(group) for group in grouped.values()])
        draws = np.random.default_rng(20261129).integers(len(sums), size=(10000,len(sums)))
        diffs = sums[draws].sum(axis=1)/sizes[draws].sum(axis=1)
        detail["paired_interval_95"] = np.quantile(diffs,[.025,.975]).tolist()
    return detail


def summarize(session,out,roles,rows,final=False):
    a,b = (observed(session,role) for role in ("original","updated"))
    repaired = roles == ("repaired",)
    c = observed(out,"repaired") if repaired else b
    selected = {r["id"]:r for r in rows}
    paired = a.keys() & b.keys() & c.keys() & selected.keys()
    summary = {"utc":now(),"status":"finished" if final else "running","planned_per_checkpoint":len(rows),
               "scored":({"repaired":len(c)} if repaired else {"original":len(a),"updated":len(b)}),"tasks":{}}
    groups = defaultdict(list)
    for i in sorted(paired):
        groups[selected[i]["task"]].append(i)
    if final and len(paired)!=len(rows):
        raise ValueError("Reporting incomplete paired coverage")
    for task,ids in groups.items():
        if not repaired:
            summary["tasks"][task] = comparison(a,b,ids,final)
            continue
        parts = {}
        for split in ("development","heldout"):
            sub = [i for i in ids if selected[i]["split"]==split]
            if not sub:
                continue
            parts[split] = comparison(b,c,sub,final)
            if "correct" in a[sub[0]]["grade"]:
                parts[split]["update_losses_recovered"] = sum(a[i]["grade"]["correct"] and not b[i]["grade"]["correct"]
                                                               and c[i]["grade"]["correct"] for i in sub)
                parts[split]["update_gains_lost"] = sum(not a[i]["grade"]["correct"] and b[i]["grade"]["correct"]
                                                         and not c[i]["grade"]["correct"] for i in sub)
        summary["tasks"][task] = parts
    save(out/"status.json",summary)


def run(session,patch,development):
    profile = read(session/"profile.json")
    rows = freeze(session,profile)
    out = session
    roles = ("original","updated")
    if patch is not None:
        if read(session/"status.json")["status"] != "finished":
            raise ValueError("Complete both baseline endpoints first")
        checksum = digest(patch)
        out = session/"repairs"/checksum/("development" if development else "full")
        out.mkdir(parents=True,exist_ok=True)
        frozen = out/"patch.safetensors"
        if not frozen.exists():
            shutil.copyfile(patch,frozen)
        if digest(frozen) != checksum:
            raise ValueError("Patch changed while being frozen")
        roles = ("repaired",)
    if development:
        rows = [r for r in rows if r["split"]=="development"]
    for role in roles:
        (out/role).mkdir(exist_ok=True)
    print(now(),"Validated",len(rows),"prompts.",flush=True)
    grading_pass(session,profile,out,roles)
    summarize(session,out,roles,rows)
    first = len(set(r["task"] for r in rows))
    boundaries = [0,first,*range(first+48,len(rows),48),len(rows)]
    for start,end in zip(boundaries,boundaries[1:]):
        for role in roles:
            missing = [r for r in rows[start:end] if not answerfile(out,role,r).exists()]
            if not missing:
                continue
            save(out/"worker-input.json",missing)
            print(now(),role,"questions",start+1,"through",end,flush=True)
            proc = subprocess.Popen([sys.executable,__file__,str(session),"--worker",role,"--out",str(out)])
            try:
                while True:
                    try:
                        code = proc.wait(timeout=15)
                        break
                    except subprocess.TimeoutExpired:
                        grading_pass(session,profile,out,roles)
                        summarize(session,out,roles,rows)
                if code:
                    raise RuntimeError(f"{role} generation exited {code}")
                grading_pass(session,profile,out,roles)
                summarize(session,out,roles,rows)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait()
    summarize(session,out,roles,rows,final=True)
    print(now(),"Complete",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session",type=Path)
    parser.add_argument("--patch",type=Path,help="Frozen replacement weights on the updated checkpoint")
    parser.add_argument("--development",action="store_true",help="For a patch, use only the public development slice")
    parser.add_argument("--worker",choices=("original","updated","repaired"),help=argparse.SUPPRESS)
    parser.add_argument("--out",type=Path,help=argparse.SUPPRESS)
    args = parser.parse_args()
    session = args.session.resolve()
    if args.worker:
        worker(session,args.out,args.worker,read(args.out/"worker-input.json"))
        return
    if args.development and args.patch is None:
        parser.error("--development requires --patch; baselines cover all domains")
    with (session/".session.lock").open("w") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            run(session,args.patch,args.development)
        except Exception:
            save(session/"failure.json",{"utc":now(),"traceback":traceback.format_exc()})
            raise


if __name__ == "__main__":
    main()
