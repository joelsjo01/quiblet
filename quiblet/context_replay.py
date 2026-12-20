"""Reproject a saved solo investigation, without executing a model, tool or strategy.

The investigator's original actions are fixed. Token counts are for that trace
only. A changed prompt may elicit entirely different actions in a live run.
"""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median

from . import continuity, investigator as gen, team_audit
from .prefix_cache import opening_length
from .score_tools import benchmark_observation, candidate_rows
from .team_investigator import ROOT, Team, validate_config
from .team_memory import ArtifactStore, load_encoder, token_ids_sha256


class _Prefill:
    """Reconstruct exact aligned prefix hits, never credit this turn's writes to itself."""

    def __init__(self, step):
        self.step = step
        self.opening = self.latest = []

    def advance(self, tokens, cache, opening):
        reused = next(
            (
                len(slot)
                for slot in (self.latest, self.opening)
                if slot and len(slot) < len(tokens) and tokens[: len(slot)] == slot
            ),
            0,
        )
        if cache.get("opening_save_status") == "saved":
            self.opening = tokens[:opening]
        # A worker interrupted before a complete save cannot publish its latest state.
        boundary = (len(tokens) - 1) // self.step * self.step
        self.latest = tokens[:boundary] if cache["save_status"] in ("saved", "retained") else []
        return reused


class Archive(Team):
    """Feed the production projector strictly earlier public observations."""

    def __init__(self, path, session, config):
        self.config = config
        validate_config(self.config)
        self.model = Path(session["model_directory"])
        manifest = self.model / "quiblet-manifest.json"
        if gen.sha(manifest) != session["model_manifest_sha256"]:
            raise ValueError("Archived model manifest changed")
        # Check the template and tokenizer only. Never read or load weights.
        for item in gen.read(manifest)["files"]:
            if item["path"] in (
                "chat_template.jinja",
                "tokenizer.json",
                "tokenizer_config.json",
                "config.json",
            ):
                if gen.sha(self.model / item["path"]) != item["sha256"]:
                    raise ValueError("Archived tokenizer changed")
        self.bundle, self.workspace, self.output = path / "case", path / "workspace", path
        if not (path / "artifacts").is_dir():
            raise ValueError("Missing archived public evidence")
        self.store = ArtifactStore(path / "artifacts")
        self.record = {
            "activation": 0,
            "deadline_unix_seconds": session["deadline_unix_seconds"],
            "briefings": [],
            "turns": [],
            "role_history": {"lead": []},
            "memories": {},
            "tests": [],
            "test_evidence": {},
            "activity": [],
            "interruptions": [],
            "recoveries": [],
        }
        self.encoder = load_encoder(self.model, config, self.active_tools("lead"))

    def context_time(self):
        return self.now

    def commit(self, source, turn, projection):
        history = source["role_history"]["lead"][turn]
        row = dict(source["turns"][turn], context=projection, briefing=self.current_briefing)
        exchange = team_audit._artifact(self.store, row["exchange"])
        if (
            row["turn"] != turn
            or history["id"] != row["exchange"]["id"]
            or exchange.get("turn") != turn
            or exchange.get("role") != "lead"
            or exchange.get("messages") != history["messages"]
            or row["activation"] != history["activation"]
            or row["activation"] != 0
        ):
            raise ValueError(f"Unordered exchange {turn}")
        team_audit._observations(self.output, row, self.store)
        if "patch_versions" in row:
            team_audit._audit_experiments(self.output, self.record["turns"], row, exchange)
        self.record["role_history"]["lead"].append(history)
        for action, obs in zip(row["actions"], row["observations"], strict=False):
            if action["action"] == "remember" and "saved" in obs:
                self.record["memories"]["lead"] = {
                    "artifact": obs["saved"],
                    "excerpt": action["note"][:2400],
                    "evidence": [],
                    "status": "model_authored_unverified",
                }
            if action["action"] == "test" and "test" in obs:
                self.record["tests"].append(source["tests"][obs["test"]])
                self.record["test_evidence"][str(obs["test"])] = source["test_evidence"].get(
                    str(obs["test"]), []
                )
            if action["action"] == "benchmark" and "result" in obs:
                report_path = self.output / "benchmarks" / str(turn) / "result.json"
                report = gen.read(report_path)
                public = {k: v for k, v in obs.items() if k != "evidence_artifact"}
                if public != benchmark_observation(report, turn, report_path) or gen.read(
                    self.output / "public-scores" / f"result-{turn}.json"
                ) != candidate_rows(self.bundle, report):
                    raise ValueError(f"Public benchmark receipt changed at {turn}")
                row["measurement"] = continuity.measurement(
                    self.output, self.record["turns"], action, obs, historical="patch_versions" not in row
                )
        self.record["turns"].append(row)
        for key in ("activity", "recoveries"):
            self.record[key].extend(item for item in source[key] if item["turn"] == turn)


def replay(path, *, team=None, capture=()):
    path = Path(path).resolve()
    source = gen.read(path / "session.json")
    protocol = path / "protocol-000.json"
    if gen.sha(protocol) != source["turns"][0]["protocol_sha256"]:
        raise ValueError("Archived opening protocol changed")
    config = gen.read(protocol)["config"]
    if team is None:
        team = gen.read(ROOT / "configs/investigator_bonsai_from_scratch.json")["team"]
    # Older archives predate per-turn Python file snapshots. Reproject their
    # memory without inventing file history from the final workspace.
    if team.get("opening") == "workspace" and "python_sources" not in source["turns"][0]:
        if config["team"].get("opening") == "workspace":
            raise ValueError("Missing archived workspace snapshot")
        team = {**team, "opening": "current"}
    config["team"] = team
    app = Archive(path, source, config)
    encode = app.encoder
    step = config["prefill_step_size"]
    baseline, projected = _Prefill(step), _Prefill(step)
    trace, snapshots = [], {}
    old, new = Counter(), Counter()
    for i, original in enumerate(source["turns"]):
        generation = source["generations"][i]
        folder = path / f"turn-{i:03d}"
        if (
            gen.sha(folder / "generation.json") != original["generation_sha256"]
            or gen.read(folder / "generation.json") != generation
        ):
            raise ValueError(f"Archived generation differs at {i}")
        old_ids = gen.read(folder / "prompt-tokens.json")
        if token_ids_sha256(old_ids) != original["prompt_tokens_sha256"]:
            raise ValueError(f"Recorded prompt tokens changed at {i}")
        cache = generation["prefix_cache"]
        old_hit = baseline.advance(old_ids, cache, cache.get("opening_tokens", 0))
        if (
            len(old_ids) != cache["full_prompt_tokens"]
            or old_hit != cache["cached_tokens"]
            or len(old_ids) - old_hit != cache["uncached_prompt_tokens"]
        ):
            raise ValueError(f"Invalid prefill accounting at {i}")
        old["uncached_tokens"] += cache["uncached_prompt_tokens"]
        old["prompt_tokens"] += len(old_ids)
        app.now = original["context"].get("presented_at", generation["started_unix_seconds"])
        app.record["interruptions"] = [
            e
            for e in source["interruptions"]
            if e["turn"] < i or (e["turn"] == i and e["operation"] == "between_turns")
        ]
        messages, projection = app.context("lead")
        tokens = encode(messages)
        if (
            len(tokens) > team["max_prompt_tokens"]
            or token_ids_sha256(tokens) != projection["prompt_tokens_sha256"]
        ):
            raise ValueError(f"Invalid projected prompt at {i}")
        opening = (
            opening_length(encode(messages[:2]), tokens, step)
            if cache.get("opening_save_status") == "saved"
            else 0
        )
        reused = projected.advance(tokens, cache, opening)
        new["uncached_tokens"] += len(tokens) - reused
        new["prompt_tokens"] += len(tokens)
        if i:
            previous = source["role_history"]["lead"][i - 1]["messages"][0]
            current = next((m for m in reversed(messages) if m["role"] == "assistant"), {})
            if previous.get("reasoning_content"):
                new["reasoning_available"] += 1
                new["reasoning_preserved"] += previous["reasoning_content"] == current.get(
                    "reasoning_content"
                )
            new["latest_action_preserved"] += all(
                previous.get(k) == current.get(k) for k in ("content", "tool_calls")
            )
        trace.append(
            {
                "turn": i,
                "prompt_tokens": len(tokens),
                "reused": reused,
                "retained": len(projection["retained_exchange_ids"]),
                "briefing": app.current_briefing,
                "prompt_sha256": projection["prompt_tokens_sha256"],
            }
        )
        if i in capture:
            snapshots[str(i)] = messages
        app.commit(source, i, projection)
    old["briefings"] = len(source["briefings"])
    new["briefings"] = len(app.record["briefings"])
    summary = {
        "session": str(path),
        "session_sha256": gen.sha(path / "session.json"),
        "model_manifest_sha256": source["model_manifest_sha256"],
        "turns": len(trace),
        "recorded": dict(old),
        "projection": dict(new),
        "median_retained": median(row["retained"] for row in trace),
        "peak_prompt": max(row["prompt_tokens"] for row in trace),
        "interpretation": "Fixed actions, tokenization only. No causal inference or live model generation.",
    }
    return {"summary": summary, "team": team, "trace": trace, "snapshots": snapshots}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--capture", nargs="+", type=int, default=[])
    parser.add_argument("--without-reasoning", action="store_true")
    parser.add_argument("--without-patches", action="store_true")
    parser.add_argument("--rebuild", type=int)
    args = parser.parse_args()
    team = gen.read(ROOT / "configs/investigator_bonsai_from_scratch.json")["team"]
    if args.rebuild is not None:
        team["rebuild_prompt_tokens"] = args.rebuild
    if args.without_reasoning:
        team["continuity"]["keep_reasoning"] = False
    if args.without_patches:
        team["continuity"]["track_patches"] = False
    result = replay(args.session, team=team, capture=args.capture)
    if args.output:
        with args.output.open("x") as stream:
            json.dump(result, stream, indent=2, ensure_ascii=False)
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
