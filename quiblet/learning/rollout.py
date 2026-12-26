"""One investigation, with a single actor, through the normal tool loop and audit."""

import tempfile
import time
from pathlib import Path

from .. import investigator as gen, research_investigator as flow
from ..cases import read_json_with_digest
from ..supervision import ExecutionControl, fingerprint
from ..team_investigator import Team
from .cases import load_panel, require_screen_qualification
from .failures import require_healthy_workers
from .teacher import teacher_example


def _teacher_turn(team, protocol_path, turn, folder, seed):
    """Emit the same evidence as a local decode. Teacher calls have no policy likelihood."""
    started = time.monotonic()
    protocol, protocol_sha = read_json_with_digest(protocol_path)
    folder.mkdir()
    manifest, manifest_sha = read_json_with_digest(team.model / "quiblet-manifest.json")
    request = {
        "protocol": protocol,
        "protocol_sha256": protocol_sha,
        "model_directory": str(team.model),
        "model_manifest": manifest,
        "model_manifest_sha256": manifest_sha,
        "kind": "qwen",
        "generator_sha256": gen.sha(gen.__file__),
        "seed": team.seed,
        "sampling_seed": seed,
        "actor": "teacher",
    }
    gen.write(folder / "request.json", request)
    answer = team.teacher.respond(protocol, turn=turn)
    receipt = team.teacher.last_receipt
    team.record["paid_usd"] += receipt["paid_usd"]
    team.record["paid_eur"] = team.record.get("paid_eur", 0) + receipt["paid_eur"]
    example = teacher_example(protocol, answer, team.tokenizer)
    prompt, tokens = example["prompt"], example["tokens"]
    raw = team.tokenizer.decode(tokens, skip_special_tokens=False)
    final, reasoning = gen.extract_native_response(raw, "stop", team.config["enable_thinking"])
    gen.write(folder / "prompt-tokens.json", prompt)
    gen.write(folder / "response-tokens.json", tokens)
    (folder / "raw-response.txt").write_text(raw)
    (folder / "final-response.txt").write_text(final)
    (folder / "reasoning-response.txt").write_text(reasoning)
    generation = {
        "status": "response_ready",
        "finish_reason": "stop",
        "teacher": receipt,
        "request_sha256": gen.sha(folder / "request.json"),
        "paid_usd": receipt["paid_usd"],
        "final_response": final,
        "reasoning_content": reasoning,
        "prompt_tokens_sha256": gen.sha(folder / "prompt-tokens.json"),
        "response_tokens_sha256": gen.sha(folder / "response-tokens.json"),
        "prompt_tokens": len(prompt),
        "recorded_generation_tokens": len(tokens),
        "generation_tokens": len(tokens),
        "sampling_seed": seed,
        "seed": team.seed,
        "raw_sha256": gen.sha(folder / "raw-response.txt"),
        "final_response_sha256": gen.sha(folder / "final-response.txt"),
        "reasoning_sha256": gen.sha(folder / "reasoning-response.txt"),
        "total_seconds": time.monotonic() - started,
    }
    if event := team.control.poll():
        generation.update(status="error", supervision=event, termination_detail=event["reason"])
    gen.write(folder / "generation.json", generation)
    return generation


def tokenizer_for(directory):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        str(directory), trust_remote_code=False, local_files_only=True, fix_mistral_regex=False
    )


class EpisodeControl(ExecutionControl):
    def __init__(self, parent, **kwargs):
        super().__init__(**kwargs)
        self.parent = parent

    def poll(self):
        return (self.parent and self.parent.poll()) or super().poll()


class Episode(Team):
    """Reuse the frozen controller. Branches share a logical clock, never a wall timer."""

    interpretation = "Learning study. See actor and branch provenance before comparison."

    def __init__(self, config, model, case, output, *, registered_case, **options):
        self.registered_case = dict(registered_case)
        self.screen_qualification = None
        super().__init__(config, model, case, output, **options)

    def require_case(self, *, resume, exploratory):
        entry = self.registered_case
        if exploratory or self.config.get("learning_offline") is not True:
            raise ValueError("Learning requires offline tools and a qualified case")
        if (
            entry.get("split") not in ("train", "development")
            or Path(entry["directory"]).resolve() != self.case
        ):
            raise ValueError("Learning case differs from the registration")
        if "screen" in gen.read(self.case / "private.json"):
            self.screen_qualification = require_screen_qualification(entry)
        else:
            load_panel(entry)
            super().require_case(resume=resume, exploratory=False)

    def at_turn_limit(self, meta):
        limit = meta["max_turns"]
        if type(limit) is not int or limit < 1:
            raise ValueError("Learning episodes require a positive decision ceiling")
        return len(self.record["turns"]) - meta["start_turn"] >= limit

    def start(self, meta, teacher=None, *, parent=None, pause=None):
        try:
            if (
                meta["case_sha256"] != fingerprint(self.registered_case)
                or meta["split"] != self.registered_case["split"]
                or self.record["private_sha256"] != self.registered_case["private_sha256"]
            ):
                raise ValueError("Episode belongs to another learning case")
            if self.screen_qualification is not None:
                if (
                    self.record.get("resume_count")
                    and self.record.get("screen_qualification_sha256") != self.screen_qualification
                ):
                    raise ValueError("Screen qualification changed before resume")
                self.record["screen_qualification_sha256"] = self.screen_qualification
            taken = len(self.record["turns"]) - meta["start_turn"]
            if taken < 0 or self.at_turn_limit(meta) or self.record["pending"] is not None:
                raise ValueError("Uncommitted snapshot")
            require_healthy_workers(self.record)
            self.meta = meta
            self.initial_turn = len(self.record["turns"])
            self.pause = pause
            self.teacher = teacher
            if teacher:
                if meta["split"] != "train" or meta["actor"] != "teacher" or not meta["assisted"]:
                    raise ValueError("Teachers can only act on training cases")
                self.tokenizer = tokenizer_for(self.model)
                teacher.authorize_training_case(self.bundle, self.config)
                teacher.resume(taken)
            elif meta["actor"] != "student":
                raise ValueError("Missing teacher")
            self.record["learning"] = meta
            self.record.pop("termination", None)
            self.record["interpretation"] = self.interpretation
            self.record["deadline_unix_seconds"] = meta["deadline"]
            self.remaining = meta["wall_seconds"] - self.prior_wall
            setup = time.monotonic() - self.started
            self.control = EpisodeControl(
                parent,
                stop_path=self.output / "STOP",
                deadline_unix_seconds=time.time() + self.remaining - setup,
            )
            self.actions.control = self.control
            if teacher:
                teacher.before_dispatch = self.check_dispatch
            self.save()
        except BaseException:
            self.lock.close()
            raise
        # A terminal attempt needs receipts, token data and residuals. Scratch
        # KV caches are multi-GB and cannot be shared across policy versions.
        with tempfile.TemporaryDirectory(dir=self.output.parent) as temp:
            self.kv = Path(temp)
            return self.run()

    def check_dispatch(self):
        if event := self.control.poll():
            raise InterruptedError(event["reason"])

    def context_time(self):
        elapsed = 0 if len(self.record["turns"]) == self.initial_turn else time.monotonic() - self.started
        return self.meta["deadline"] - self.remaining + elapsed

    def generate_turn(self, protocol, turn, role, folder, **options):
        seed = flow.turn_sampling_seed(self.meta["arm_seed"], turn)
        if self.teacher:
            return _teacher_turn(self, protocol, turn, folder, seed)
        if "prefix_cache_directory" in options:
            options["prefix_cache_directory"] = self.kv / role
        if turn == self.initial_turn:
            options["prefix_cache_parent"] = None
        return super().generate_turn(
            protocol,
            turn,
            role,
            folder,
            **{
                **options,
                "sampling_seed": seed,
                "learning": {"policy": self.meta["policy"], "capture": self.meta["capture"]},
            },
        )

    def after_turn(self):
        # Do not pay for another teacher turn or train a correction on a
        # broken workspace. Ordinary tool errors stay available for revision.
        require_healthy_workers(self.record)
        if self.record["phase"] != "developing":
            return
        if self.at_turn_limit(self.meta):
            self.record.update(phase="stopped", termination="turn_limit")
        elif self.pause and self.pause.exists():
            self.record["phase"] = "paused"
