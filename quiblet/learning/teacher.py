"""One proposed action per turn. The Team executes it, the independent grader admits SFT data."""

import copy
import hashlib
import json
import re
from pathlib import Path

from .. import investigator as gen, research_investigator as flow
from ..supervision import fingerprint
from ..team_memory import _complete_messages
from ..team_prompts import system_prompt, task_message
from ..workspace_tools import team_tools
from . import teacher_api
from .teacher_public import LOCAL_ONLY, public_state

_END = "<|im_end|>"
_MARKERS = re.compile(r"<\||</?(?:think|tool_call|tool_response|parameter|function)\b")


def _validate(protocol):
    options = gen.template_options(protocol, "qwen")
    messages = protocol["messages"]
    _complete_messages(messages)
    if protocol.get("messages_sha256") != fingerprint(messages):
        raise ValueError("Changed teacher conversation")
    if protocol["tools"] != team_tools(config=protocol["config"]):
        raise ValueError("Teacher requires the local Team schemas")
    return options


def native_answer(action, tools):
    """Render only validated, explicitly supplied arguments. Preserve whitespace in code."""
    arguments = dict(action)
    name = arguments.pop("action")
    expected = flow.validate_native_action(name, arguments, tools=tools)
    lines = ["<tool_call>", f"<function={name}>"]
    for key, value in arguments.items():
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        if _MARKERS.search(text):
            raise ValueError("Ambiguous native action argument")
        lines.extend([f"<parameter={key}>", text, "</parameter>"])
    answer = "\n".join([*lines, "</function>", "</tool_call>"])
    _, actions = flow.parse_native_calls(answer, tools=tools)
    if actions != [expected]:
        raise ValueError("Rendered action failed to round-trip")
    return answer


def teacher_example(protocol, answer, tokenizer):
    """Encode a verified decision without merging BPE across the generation boundary."""
    options = _validate(protocol)
    tools = protocol["tools"]
    assistant, actions = flow.parse_native_calls(answer, tools=tools)
    if assistant["content"] or len(actions) != 1:
        raise ValueError("Expected one native action without commentary")
    function = assistant["tool_calls"][0]["function"]
    if answer != native_answer({"action": function["name"], **function["arguments"]}, tools):
        raise ValueError("Noncanonical teacher answer")
    prompt = list(tokenizer.apply_chat_template(protocol["messages"], **options, return_dict=False))
    prefix = tokenizer.decode(prompt, skip_special_tokens=False)
    thinking = options["enable_thinking"]
    gen.validate_prompt_prefix(prefix, thinking)
    # The generation prefix already opened <think> in thinking mode. Close
    # the empty block exactly as the native template does for a tool reply.
    continuation = ("\n</think>\n\n" if thinking else "") + answer + _END
    tokens = list(tokenizer.encode(continuation, add_special_tokens=False))
    stop = tokenizer.encode(_END, add_special_tokens=False)
    if len(stop) != 1 or tokens[-1:] != stop or stop[0] in tokens[:-1]:
        raise ValueError("Missing or ambiguous Bonsai end-of-action token")
    if tokenizer.decode(prompt + tokens, skip_special_tokens=False) != prefix + continuation:
        raise ValueError("The tokenizer changed the assistant action or prompt boundary")
    final, reasoning = gen.extract_native_response(continuation, "stop", thinking)
    if final != answer or reasoning.strip():
        raise ValueError("Unexpected teacher reasoning or action change")
    config = protocol["config"]
    limit = config.get("device_context_tokens") or tokenizer.model_max_length
    if len(prompt) > config["team"]["max_prompt_tokens"] or len(prompt) + len(tokens) > limit:
        raise ValueError("The full teacher example exceeds Bonsai context")
    # The teacher supplied an action, not the decision to stop thinking.
    # Keep the template transition as conditioning without rewarding an
    # immediate close on every xhigh student turn.
    target = list(tokenizer.encode(answer + _END, add_special_tokens=False))
    if not target or tokens[-len(target) :] != target:
        raise ValueError("Teacher action does not begin at a token boundary")
    offset = len(tokens) - len(target)
    return {"prompt": prompt, "tokens": tokens, "mask": [False] * offset + [True] * len(target)}


class Teacher:
    """Create one per episode. Scripted actions start at takeover, even on a later turn."""

    def __init__(self, config, ledger_path):
        self.config = copy.deepcopy(config)
        self.ledger_path = ledger_path
        self.last_receipt = None
        self.before_dispatch = None
        self._opening = None
        self._case = None
        self._investigator = None
        self._next = 0

    def resume(self, completed: int):
        """Restore the count of committed teacher turns, excluding the student prefix."""
        scripted = self.config["provider"] == "scripted"
        if (
            type(completed) is not int
            or completed < 0
            or (scripted and completed > len(self.config["actions"]))
        ):
            raise ValueError("Invalid teacher offset")
        # Hosted requests are stateless. The ledger, never this counter,
        # decides whether another paid request is permitted.
        if scripted:
            self._next = completed
        self.last_receipt = None

    def authorize_training_case(self, bundle: Path, investigator_config: dict):
        """Called only by the host after train partition and resource authorization."""
        self._opening = None
        if self.config["provider"] == "openai" and investigator_config.get("learning_offline") is not True:
            raise ValueError("Hosted teaching requires a web-free training workspace")
        self._case = gen.sha(Path(bundle) / "case.json")
        self._investigator = fingerprint(investigator_config)
        self._opening = [
            {"role": "system", "content": system_prompt(investigator_config)},
            task_message(bundle, ".", config=investigator_config),
        ]

    def respond(self, protocol, *, turn: int, api_key=None) -> str:
        self.last_receipt = None
        if type(turn) is not int or turn < 0:
            raise ValueError("Invalid teacher turn")
        _validate(protocol)
        if self.config["provider"] == "scripted":
            if self._next >= len(self.config["actions"]):
                raise ValueError("Scripted teacher has no further actions")
            if self.before_dispatch is not None:
                self.before_dispatch()
            action = self.config["actions"][self._next]
            answer = native_answer(action, protocol["tools"])
            receipt = {
                "provider": "scripted",
                "model": "scripted",
                "turn": turn,
                "request_sha256": fingerprint(protocol),
                "script_sha256": fingerprint(self.config),
                "index": self._next,
                "action": action["action"],
                "usage": {},
                "paid_usd": 0,
                "paid_eur": 0,
            }
            self._next += 1
        else:
            if (
                self._opening is None
                or protocol["messages"][:2] != self._opening
                or fingerprint(protocol["config"]) != self._investigator
            ):
                raise ValueError("Expected the authorized public training task")
            tools = [t for t in protocol["tools"] if t["function"]["name"] not in LOCAL_ONLY]
            public = public_state(protocol)
            answer, receipt = teacher_api.request(
                self.config,
                self.ledger_path,
                self._case,
                turn,
                public,
                tools,
                native_answer,
                before_dispatch=self.before_dispatch,
                api_key=api_key,
            )
        self.last_receipt = {**receipt, "answer_sha256": hashlib.sha256(answer.encode()).hexdigest()}
        return answer


def make_teacher(config: dict, ledger_path: Path) -> Teacher:
    if config.get("provider") == "scripted":
        if (
            set(config) != {"provider", "actions"}
            or not isinstance(config["actions"], list)
            or not config["actions"]
        ):
            raise ValueError("Supply a nonempty scripted action list")
        # Initial syntax validation. respond() rechecks each call under the actual episode schema.
        inline = any(
            isinstance(a, dict) and a.get("action") == "test" and "code" in a for a in config["actions"]
        )
        tools = team_tools(
            config={
                "learning_offline": True,
                "edit_study": inline,
                "team": {"continuity": {"track_patches": True}},
            }
        )
        for action in config["actions"]:
            if not isinstance(action, dict) or not isinstance(action.get("action"), str):
                raise ValueError("Invalid scripted action")
            native_answer(action, tools)
    elif config.get("provider") == "openai":
        teacher_api.validate(config)
        ledger_path = Path(ledger_path)
    else:
        raise ValueError("Expected scripted or openai teacher")
    return Teacher(config, ledger_path)
