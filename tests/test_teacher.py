"""Use only synthetic public episodes. No HTTP, credentials, weights or model generation."""

import hashlib
import json
from io import BytesIO

import pytest

from quiblet import investigator as gen, research_investigator as flow
from quiblet.cases import QUALIFIED_CAUSAL_CHECKPOINTS
from quiblet.learning import teacher_api, teacher_public
from quiblet.learning.teacher import make_teacher, native_answer, teacher_example
from quiblet.supervision import fingerprint
from quiblet.team_prompts import system_prompt, task_message
from quiblet.workspace_tools import team_tools
from quiblet_fixtures.teacher import PACK, ROOT, hosted


@pytest.fixture(autouse=True)
def forbid_network(monkeypatch):
    def blocked(*args, **kwargs):
        pytest.fail("Unexpected HTTP attempt")

    original = teacher_api._post
    monkeypatch.setattr(teacher_api, "_post", blocked)
    return original


@pytest.fixture()
def protocol(tmp_path):
    config = gen.read(ROOT / "configs/investigator_bonsai_from_scratch.json")
    config["learning_offline"] = True
    gen.write(tmp_path / "case.json", {"interface": QUALIFIED_CAUSAL_CHECKPOINTS})
    briefing = {
        "role": "lead",
        "command_index": [],
        "tested_candidates": [],
        "host_notices": [{"message": "PRIVATE HOST NOTE"}],
    }
    tools = team_tools(config=config)
    assistant, _ = flow.parse_native_calls(
        native_answer({"action": "python", "code": "print(2)"}, tools), tools=tools
    )
    assistant.update(reasoning_content="PRIVATE THOUGHT", content="HISTORY PROSE")
    messages = [
        {"role": "system", "content": system_prompt(config)},
        task_message(tmp_path, ".", config=config),
        {"role": "user", "content": "CURRENT INVESTIGATION\n" + json.dumps(briefing)},
        assistant,
        {
            "role": "tool",
            "tool_call_id": assistant["tool_calls"][0]["id"],
            "name": "python",
            "content": json.dumps(
                {
                    "stdout": {"text": "public observation"},
                    "execution_working_directory": "/Users/secret/project",
                    "stderr": {"text": 'File "/Users/secret/a.py": exception'},
                }
            ),
        },
    ]
    return {
        "messages": messages,
        "config": config,
        "tools": tools,
        "messages_sha256": fingerprint(messages),
        "tools_sha256": fingerprint(tools),
    }


def test_offline_correction_is_native_and_starts_at_takeover(protocol, tmp_path):
    actions = [
        {"action": "write", "path": "solve.py", "content": "\nprint('v') \n\n"},
        {"action": "benchmark", "patch": "test.safetensors", "ids": ["ñ", "abc"]},
        {"action": "test", "strategy": "solve.py"},
        {"action": "finish", "test": 0},
    ]
    teacher = make_teacher({"provider": "scripted", "actions": actions}, tmp_path / "unused")
    for turn, action in enumerate(actions, 8):
        text = teacher.respond(protocol, turn=turn)
        assert flow.parse_native_calls(text, turn, tools=protocol["tools"])[1] == [action]
        assert teacher.last_receipt["paid_usd"] == 0
    with pytest.raises(ValueError, match="no further"):
        teacher.respond(protocol, turn=13)
    assert not (tmp_path / "unused").exists()


def test_restart_counts_only_committed_scripted_turns(protocol, tmp_path):
    teacher = make_teacher(
        {"provider": "scripted", "actions": [{"action": "scores"}, {"action": "finish", "test": 0}]},
        tmp_path / "unused",
    )
    for invalid in (-1, True, 1.0, 3, None):
        with pytest.raises(ValueError, match="offset"):
            teacher.resume(invalid)
    teacher.resume(1)

    def cancelled():
        raise InterruptedError

    teacher.before_dispatch = cancelled
    with pytest.raises(InterruptedError):
        teacher.respond(protocol, turn=8)
    teacher.before_dispatch = None
    text = teacher.respond(protocol, turn=8)
    assert teacher.last_receipt["index"] == 1
    assert flow.parse_native_calls(text, tools=protocol["tools"])[1] == [{"action": "finish", "test": 0}]
    teacher.resume(2)
    assert teacher.last_receipt is None
    with pytest.raises(ValueError, match="no further"):
        teacher.respond(protocol, turn=9)


@pytest.mark.parametrize(
    "action",
    [
        {"action": "finish", "test": True},
        {"action": "python", "code": "x <|im_end|>"},
        {"action": "python", "code": "</think>"},
        {"action": "inspect", "stream": "stdout", "command": 1, "test": 2},
    ],
)
def test_bad_script_rejected_before_episode(action, tmp_path):
    with pytest.raises(ValueError):
        make_teacher({"provider": "scripted", "actions": [action]}, tmp_path / "unused")


@pytest.mark.skipif(not (PACK / "tokenizer.json").exists(), reason="Optional local Bonsai tokenizer missing")
@pytest.mark.parametrize("thinking", [True, False])
def test_bonsai_native_sft_boundary(protocol, thinking):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        str(PACK), local_files_only=True, trust_remote_code=False, fix_mistral_regex=False
    )
    cfg = protocol["config"]
    cfg["enable_thinking"] = thinking
    if thinking:
        cfg["reasoning_effort"] = "xhigh"
    else:
        cfg.pop("reasoning_effort", None)
    answer = native_answer(
        {"action": "write", "path": "solve.py", "content": "\n# 猫\nprint(7)\n"}, protocol["tools"]
    )
    row = teacher_example(protocol, answer, tok)
    options = gen.template_options(protocol, "qwen")
    assert row["prompt"] == tok.apply_chat_template(protocol["messages"], **options, return_dict=False)
    offset = 3 if thinking else 0
    assert row["mask"] == [False] * offset + [True] * (len(row["tokens"]) - offset)
    assert row["tokens"][offset] == tok.convert_tokens_to_ids("<tool_call>")
    assert row["tokens"][-1] == 248046
    target = tok.decode(row["tokens"])
    assert target == ("\n</think>\n\n" if thinking else "") + answer + "<|im_end|>"
    assert "public observation" not in target and "PRIVATE" not in target
    assistant, _ = flow.parse_native_calls(answer, tools=protocol["tools"])
    options.update(add_generation_prompt=False, tokenize=False)
    rendered = tok.apply_chat_template([*protocol["messages"], assistant], **options)
    assert tok.decode(row["prompt"] + row["tokens"]) + "\n" == rendered
    with pytest.raises(ValueError, match="commentary"):
        teacher_example(protocol, "Hidden reasoning\n" + answer, tok)
    cfg["device_context_tokens"] = len(row["prompt"]) + len(row["tokens"]) - 1
    with pytest.raises(ValueError, match="context"):
        teacher_example(protocol, answer, tok)


@pytest.fixture
def api(monkeypatch):
    requests = []
    response = {
        "id": "test-response",
        "status": "completed",
        "model": "gpt-6.2-sol",
        "service_tier": "default",
        "usage": {
            "input_tokens": 1200,
            "output_tokens": 300,
            "input_tokens_details": {"cached_tokens": 200, "cache_write_tokens": 400},
            "output_tokens_details": {"reasoning_tokens": 220},
        },
        "output": [
            {"type": "reasoning", "summary": "DO NOT STORE"},
            {"type": "function_call", "name": "scores", "arguments": '{"view":"losses"}'},
        ],
    }

    def post(path, body, *, api_key, client_request_id):
        requests.append((path, json.loads(body)))
        if path == "/v1/responses/input_tokens":
            return {"object": "response.input_tokens", "input_tokens": 1200}, 54, "count"
        assert path == "/v1/responses"
        if response.get("timeout"):
            raise TimeoutError
        return response, 432, "request"

    monkeypatch.setattr(teacher_api, "_post", post)
    return requests, response


def test_credential_only_reaches_http_header(monkeypatch, forbid_network, api, protocol, tmp_path):
    from quiblet.learning.study import Broker

    _, response = api
    key = "test-credential-private"
    ids = []
    ledger = tmp_path / "ledger"

    class HttpFixture:
        status = 200

        def __init__(self, host, timeout):
            assert host == "api.openai.com"

        def request(self, method, path, *, body, headers):
            assert method == "POST" and key.encode() not in body
            assert headers["Authorization"] == "Bearer " + key
            assert "OPENAI_API_KEY" not in teacher_api.os.environ
            ids.append(headers["X-Client-Request-Id"])
            self.path = path
            if path == "/v1/responses":
                assert json.loads(ledger.read_text())["client_request_id"] == ids[-1]
                assert json.loads(body)["prompt_cache_options"] == {"ttl": "30m"}
            else:
                assert path == "/v1/responses/input_tokens"

        def getresponse(self):
            return self

        def read(self, size):
            count = {"object": "response.input_tokens", "input_tokens": 1200}
            return json.dumps(response if self.path == "/v1/responses" else count).encode()

        def getheader(self, name):
            return "req_test"

        def close(self):
            pass

    monkeypatch.setattr(teacher_api.os, "environ", {})
    monkeypatch.setattr(teacher_api.http.client, "HTTPSConnection", HttpFixture)
    monkeypatch.setattr(teacher_api, "_post", forbid_network)
    teacher = make_teacher(hosted(), ledger)
    actor = Broker(teacher, key)
    actor.before_dispatch = lambda: None
    actor.authorize_training_case(tmp_path, protocol["config"])
    text = actor.respond(protocol, turn=1)
    assert len(set(ids)) == 2 and ids[-1] == actor.last_receipt["client_request_id"]
    assert key not in text + repr(teacher.__dict__) + ledger.read_text() + repr(protocol)
    assert "OPENAI_API_KEY" not in teacher_api.os.environ
    protocol["messages"][-1]["content"] = json.dumps({"stdout": {"text": key}})
    protocol["messages_sha256"] = fingerprint(protocol["messages"])
    with pytest.raises(ValueError, match="credentials"):
        actor.respond(protocol, turn=2)
    assert len(ids) == 2 and key not in ledger.read_text()


def test_hosted_sequential_tools_only_export_public_state(api, protocol, tmp_path):
    requests, response = api
    ledger = tmp_path / "ledger.jsonl"
    teacher = make_teacher(hosted(), ledger)
    with pytest.raises(ValueError, match="authorized"):
        teacher.respond(protocol, turn=1)
    assert requests == []
    teacher.authorize_training_case(tmp_path, protocol["config"])
    teacher.resume(0)
    messages = protocol["messages"]
    recall = {"action": "recall", "id": "art_ex"}
    call, _ = flow.parse_native_calls(native_answer(recall, protocol["tools"]), 1, tools=protocol["tools"])
    messages.extend(
        [
            call,
            {
                "role": "tool",
                "name": "recall",
                "tool_call_id": call["tool_calls"][0]["id"],
                "content": '{"content":"ARCHIVED PRIVATE THOUGHT"}',
            },
            {
                "role": "user",
                "content": 'Host update {"turn":2,"turns_left":3,"seconds_left":27,'
                '"public_experiment":{"recovered":[2,3]}}',
            },
        ]
    )
    protocol["messages_sha256"] = fingerprint(messages)
    answer = teacher.respond(protocol, turn=2)
    assert len(requests) == 2
    count, body = [r[1] for r in requests]
    assert all(body[k] == v for k, v in count.items())
    assert body["store"] is False and body["parallel_tool_calls"] is False
    assert body["tool_choice"] == "required" and "max_output_tokens" not in count
    assert not {"search", "recall", "research"} & {t["name"] for t in body["tools"]}
    assert "public observation" in body["input"] and "recovered" in body["input"]
    assert json.loads(body["input"])["history"][-1]["turns_left"] == 3
    for excluded in ("PRIVATE", "HISTORY PROSE", "secret", "generator_sha256", "sampling_guidance"):
        assert excluded not in json.dumps(requests)
    assert "DO NOT STORE" not in answer + ledger.read_text()
    assert flow.parse_native_calls(answer, tools=protocol["tools"])[1] == [
        {"action": "scores", "view": "losses"}
    ]
    receipt = teacher.last_receipt
    assert receipt["paid_usd"] == 0.006525 and receipt["paid_eur"] == 0.0071775
    assert receipt["usage"] == response["usage"]
    assert json.loads(ledger.read_text().splitlines()[0])["reserved"]["paid_usd"] == 0.05495
    teacher.resume(1)
    with pytest.raises(ValueError, match="Duplicate"):
        teacher.respond(protocol, turn=2)
    assert len(requests) == 2


@pytest.mark.parametrize(
    "option",
    [
        {"budget_usd": 101},
        {"overhead_factor": 0},
        {"eur_per_usd": float("nan")},
        {"prices_valid_until": "2001-01-01"},
        {"prices_valid_until": "2099-01-01"},
        {"model": "unknown"},
        {"api_key": "do-not-read-keys"},
    ],
)
def test_reject_unsafe_configuration(option, tmp_path):
    with pytest.raises(ValueError):
        make_teacher(hosted(**option), tmp_path / "ledger")


def _authorized(ledger, protocol, **terms):
    teacher = make_teacher(hosted(**terms), ledger)
    teacher.authorize_training_case(ledger.parent, protocol["config"])
    return teacher


def test_historical_settings_never_authorize_dispatch(protocol, tmp_path):
    old = hosted(prices_valid_until="2001-01-01")
    teacher_api.validate(old, skip_expiry=True)
    for bad in ({"budget_usd": 101}, {"prices_valid_until": "invalid"}, {"prices_valid_until": "2099-01-01"}):
        with pytest.raises(ValueError):
            teacher_api.validate({**old, **bad}, skip_expiry=True)
    teacher = _authorized(tmp_path / "ledger", protocol)
    teacher.config = old
    with pytest.raises(ValueError, match="pricing"):
        teacher.respond(protocol, turn=1)


def test_wait_for_ledger_is_cancellable(protocol, tmp_path, monkeypatch):
    teacher = _authorized(tmp_path / "ledger", protocol)
    contended = []

    def lock(fd, options):
        assert options & teacher_api.fcntl.LOCK_NB and not contended
        contended.append(fd)
        raise BlockingIOError

    def stop():
        if contended:
            raise InterruptedError

    monkeypatch.setattr(teacher_api.fcntl, "flock", lock)
    teacher.before_dispatch = stop
    with pytest.raises(InterruptedError):
        teacher.respond(protocol, turn=1)


def test_ledger_replacement_during_count_prevents_payment(protocol, tmp_path, api):
    requests, _ = api
    ledger = tmp_path / "ledger"
    teacher = _authorized(ledger, protocol)

    def replace_after_count():
        if requests:
            ledger.rename(tmp_path / "old")
            ledger.touch()

    teacher.before_dispatch = replace_after_count
    with pytest.raises(ValueError, match="unaliased"):
        teacher.respond(protocol, turn=1)
    assert [path for path, _ in requests] == ["/v1/responses/input_tokens"]


@pytest.mark.parametrize("stage", ["locked", "counted", "reserved"])
def test_guard_stops_before_transmission_and_releases_only_unsent_holds(stage, api, protocol, tmp_path):
    requests, _ = api
    ledger = tmp_path / "ledger"
    teacher = _authorized(ledger, protocol)

    def stop():
        if (
            (stage == "locked" and ledger.exists())
            or (stage == "counted" and requests)
            or (stage == "reserved" and ledger.exists() and ledger.read_bytes())
        ):
            raise InterruptedError

    teacher.before_dispatch = stop
    with pytest.raises(InterruptedError):
        teacher.respond(protocol, turn=1)
    assert len(requests) == int(stage != "locked")
    assert all(path.endswith("input_tokens") for path, _ in requests)
    events = [json.loads(row)["event"] for row in ledger.read_text().splitlines()]
    assert events == (["reserved", "cancelled_before_send"] if stage == "reserved" else [])
    teacher.before_dispatch = None
    teacher.respond(protocol, turn=1)
    assert sum(path == "/v1/responses" for path, _ in requests) == 1


@pytest.mark.parametrize("failure", ["timeout", "wrong_rate", "wrong_ttl", "negative_usage"])
def test_uncertain_cost_holds_across_restarts(api, protocol, tmp_path, failure):
    requests, response = api
    if failure == "timeout":
        response["timeout"] = True
    elif failure == "wrong_rate":
        response["service_tier"] = "priority"
    elif failure == "wrong_ttl":
        response["usage"]["input_tokens_details"]["cache_write_tokens_details"] = {
            "ttl_12h_tokens": 1,
            "ttl_30m_tokens": 399,
        }
    else:
        response["usage"]["output_tokens"] = -1
    for error in ((TimeoutError, ValueError), ValueError):
        teacher = _authorized(tmp_path / "ledger", protocol)
        with pytest.raises(error):
            teacher.respond(protocol, turn=1)
    assert len(requests) == 2


def test_interrupted_ledger_write_prevents_another_dispatch(protocol, tmp_path):
    ledger = tmp_path / "ledger"
    ledger.write_bytes(b'{"event":"reserved","request_sha256":')
    teacher = _authorized(ledger, protocol)
    with pytest.raises(ValueError):
        teacher.respond(protocol, turn=1)


@pytest.mark.parametrize(
    "damage",
    [
        "lost_pair",
        "missing_ledger",
        "missing_mark",
        "stale_mark",
        "reordered_pairs",
        "wrong_count",
        "bad_digest",
    ],
)
def test_paid_history_cannot_disappear_or_change_between_runs(api, protocol, tmp_path, damage):
    requests, _ = api
    ledger = tmp_path / "ledger.jsonl"
    head = tmp_path / "ledger.jsonl.head"

    def run(turn):
        protocol["messages"][-1]["content"] = json.dumps({"command": turn})
        protocol["messages_sha256"] = fingerprint(protocol["messages"])
        teacher = _authorized(ledger, protocol)
        teacher.respond(protocol, turn=turn)

    run(1)
    first, first_mark = ledger.read_bytes(), head.read_bytes()
    run(2)
    raw = ledger.read_bytes()
    mark = json.loads(head.read_bytes())
    assert mark == {"count": 4, "sha256": hashlib.sha256(raw).hexdigest()}
    if damage == "lost_pair":
        ledger.write_bytes(first)
    elif damage == "missing_ledger":
        ledger.unlink()
    elif damage == "missing_mark":
        head.unlink()
    elif damage == "stale_mark":
        head.write_bytes(first_mark)
    elif damage == "reordered_pairs":
        ledger.write_bytes(raw[len(first) :] + first)
    elif damage == "wrong_count":
        head.write_bytes(teacher_api._wire({**mark, "count": 2}) + b"\n")
    else:
        head.write_bytes(teacher_api._wire({**mark, "sha256": "0" * 64}) + b"\n")
    with pytest.raises(ValueError, match="ledger"):
        run(3)
    assert len(requests) == 4  # No third token-count or generation request.
    if damage == "missing_ledger":
        assert not ledger.exists()


@pytest.mark.parametrize("interrupt_at", [1, 2])
def test_interrupted_mark_commit_blocks_restart(api, protocol, tmp_path, monkeypatch, interrupt_at):
    requests, _ = api
    ledger = tmp_path / "ledger"
    head = tmp_path / "ledger.head"
    replace = teacher_api.os.replace

    def interrupted(source, dest):
        if dest == head and len(ledger.read_bytes().splitlines()) == interrupt_at:
            raise OSError("interrupted publication")
        return replace(source, dest)

    teacher = _authorized(ledger, protocol)
    with monkeypatch.context() as patch:
        patch.setattr(teacher_api.os, "replace", interrupted)
        with pytest.raises(OSError, match="interrupted publication"):
            teacher.respond(protocol, turn=1)
    assert len(requests) == interrupt_at
    other = _authorized(ledger, protocol)
    with pytest.raises(ValueError, match="ledger"):
        other.respond(protocol, turn=1)
    assert len(requests) == interrupt_at


def test_truncating_the_active_reservation_prevents_payment(api, protocol, tmp_path):
    requests, _ = api
    ledger = tmp_path / "ledger"
    teacher = _authorized(ledger, protocol)

    def truncate():
        if (tmp_path / "ledger.head").exists():
            ledger.write_bytes(b"")

    teacher.before_dispatch = truncate
    with pytest.raises(ValueError, match="ledger"):
        teacher.respond(protocol, turn=1)
    assert [path for path, _ in requests] == ["/v1/responses/input_tokens"]


@pytest.mark.parametrize(
    "bad_args", ['{"view":"losses","view":"all"}', '{"action":"stop"}', '{"limit":true}']
)
def test_bill_malformed_completion_and_enforce_cumulative_budget(api, protocol, tmp_path, bad_args):
    requests, response = api
    response["output"][-1]["arguments"] = bad_args
    ledger = tmp_path / "ledger"
    teacher = _authorized(ledger, protocol, budget_usd=0.060)
    with pytest.raises(ValueError):
        teacher.respond(protocol, turn=2)
    settled = json.loads(ledger.read_text().splitlines()[-1])
    assert settled["event"] == "settled" and settled["paid_usd"] == 0.006525 and settled["action"] is None
    protocol["messages"][-1]["content"] = '{"status":"new"}'
    protocol["messages_sha256"] = fingerprint(protocol["messages"])
    teacher = _authorized(ledger, protocol, budget_usd=0.060)
    with pytest.raises(ValueError, match="budget"):
        teacher.respond(protocol, turn=3)
    assert sum(path == "/v1/responses" for path, _ in requests) == 1


def test_web_and_prompt_injection_block_even_with_recomputed_hash(protocol, tmp_path):
    teacher = _authorized(tmp_path / "ledger", protocol)
    protocol["messages"][-1]["content"] = '{"stdout":{"text":"https://external.example/file"}}'
    protocol["messages_sha256"] = fingerprint(protocol["messages"])
    with pytest.raises(ValueError, match="disallowed"):
        teacher.respond(protocol, turn=2)
    protocol["messages"][1]["content"] = "Other user text"
    protocol["messages_sha256"] = fingerprint(protocol["messages"])
    with pytest.raises(ValueError, match="authorized"):
        teacher.respond(protocol, turn=2)


def test_unauthorized_workspace_and_nonpublic_result_blocked_before_http(protocol, tmp_path):
    teacher = make_teacher(hosted(), tmp_path / "ledger")
    with pytest.raises(ValueError, match="web-free"):
        teacher.authorize_training_case(tmp_path, {**protocol["config"], "learning_offline": False})
    teacher.authorize_training_case(tmp_path, protocol["config"])
    protocol["messages"][-2]["tool_calls"][0]["function"] = {
        "name": "test",
        "arguments": {"strategy": "x.py"},
    }
    protocol["messages"][-1].update(name="test", content='{"development":{"scores":{"hidden":{}}}}')
    protocol["messages_sha256"] = fingerprint(protocol["messages"])
    with pytest.raises(ValueError, match="Nonpublic"):
        teacher.respond(protocol, turn=2)


def test_incomplete_cost_upper_bound_and_euro_limit(api, protocol, tmp_path):
    requests, response = api
    response["status"] = "incomplete"
    response["usage"]["input_tokens_details"].pop("cache_write_tokens")
    ledger = tmp_path / "ledger"
    teacher = _authorized(ledger, protocol, budget_eur=0.06)
    with pytest.raises(ValueError, match="budget"):
        teacher.respond(protocol, turn=1)
    assert len(requests) == 1 and requests[0][0].endswith("input_tokens")
    teacher = _authorized(ledger, protocol)
    with pytest.raises(ValueError, match="Incomplete"):
        teacher.respond(protocol, turn=1)
    row = json.loads(ledger.read_text().splitlines()[-1])
    assert row["cache_write_upper_bound"] and row["paid_usd"] == 0.0069


def test_teacher_projection_removes_metadata_and_local_paths_in_keys():
    inventory = {"/Users/example/work/a.py": 1, "b.py": 2, "Private": "hidden"}
    assert teacher_public._clean({"changed_files": inventory}) == {"changed_files": {"b.py": 2}}


@pytest.mark.parametrize("change", [{"client_request_id": "other"}, {"turn": 2}, {"paid_eur": 0.04}])
def test_settlement_must_match_one_reservation_and_both_limits(change):
    common = dict(
        provider="openai",
        model="fixture",
        turn=1,
        case_sha256="case",
        request_sha256="request",
        client_request_id="first",
    )
    reserved = dict(common, event="reserved", reserved=dict(paid_usd=0.02, paid_eur=0.03))
    settled = dict(common, event="settled", paid_usd=0.01, paid_eur=0.02)

    def balance(*events):
        stream = BytesIO(
            b"".join(teacher_api._wire(dict(row, checksum=fingerprint(row))) + b"\n" for row in events)
        )
        return teacher_api._balance(stream, dict(budget_usd=1, budget_eur=1), ("case", "next"))

    assert str(balance(reserved, settled)["eur"]) == "0.98"
    with pytest.raises(ValueError):
        balance(reserved, {**settled, **change})
    with pytest.raises(ValueError, match="Duplicate"):
        balance(reserved, settled, reserved, settled)
