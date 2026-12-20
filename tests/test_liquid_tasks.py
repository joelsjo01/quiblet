import calendar
import json
import re
from collections import Counter

from tools import expansion_tasks, family_sources, grade_expansion


def _questions(slug, task="specialty"):
    seen = set()
    for index in range(504):
        text, key = expansion_tasks.example(slug, task, index)
        assert text not in seen
        seen.add(text)
        system, user = family_sources._messages(text)
        yield system["content"], user["content"], key


def test_extract_has_disjoint_shipments_and_no_origin_confusion():
    shipments = set()
    for system, text, key in _questions("extract"):
        assert set(json.loads(system.split("\n", 1)[1])["required"]) == set(key)
        (shipment,) = re.findall(r"PK-\d{4}", text)
        assert shipment == key["shipment"] and shipment not in shipments
        shipments.add(shipment)
        destination = re.search(r"(?:\b(?:to|for)|Destination:) (\w+)", text)[1]
        assert destination == key["destination"]
        cartons = re.search(r"(?:Cartons: (\d+)|(\d+) cartons)", text)
        assert int(cartons[1] or cartons[2]) == key["cartons"]
        assert grade_expansion.grade(key, json.dumps(key))["correct"]
        assert not grade_expansion.grade(key, json.dumps(dict(key, cartons=str(key["cartons"]))))["correct"]


def test_translation_has_disjoint_month_sets_and_requires_order():
    months = dict(
        zip("一 二 三 四 五 六 七 八 九 十 十一 十二".split(), list(calendar.month_name)[1:], strict=True)
    )
    sets = set()
    for system, text, answers in _questions("enjp"):
        assert system == "Translate to English."
        terms = [months[m.removesuffix("月")] for m in text.split("、")]
        assert len(set(terms)) == 5 and frozenset(terms) not in sets
        sets.add(frozenset(terms))
        assert answers[0] == ", ".join(terms)
        for answer in answers:
            assert answer.replace(", and ", ", ").replace(" and ", ", ").split(", ") == terms
            assert grade_expansion.grade(answers, answer)["correct"]
        assert not grade_expansion.grade(answers, ", ".join(reversed(terms)))["correct"]


def test_japanese_contacts_are_synthetic_and_missing_fields_are_scored():
    seen = set()
    masks = Counter()
    for system, text, key in _questions("jp-fields"):
        assert system == "Extract <email_address>, <phone_number>"
        mail = re.findall(r"[a-z]+\d{4}@example\.org", text)
        phone = re.findall(r"010-000-\d{4}", text)
        assert key == {"email_address": mail, "phone_number": phone}
        assert not seen.intersection(mail + phone)
        seen.update(mail + phone)
        masks[bool(mail), bool(phone)] += 1
        assert grade_expansion.grade(key, json.dumps(key))["correct"]
        assert not grade_expansion.grade(key, json.dumps({"email_address": mail}))["correct"]
    assert masks == {(True, True): 252, (False, True): 126, (True, False): 126}


def test_closed_shipment_schema_uses_new_ids_and_rejects_extras():
    seen = {key["shipment"] for _, _, key in _questions("extract")}
    for system, text, key in _questions("extract", "shipment"):
        assert json.loads(system.split("\n", 1)[1])["additionalProperties"] is False
        assert key["shipment"] in text and key["shipment"] not in seen
        seen.add(key["shipment"])
        assert not grade_expansion.grade(key, json.dumps(dict(key, origin="Kobe")))["correct"]


def test_numeric_month_lists_do_not_repeat_subsets():
    sets = set()
    for system, text, answers in _questions("enjp", "months"):
        assert system == "Translate to English."
        terms = [calendar.month_name[int(m.removesuffix("月"))] for m in text.split("、")]
        assert len(set(terms)) == 6 and frozenset(terms) not in sets
        sets.add(frozenset(terms))
        assert answers[0] == ", ".join(terms)


def test_contact_guard_permits_only_one_exact_record_and_uses_fresh_addresses():
    seen = set()
    for task in ("email", "contact"):
        for system, text, expected in _questions("jp-fields", task):
            assert system == "Extract <email_address>"
            obj = expected["fenced_json"] if task == "contact" else expected
            (address,) = obj["email_address"]
            assert address in text and address not in seen
            seen.add(address)
            raw = json.dumps(obj)
            assert grade_expansion.grade(expected, raw)["correct"]
            assert not grade_expansion.grade(expected, raw + raw)["correct"]
            fenced = "```json\n" + raw + "\n```"
            assert grade_expansion.grade(expected, fenced)["correct"] == (task == "contact")
