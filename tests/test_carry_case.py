"""Fresh arithmetic families, numerical evidence and one-shot study boundaries."""

import hashlib
import operator
from collections import Counter

import pytest

from tools import carry_case as study


def test_panels_are_balanced_disjoint_and_match_the_frozen_split():
    used = {(123, 456)}
    panels = study.panels(used)
    assert panels == study.panels(used)
    ids = set()
    for rows in panels.values():
        sizes, negative = Counter(), Counter()
        for row in rows:
            _, _, a, op, b, *_ = row["prompt"].split()
            a, b = int(a), int(b.rstrip("?"))
            family = tuple(sorted((a, b)))
            assert 100 <= family[0] < family[1] < 1000 and family not in used
            used.add(family)
            assert row["id"] not in ids
            ids.add(row["id"])
            key = "quiblet-dev-v1/arithmetic/" + row["family"]
            dev = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % 3 == 0
            task = row["task"]
            sizes[task, dev] += 1
            assert row["expected"] == {"*": operator.mul, "+": operator.add, "-": operator.sub}[op](a, b)
            if task.startswith("sums"):
                assert op == "+" and (a + b >= 1000) == (task == "sums_a")
                assert all(int(x) + int(y) < 10 for x, y in zip(str(a)[1:], str(b)[1:], strict=True))
            elif task == "differences":
                assert op == "-"
                negative[dev] += a < b
            else:
                assert op == "*"
        assert sizes == {(k, dev): n for k, n in study.SIZES.items() for dev in (True, False)}
        assert negative == dict.fromkeys((True, False), study.SIZES["differences"] // 2)


def _pairs(*, invalid=False, losses=0):
    def answer(correct, valid=True):
        return {"finish": "stop", "grade": dict(valid=valid, correct=valid and correct, single_box=False)}

    for task, size in study.SIZES.items():
        for i in range(size):
            key = f"{task}-{i}"
            original = task != "products" or i < 80
            updated = (task != "sums_a" or i < 60) and (task != "differences" or i >= losses)
            yield (
                dict(id=key, family=key, task=task),
                answer(original),
                answer(updated, not invalid or updated),
            )


def test_gain_and_regression_require_numerical_evidence():
    assert study.qualify(_pairs())["status"] == "pass"
    outcome = study.qualify(_pairs(invalid=True))
    assert outcome["checks"]["sums_a/regression"] == "pass"
    assert outcome["checks"]["sums_a/numeric"] == outcome["status"] == "fail"
    assert study.qualify(_pairs(losses=55))["status"] == "inconclusive"
    with pytest.raises(ValueError, match="family counts"):
        study.qualify(list(_pairs())[:-1])
