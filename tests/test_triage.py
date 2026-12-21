import pytest

import main


@pytest.fixture(scope="module")
def triage():
    return main._triage_assess


@pytest.mark.parametrize("msg", [
    "seene mein shadeed dard hai",
    "I have chest pain",
    "saans nahi aa rahi",
    "abbu behosh ho gaye",
    "سینے میں درد ہے",
])
def test_red(triage, msg):
    assert triage(msg)["level"] == "red"


@pytest.mark.parametrize("msg", ["2 din se bukhar hai", "pair mein chot lagi hai"])
def test_amber(triage, msg):
    assert triage(msg)["level"] == "amber"


def test_sweat_is_not_chest(triage):
    assert triage("garmi mein paseene aate hain")["level"] == "green"


def test_merge_prefers_more_urgent():
    ai_red = dict(main._TRIAGE_FROM_URGENCY["HIGH"], source="ai")
    assert main._merge_triage(main._triage_assess("I want to end my life"), ai_red)["level"] == "red"
    assert main._merge_triage(main._triage_assess("seene mein dard"), None)["level"] == "red"


def test_benchmark_parse_and_score():
    import assistant_benchmark as ab
    assert ab._parse('ok {"urgency": "high", "screening": "Brain"}') == {"urgency": "HIGH", "screening": "brain"}
    assert ab._parse("no json")["urgency"] == ""
    b = ab.rule_baseline(main._triage_assess)
    assert b["summary"]["n"] == len(ab.CASES) == 40
