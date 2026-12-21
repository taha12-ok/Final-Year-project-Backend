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
