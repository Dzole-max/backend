"""Answer parsing/validation and option shuffling."""

import pytest

from app.core.simulation import (
    QuestionSpec,
    shuffled_options,
    validate_answer,
)
from app.llm.client import LLMError, parse_json_loosely

OPTS = ["Coke", "Pepsi", "Neither"]
Q_SINGLE = QuestionSpec(id="q1", kind="single", text="Pick one", options=OPTS)
Q_LIKERT = QuestionSpec(id="q2", kind="likert", text="Agree?", scale_max=5)
Q_PAIR = QuestionSpec(id="q3", kind="pairwise", text="Which ad?", options=["Ad A", "Ad B"])


def test_parse_plain_json():
    assert parse_json_loosely('{"a": 1}') == {"a": 1}


def test_parse_fenced_json():
    assert parse_json_loosely('```json\n{"a": 1}\n```') == {"a": 1}


def test_parse_json_with_prose():
    assert parse_json_loosely('Sure! Here you go: {"choice": "Coke"} hope that helps') == {
        "choice": "Coke"
    }


def test_parse_garbage_raises():
    with pytest.raises(LLMError):
        parse_json_loosely("I would pick Coke, definitely.")


def test_validate_single_exact():
    out = validate_answer(Q_SINGLE, {"choice": "Pepsi", "reason": "tastes better"}, OPTS)
    assert out["choice"] == "Pepsi"


def test_validate_single_letter_prefix():
    out = validate_answer(Q_SINGLE, {"choice": "B) Pepsi"}, OPTS)
    assert out["choice"] == "Pepsi"


def test_validate_single_bare_letter_uses_shown_order():
    shown = ["Neither", "Coke", "Pepsi"]
    out = validate_answer(Q_SINGLE, {"choice": "A"}, shown)
    assert out["choice"] == "Neither"


def test_validate_single_case_insensitive():
    out = validate_answer(Q_SINGLE, {"choice": "pepsi"}, OPTS)
    assert out["choice"] == "Pepsi"


def test_validate_single_unknown_raises():
    with pytest.raises(LLMError):
        validate_answer(Q_SINGLE, {"choice": "Dr Pepper"}, OPTS)


def test_validate_likert_range():
    assert validate_answer(Q_LIKERT, {"rating": 4}, None)["rating"] == 4
    with pytest.raises(LLMError):
        validate_answer(Q_LIKERT, {"rating": 6}, None)
    with pytest.raises(LLMError):
        validate_answer(Q_LIKERT, {"rating": "strongly agree"}, None)


def test_validate_pairwise_maps_shown_order():
    shown = ["Ad B", "Ad A"]  # shuffled
    out = validate_answer(Q_PAIR, {"choice": "A"}, shown)
    assert out["choice"] == "Ad B"  # 'A' means the first *shown*


def test_validate_van_westendorp():
    q = QuestionSpec(id="q4", kind="van_westendorp", text="")
    out = validate_answer(
        q, {"too_expensive": 30, "too_cheap": 5, "expensive": 20, "bargain": 10}, None
    )
    assert out["bargain"] == 10.0
    with pytest.raises(LLMError):
        validate_answer(q, {"too_expensive": 30}, None)


def test_shuffle_deterministic_per_persona():
    a = shuffled_options(OPTS, persona_index=1, question_id="q1", enabled=True)
    b = shuffled_options(OPTS, persona_index=1, question_id="q1", enabled=True)
    assert a == b
    assert sorted(a) == sorted(OPTS)


def test_shuffle_varies_across_personas():
    orders = {
        tuple(shuffled_options(OPTS, i, "q1", True)) for i in range(30)
    }
    assert len(orders) > 1


def test_shuffle_disabled_keeps_order():
    assert shuffled_options(OPTS, 5, "q1", False) == OPTS
