"""Ground-truth CSV parsing and validation scoring."""

import pytest

from app.core.validation import (
    GroundTruthError,
    parse_ground_truth_csv,
    questions_for_study,
    score_validation,
)

CSV_OK = """question,kind,option,percent
"Do you drink coffee daily?",single,Yes,62
"Do you drink coffee daily?",single,No,38
"I trust store brands.",likert,1,10
"I trust store brands.",likert,2,15
"I trust store brands.",likert,3,30
"I trust store brands.",likert,4,28
"I trust store brands.",likert,5,17
"""

CSV_SEGMENTS = """question,kind,option,percent,segment_dimension,segment_value
"Pick one",single,A,60,,
"Pick one",single,B,40,,
"Pick one",single,A,70,gender,female
"Pick one",single,B,30,gender,female
"Pick one",single,A,50,gender,male
"Pick one",single,B,50,gender,male
"""


def test_parse_basic():
    gt = parse_ground_truth_csv(CSV_OK)
    assert len(gt["questions"]) == 2
    single = next(q for q in gt["questions"] if q["kind"] == "single")
    assert single["real"] == {"Yes": 62.0, "No": 38.0}
    likert = next(q for q in gt["questions"] if q["kind"] == "likert")
    assert likert["scale_max"] == 5
    assert likert["options"] == ["1", "2", "3", "4", "5"]


def test_parse_segments():
    gt = parse_ground_truth_csv(CSV_SEGMENTS)
    q = gt["questions"][0]
    assert q["real"] == {"A": 60.0, "B": 40.0}
    assert q["segments"]["gender"]["female"]["A"] == 70.0


def test_parse_missing_columns():
    with pytest.raises(GroundTruthError, match="missing required columns"):
        parse_ground_truth_csv("question,percent\nfoo,50\n")


def test_parse_bad_sum():
    bad = 'question,kind,option,percent\n"Q",single,A,50\n"Q",single,B,20\n'
    with pytest.raises(GroundTruthError, match="sum to 70"):
        parse_ground_truth_csv(bad)


def test_parse_bad_kind():
    bad = 'question,kind,option,percent\n"Q",ranking,A,100\n'
    with pytest.raises(GroundTruthError, match="unsupported kind"):
        parse_ground_truth_csv(bad)


def test_questions_for_study_likert_has_no_options():
    gt = parse_ground_truth_csv(CSV_OK)
    qs = questions_for_study(gt)
    likert = next(q for q in qs if q["kind"] == "likert")
    assert likert["options"] is None
    assert likert["scale_max"] == 5


def test_score_perfect_match():
    gt = parse_ground_truth_csv(CSV_OK)
    synthetic = {
        "Do you drink coffee daily?": {
            "n": 100,
            "percentages": {"Yes": 62.0, "No": 38.0},
        },
        "I trust store brands.": {
            "n": 100,
            "percentages": {"1": 10.0, "2": 15.0, "3": 30.0, "4": 28.0, "5": 17.0},
        },
    }
    metrics = score_validation(gt, synthetic)
    assert metrics["overall"]["mae"] == pytest.approx(0.0)
    assert metrics["overall"]["pearson"] == pytest.approx(1.0)
    assert metrics["overall"]["jsd"] == pytest.approx(0.0, abs=1e-9)
    assert len(metrics["scatter"]) == 7


def test_score_reports_error_direction():
    gt = parse_ground_truth_csv(CSV_SEGMENTS)
    synthetic = {"Pick one": {"n": 50, "percentages": {"A": 80.0, "B": 20.0}}}
    seg = {
        "Pick one": {
            "gender": {
                "female": {"n": 25, "percentages": {"A": 75.0, "B": 25.0}},
                "male": {"n": 25, "percentages": {"A": 85.0, "B": 15.0}},
            }
        }
    }
    metrics = score_validation(gt, synthetic, seg)
    q = metrics["per_question"][0]
    a = next(o for o in q["per_option"] if o["option"] == "A")
    assert a["error"] == pytest.approx(20.0)  # synthetic overstates A
    assert q["segments"]["gender"]["female"]["mae"] == pytest.approx(5.0)
    assert q["segments"]["gender"]["male"]["mae"] == pytest.approx(35.0)
