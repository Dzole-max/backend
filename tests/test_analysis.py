"""Aggregation math."""

from app.core.analysis import (
    crosstab,
    pairwise_win_rate,
    question_distribution,
    van_westendorp_curves,
)


def test_single_distribution():
    answers = [{"choice": "A"}, {"choice": "A"}, {"choice": "B"}, {"error": "x"}]
    dist = question_distribution("single", answers, options=["A", "B", "C"])
    assert dist["n"] == 3
    assert dist["errors"] == 1
    assert dist["counts"] == {"A": 2, "B": 1, "C": 0}
    assert abs(dist["percentages"]["A"] - 66.667) < 0.01


def test_likert_distribution():
    answers = [{"rating": r} for r in (1, 3, 5, 5, 4)]
    dist = question_distribution("likert", answers, scale_max=5)
    assert dist["mean"] == 3.6
    assert dist["counts"]["5"] == 2
    assert dist["top_box"] == 60.0  # ratings >= 4


def test_crosstab_by_gender():
    pairs = [
        ({"choice": "A"}, {"gender": "female"}),
        ({"choice": "B"}, {"gender": "female"}),
        ({"choice": "A"}, {"gender": "male"}),
    ]
    ct = crosstab("single", pairs, "gender", options=["A", "B"])
    assert ct["segments"]["female"]["counts"] == {"A": 1, "B": 1}
    assert ct["segments"]["male"]["counts"] == {"A": 1, "B": 0}


def test_pairwise_bootstrap_ci_contains_rate():
    answers = [{"choice": "X"}] * 70 + [{"choice": "Y"}] * 30
    result = pairwise_win_rate(answers, "X", "Y", seed=1)
    assert result["n"] == 100
    assert abs(result["win_rate_a"] - 70.0) < 1e-9
    lo, hi = result["ci95"]
    assert lo < 70 < hi
    assert hi - lo < 25  # sane width at n=100


def test_van_westendorp_intersections_ordered():
    import random

    rng = random.Random(0)
    points = []
    for _ in range(80):
        too_cheap = rng.uniform(2, 6)
        bargain = too_cheap + rng.uniform(2, 5)
        expensive = bargain + rng.uniform(2, 5)
        too_expensive = expensive + rng.uniform(2, 5)
        points.append(
            {
                "too_cheap": too_cheap,
                "bargain": bargain,
                "expensive": expensive,
                "too_expensive": too_expensive,
            }
        )
    result = van_westendorp_curves(points)
    ix = result["intersections"]
    assert all(v is not None for v in ix.values())
    # Optimal price point should sit inside the acceptable band.
    assert ix["pmc"] <= ix["opp"] <= ix["pme"]
