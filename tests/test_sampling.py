"""Sampling correctness: determinism, distribution fidelity, overrides,
conditional structure."""

from collections import Counter

import pytest

from app.core.population import load_population
from app.core.sampling import sample_skeletons


@pytest.fixture(scope="module")
def us_pop():
    return load_population("US")


def test_deterministic_given_seed(us_pop):
    a = sample_skeletons(us_pop, 50, seed=123)
    b = sample_skeletons(us_pop, 50, seed=123)
    assert a == b


def test_different_seeds_differ(us_pop):
    a = sample_skeletons(us_pop, 50, seed=1)
    b = sample_skeletons(us_pop, 50, seed=2)
    assert a != b


def test_marginal_frequencies_track_distribution(us_pop):
    n = 5000
    skeletons = sample_skeletons(us_pop, n, seed=7)
    counts = Counter(s["gender"] for s in skeletons)
    for category, expected in us_pop.marginals["gender"].items():
        observed = counts[category] / n
        assert abs(observed - expected) < 0.03, f"{category}: {observed} vs {expected}"


def test_age_within_bracket(us_pop):
    for s in sample_skeletons(us_pop, 200, seed=9):
        bracket = s["age_bracket"]
        if bracket.endswith("+"):
            assert s["age"] >= int(bracket[:-1])
        else:
            low, high = map(int, bracket.split("-"))
            assert low <= s["age"] <= high


def test_conditional_uses_parent_bracket(us_pop):
    # 18-24 year olds should essentially never be retired.
    skeletons = sample_skeletons(us_pop, 2000, seed=11)
    young = [s for s in skeletons if s["age_bracket"] == "18-24"]
    assert young, "expected some 18-24 draws"
    assert sum(1 for s in young if s["employment"] == "retired") == 0


def test_override_restricts_categories(us_pop):
    skeletons = sample_skeletons(
        us_pop, 100, seed=3, overrides={"gender": {"female": 1.0}}
    )
    assert all(s["gender"] == "female" for s in skeletons)


def test_override_reweights(us_pop):
    skeletons = sample_skeletons(
        us_pop, 3000, seed=5, overrides={"age_bracket": {"18-24": 0.8, "25-34": 0.2}}
    )
    counts = Counter(s["age_bracket"] for s in skeletons)
    assert set(counts) <= {"18-24", "25-34"}
    assert abs(counts["18-24"] / 3000 - 0.8) < 0.03


def test_invalid_override_raises(us_pop):
    with pytest.raises(ValueError):
        sample_skeletons(us_pop, 10, seed=1, overrides={"gender": {"nonbinary_zz": 1.0}})


def test_records_provenance(us_pop):
    s = sample_skeletons(us_pop, 1, seed=99)[0]
    assert s["seed"] == 99
    assert s["distribution_version"] == us_pop.version
    assert s["draw_index"] == 0
