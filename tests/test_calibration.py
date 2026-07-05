"""Calibration math: correlations, JSD, PAVA isotonic fit, split logic,
and the end-to-end before/after report."""

import math
import random

import pytest

from app.core.calibration import (
    calibrate,
    fit_isotonic,
    fit_linear,
    jensen_shannon_divergence,
    mae,
    pearson,
    spearman,
    split_groups,
)


def test_pearson_perfect_and_inverse():
    assert pearson([1, 2, 3], [2, 4, 6]) == pytest.approx(1.0)
    assert pearson([1, 2, 3], [6, 4, 2]) == pytest.approx(-1.0)


def test_pearson_degenerate():
    assert pearson([1, 1, 1], [1, 2, 3]) is None
    assert pearson([1], [1]) is None


def test_spearman_monotone_nonlinear():
    x = [1, 2, 3, 4, 5]
    y = [1, 8, 27, 64, 125]  # nonlinear but perfectly monotone
    assert spearman(x, y) == pytest.approx(1.0)


def test_spearman_handles_ties():
    r = spearman([1, 2, 2, 3], [1, 2, 3, 4])
    assert r is not None and 0.8 < r <= 1.0


def test_mae():
    assert mae([10, 20], [12, 18]) == pytest.approx(2.0)


def test_jsd_identical_zero():
    assert jensen_shannon_divergence([30, 50, 20], [30, 50, 20]) == pytest.approx(0.0)


def test_jsd_disjoint_one():
    assert jensen_shannon_divergence([100, 0], [0, 100]) == pytest.approx(1.0)


def test_jsd_symmetric():
    p, q = [70, 20, 10], [40, 40, 20]
    assert jensen_shannon_divergence(p, q) == pytest.approx(
        jensen_shannon_divergence(q, p)
    )


def test_linear_fit_recovers_slope():
    pairs = [(x, 2 * x + 5) for x in range(0, 50, 5)]
    model = fit_linear(pairs)
    assert model.slope == pytest.approx(2.0)
    assert model.intercept == pytest.approx(5.0)


def test_linear_apply_clips_to_percent_range():
    model = fit_linear([(0, 0), (50, 100)])
    assert model.apply(100) == 100.0
    assert model.apply(-10) == 0.0


def test_isotonic_is_monotone():
    rng = random.Random(3)
    pairs = [(x + rng.uniform(-2, 2), math.sqrt(x) * 10 + rng.uniform(-5, 5)) for x in range(100)]
    model = fit_isotonic(pairs)
    applied = [model.apply(x) for x in range(0, 100, 2)]
    assert all(a <= b + 1e-9 for a, b in zip(applied, applied[1:]))


def test_isotonic_fits_monotone_data_exactly():
    pairs = [(1, 10.0), (2, 20.0), (3, 30.0)]
    model = fit_isotonic(pairs)
    assert model.apply(2) == pytest.approx(20.0)
    # PAVA pools violators
    pooled = fit_isotonic([(1, 30.0), (2, 10.0)])
    assert pooled.apply(1) == pytest.approx(20.0)
    assert pooled.apply(2) == pytest.approx(20.0)


def test_split_groups_no_leakage_and_deterministic():
    keys = [f"q{i}" for i in range(10)] * 4  # 4 options each
    train, test = split_groups(keys, 0.6, seed=1)
    assert train.isdisjoint(test)
    assert train | test == set(f"q{i}" for i in range(10))
    train2, test2 = split_groups(keys, 0.6, seed=1)
    assert (train, test) == (train2, test2)


def test_split_always_leaves_a_test_group():
    train, test = split_groups(["a", "b"], train_ratio=0.99)
    assert len(test) == 1


def test_calibrate_improves_biased_synthetic():
    # Synthetic systematically overstates by ~1.5x — calibration should
    # cut held-out MAE substantially.
    rng = random.Random(7)
    points = []
    for qi in range(12):
        for _ in range(4):
            real = rng.uniform(5, 40)
            synthetic = min(100, real * 1.5 + rng.uniform(-2, 2))
            points.append((f"q{qi}", synthetic, real))
    report = calibrate(points, seed=0)
    assert report is not None
    assert report.test_mae_before is not None and report.test_mae_linear is not None
    assert report.test_mae_linear < report.test_mae_before * 0.5
    assert report.linear["slope"] == pytest.approx(1 / 1.5, abs=0.1)


def test_calibrate_too_few_points_returns_none():
    assert calibrate([("q1", 10, 12)]) is None
