"""Validation metrics and calibration — pure math, no I/O.

Everything operates on paired percentage vectors (synthetic vs real).
Calibration fits a correction synthetic->real on a training split and is
evaluated on held-out questions (whole questions are held out so option
percentages from the same question never leak across the split).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Sequence


# ── Agreement metrics ────────────────────────────────────────────────


def pearson(x: Sequence[float], y: Sequence[float]) -> float | None:
    n = len(x)
    if n != len(y) or n < 2:
        return None
    mx = sum(x) / n
    my = sum(y) / n
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    if sxx == 0 or syy == 0:
        return None
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    return sxy / math.sqrt(sxx * syy)


def _ranks(values: Sequence[float]) -> list[float]:
    """Average ranks (ties share the mean rank)."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman(x: Sequence[float], y: Sequence[float]) -> float | None:
    if len(x) != len(y) or len(x) < 2:
        return None
    return pearson(_ranks(x), _ranks(y))


def mae(x: Sequence[float], y: Sequence[float]) -> float | None:
    if len(x) != len(y) or not x:
        return None
    return sum(abs(a - b) for a, b in zip(x, y)) / len(x)


def jensen_shannon_divergence(p: Sequence[float], q: Sequence[float]) -> float | None:
    """JSD in bits between two distributions given as percentages or
    weights (normalized here). 0 = identical, 1 = disjoint."""
    if len(p) != len(q) or not p:
        return None
    sp, sq = sum(p), sum(q)
    if sp <= 0 or sq <= 0:
        return None
    pn = [v / sp for v in p]
    qn = [v / sq for v in q]

    def kl(a: list[float], b: list[float]) -> float:
        return sum(x * math.log2(x / y) for x, y in zip(a, b) if x > 0 and y > 0)

    m = [(a + b) / 2 for a, b in zip(pn, qn)]
    return kl(pn, m) / 2 + kl(qn, m) / 2


# ── Calibration models ───────────────────────────────────────────────


@dataclass
class LinearCalibration:
    slope: float
    intercept: float

    def apply(self, x: float) -> float:
        return _clip_pct(self.slope * x + self.intercept)


@dataclass
class IsotonicCalibration:
    """Monotone step function fitted with pool-adjacent-violators,
    applied with linear interpolation between knots."""

    xs: list[float]
    ys: list[float]

    def apply(self, x: float) -> float:
        xs, ys = self.xs, self.ys
        if not xs:
            return _clip_pct(x)
        if x <= xs[0]:
            return _clip_pct(ys[0])
        if x >= xs[-1]:
            return _clip_pct(ys[-1])
        # binary search for the segment
        lo, hi = 0, len(xs) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if xs[mid] <= x:
                lo = mid
            else:
                hi = mid
        span = xs[hi] - xs[lo]
        t = 0.0 if span == 0 else (x - xs[lo]) / span
        return _clip_pct(ys[lo] + t * (ys[hi] - ys[lo]))


def _clip_pct(v: float) -> float:
    return max(0.0, min(100.0, v))


def fit_linear(pairs: Sequence[tuple[float, float]]) -> LinearCalibration:
    """Least-squares synthetic->real. Falls back to identity when the
    inputs are degenerate."""
    n = len(pairs)
    if n < 2:
        return LinearCalibration(1.0, 0.0)
    xs = [p[0] for p in pairs]
    ys = [p[1] for p in pairs]
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return LinearCalibration(1.0, 0.0)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    return LinearCalibration(slope, my - slope * mx)


def fit_isotonic(pairs: Sequence[tuple[float, float]]) -> IsotonicCalibration:
    """Pool-adjacent-violators on pairs sorted by synthetic value."""
    if not pairs:
        return IsotonicCalibration([], [])
    ordered = sorted(pairs)
    xs = [p[0] for p in ordered]
    ys = [p[1] for p in ordered]
    # Blocks: [value, weight]
    blocks: list[list[float]] = []
    for y in ys:
        blocks.append([y, 1.0])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            v2, w2 = blocks.pop()
            v1, w1 = blocks.pop()
            blocks.append([(v1 * w1 + v2 * w2) / (w1 + w2), w1 + w2])
    fitted: list[float] = []
    for value, weight in blocks:
        fitted.extend([value] * int(weight))
    return IsotonicCalibration(xs, fitted)


# ── Train / held-out evaluation ──────────────────────────────────────


@dataclass
class CalibrationReport:
    n_train_points: int
    n_test_points: int
    test_mae_before: float | None
    test_mae_linear: float | None
    test_mae_isotonic: float | None
    linear: dict[str, float]

    def to_dict(self) -> dict[str, object]:
        return {
            "n_train_points": self.n_train_points,
            "n_test_points": self.n_test_points,
            "test_mae_before": self.test_mae_before,
            "test_mae_linear": self.test_mae_linear,
            "test_mae_isotonic": self.test_mae_isotonic,
            "linear": self.linear,
        }


def split_groups(
    group_keys: Sequence[str], train_ratio: float = 0.6, seed: int = 0
) -> tuple[set[str], set[str]]:
    """Split *groups* (question ids) into train/test — never options of
    the same question. Guarantees at least one group on each side when
    there are >= 2 groups."""
    unique = sorted(set(group_keys))
    if len(unique) < 2:
        return set(unique), set()
    rng = random.Random(seed)
    shuffled = unique[:]
    rng.shuffle(shuffled)
    n_train = min(max(1, round(len(shuffled) * train_ratio)), len(shuffled) - 1)
    return set(shuffled[:n_train]), set(shuffled[n_train:])


def calibrate(
    points: Sequence[tuple[str, float, float]],  # (group_key, synthetic, real)
    train_ratio: float = 0.6,
    seed: int = 0,
) -> CalibrationReport | None:
    """Fit linear + isotonic corrections on a train split of question
    groups; report before/after MAE on the held-out split."""
    if len(points) < 4:
        return None
    train_groups, test_groups = split_groups([p[0] for p in points], train_ratio, seed)
    if not test_groups:
        return None
    train = [(s, r) for g, s, r in points if g in train_groups]
    test = [(s, r) for g, s, r in points if g in test_groups]
    if len(train) < 2 or not test:
        return None

    linear = fit_linear(train)
    isotonic = fit_isotonic(train)

    test_s = [s for s, _ in test]
    test_r = [r for _, r in test]
    return CalibrationReport(
        n_train_points=len(train),
        n_test_points=len(test),
        test_mae_before=mae(test_s, test_r),
        test_mae_linear=mae([linear.apply(s) for s in test_s], test_r),
        test_mae_isotonic=mae([isotonic.apply(s) for s in test_s], test_r),
        linear={"slope": linear.slope, "intercept": linear.intercept},
    )
