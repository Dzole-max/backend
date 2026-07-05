"""Server-side aggregation of study responses.

Pure functions over (responses, personas, questions) — no DB access, so
everything here is unit-testable.
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from typing import Any

DEMOGRAPHIC_DIMS = ("age_bracket", "gender", "income_bracket", "education", "urbanicity", "employment")


def question_distribution(
    kind: str,
    answers: list[dict[str, Any]],
    options: list[str] | None = None,
    scale_max: int | None = None,
) -> dict[str, Any]:
    valid = [a for a in answers if "error" not in a]
    n = len(valid)
    base: dict[str, Any] = {"n": n, "errors": len(answers) - n}

    if kind in ("single", "pairwise"):
        counts = Counter(a["choice"] for a in valid)
        keys = options or sorted(counts)
        base["counts"] = {k: counts.get(k, 0) for k in keys}
        base["percentages"] = {k: (counts.get(k, 0) / n * 100 if n else 0.0) for k in keys}
        return base

    if kind == "multi":
        multi_counts: Counter[str] = Counter()
        for a in valid:
            multi_counts.update(a.get("choices", []))
        keys = options or sorted(multi_counts)
        base["counts"] = {k: multi_counts.get(k, 0) for k in keys}
        # Percent of respondents selecting each option (rows don't sum to 100).
        base["percentages"] = {k: (multi_counts.get(k, 0) / n * 100 if n else 0.0) for k in keys}
        return base

    if kind == "likert":
        scale = scale_max or 5
        ratings = [a["rating"] for a in valid]
        counts = Counter(ratings)
        base["counts"] = {str(i): counts.get(i, 0) for i in range(1, scale + 1)}
        base["percentages"] = {
            str(i): (counts.get(i, 0) / n * 100 if n else 0.0) for i in range(1, scale + 1)
        }
        base["mean"] = sum(ratings) / n if n else None
        base["top_box"] = (sum(1 for r in ratings if r >= scale - 1) / n * 100) if n else None
        return base

    if kind == "open":
        base["texts"] = [a["text"] for a in valid]
        return base

    if kind == "van_westendorp":
        base["points"] = [
            {k: a[k] for k in ("too_cheap", "bargain", "expensive", "too_expensive")} for a in valid
        ]
        base["medians"] = {
            k: _median([a[k] for a in valid]) if valid else None
            for k in ("too_cheap", "bargain", "expensive", "too_expensive")
        }
        return base

    raise ValueError(f"Unknown question kind: {kind}")


def crosstab(
    kind: str,
    answers_with_demo: list[tuple[dict[str, Any], dict[str, Any]]],
    dimension: str,
    options: list[str] | None = None,
    scale_max: int | None = None,
) -> dict[str, Any]:
    """Distribution of a question broken down by one demographic dimension."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for answer, demographics in answers_with_demo:
        groups[str(demographics.get(dimension, "unknown"))].append(answer)
    return {
        "dimension": dimension,
        "segments": {
            segment: question_distribution(kind, answers, options, scale_max)
            for segment, answers in sorted(groups.items())
        },
    }


def pairwise_win_rate(
    answers: list[dict[str, Any]],
    option_a: str,
    option_b: str,
    n_bootstrap: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """A/B win rate with a bootstrap 95% CI."""
    valid = [a for a in answers if "error" not in a]
    wins = [1 if a["choice"] == option_a else 0 for a in valid]
    n = len(wins)
    if n == 0:
        return {"option_a": option_a, "option_b": option_b, "n": 0, "win_rate_a": None, "ci95": None}
    rate = sum(wins) / n
    rng = random.Random(seed)
    samples = sorted(
        sum(rng.choices(wins, k=n)) / n for _ in range(n_bootstrap)
    )
    lo = samples[int(0.025 * n_bootstrap)]
    hi = samples[int(0.975 * n_bootstrap)]
    return {
        "option_a": option_a,
        "option_b": option_b,
        "n": n,
        "win_rate_a": rate * 100,
        "ci95": [lo * 100, hi * 100],
    }


def van_westendorp_curves(points: list[dict[str, float]], steps: int = 60) -> dict[str, Any]:
    """Cumulative curves + intersection price points (PMC/PME/OPP/IPP)."""
    if not points:
        return {"prices": [], "curves": {}, "intersections": {}}
    all_prices = [v for p in points for v in p.values()]
    lo, hi = min(all_prices), max(all_prices)
    grid = [lo + (hi - lo) * i / (steps - 1) for i in range(steps)] if hi > lo else [lo]
    n = len(points)

    def frac(key: str, cmp: str, price: float) -> float:
        if cmp == "<=":
            return sum(1 for p in points if p[key] <= price) / n
        return sum(1 for p in points if p[key] >= price) / n

    # The four standard PSM curves: at price x,
    #   too_cheap / cheap are decreasing (share who find x that cheap or cheaper),
    #   expensive / too_expensive are increasing.
    curves = {
        "too_cheap": [frac("too_cheap", ">=", x) * 100 for x in grid],
        "cheap": [frac("bargain", ">=", x) * 100 for x in grid],
        "expensive": [frac("expensive", "<=", x) * 100 for x in grid],
        "too_expensive": [frac("too_expensive", "<=", x) * 100 for x in grid],
    }

    def crossing(a: list[float], b: list[float]) -> float | None:
        for i in range(1, len(grid)):
            if (a[i - 1] - b[i - 1]) * (a[i] - b[i]) <= 0:
                return grid[i]
        return None

    intersections = {
        # Point of marginal cheapness / expensiveness, optimal & indifference points.
        "pmc": crossing(curves["too_cheap"], curves["expensive"]),
        "pme": crossing(curves["cheap"], curves["too_expensive"]),
        "opp": crossing(curves["too_cheap"], curves["too_expensive"]),
        "ipp": crossing(curves["cheap"], curves["expensive"]),
    }
    return {"prices": grid, "curves": curves, "intersections": intersections}


def _median(values: list[float]) -> float:
    s = sorted(values)
    m = len(s) // 2
    return s[m] if len(s) % 2 else (s[m - 1] + s[m]) / 2
