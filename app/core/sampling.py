"""Seeded demographic sampling.

Pure functions: given (population, audience overrides, N, seed) the output
is fully deterministic. Every skeleton records how it was produced.
"""

from __future__ import annotations

import random
from typing import Any

from .population import Population

Skeleton = dict[str, Any]


def _apply_overrides(
    dist: dict[str, float], override: dict[str, float] | None
) -> dict[str, float]:
    """Replace a marginal with a user-supplied one (renormalized).

    Overrides let the researcher target sub-populations (e.g. 100% female,
    or skewed young) while everything not overridden stays representative.
    """
    if not override:
        return dist
    filtered = {k: v for k, v in override.items() if k in dist and v > 0}
    if not filtered:
        raise ValueError(f"override {override!r} matches no categories of {sorted(dist)}")
    total = sum(filtered.values())
    return {k: v / total for k, v in filtered.items()}


def _draw(rng: random.Random, dist: dict[str, float]) -> str:
    keys = list(dist.keys())
    weights = [dist[k] for k in keys]
    return rng.choices(keys, weights=weights, k=1)[0]


def sample_skeletons(
    population: Population,
    n: int,
    seed: int,
    overrides: dict[str, dict[str, float]] | None = None,
) -> list[Skeleton]:
    """Draw N demographic skeletons from the population.

    Marginals are drawn independently (optionally overridden); conditional
    dimensions are drawn from the table row selected by their parent
    dimension, which keeps joint distributions like education x age
    realistic.
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    overrides = overrides or {}
    rng = random.Random(seed)
    skeletons: list[Skeleton] = []

    for i in range(n):
        skeleton: Skeleton = {
            "draw_index": i,
            "seed": seed,
            "distribution_version": population.version,
            "country": population.country,
        }
        for dim, dist in population.marginals.items():
            skeleton[dim] = _draw(rng, _apply_overrides(dist, overrides.get(dim)))
        for dim, cond in population.conditionals.items():
            parent_value = skeleton[cond.by]
            table = cond.tables[parent_value]
            skeleton[dim] = _draw(rng, _apply_overrides(table, overrides.get(dim)))
        # A concrete age makes personas feel like individuals, not brackets.
        skeleton["age"] = _age_within_bracket(rng, skeleton["age_bracket"])
        skeletons.append(skeleton)

    return skeletons


def _age_within_bracket(rng: random.Random, bracket: str) -> int:
    if bracket.endswith("+"):
        low = int(bracket[:-1])
        # Roughly decaying tail above the open bracket.
        return low + min(int(rng.expovariate(1 / 8)), 30)
    low_s, high_s = bracket.split("-")
    return rng.randint(int(low_s), int(high_s))
