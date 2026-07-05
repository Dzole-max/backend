"""Population distribution files: loading and validation.

Distributions are data, not code. Each country ships as a versioned JSON
file with marginal distributions plus conditional tables (e.g. education
conditioned on age bracket). The format is deliberately simple so real
census microdata can replace the seed values without code changes.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, field_validator, model_validator

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "populations"

_TOLERANCE = 0.02  # marginals must sum to 1 within this


class ConditionalTable(BaseModel):
    by: str
    tables: dict[str, dict[str, float]]

    @field_validator("tables")
    @classmethod
    def _rows_sum_to_one(cls, v: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
        for key, row in v.items():
            total = sum(row.values())
            if not math.isclose(total, 1.0, abs_tol=_TOLERANCE):
                raise ValueError(f"conditional row {key!r} sums to {total:.3f}, expected 1.0")
        return v


class Population(BaseModel):
    country: str
    version: str
    source_notes: list[str] = []
    marginals: dict[str, dict[str, float]]
    conditionals: dict[str, ConditionalTable] = {}

    @field_validator("marginals")
    @classmethod
    def _marginals_sum_to_one(cls, v: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
        for dim, dist in v.items():
            total = sum(dist.values())
            if not math.isclose(total, 1.0, abs_tol=_TOLERANCE):
                raise ValueError(f"marginal {dim!r} sums to {total:.3f}, expected 1.0")
        return v

    @model_validator(mode="after")
    def _conditionals_reference_marginals(self) -> "Population":
        for dim, cond in self.conditionals.items():
            if cond.by not in self.marginals:
                raise ValueError(f"conditional {dim!r} conditions on unknown dimension {cond.by!r}")
            missing = set(self.marginals[cond.by]) - set(cond.tables)
            if missing:
                raise ValueError(f"conditional {dim!r} missing tables for: {sorted(missing)}")
        return self


def available_countries() -> list[str]:
    return sorted(p.stem.upper() for p in DATA_DIR.glob("*.json"))


@lru_cache
def load_population(country: str) -> Population:
    path = DATA_DIR / f"{country.lower()}.json"
    if not path.exists():
        raise FileNotFoundError(
            f"No population file for {country!r}. Available: {available_countries()}"
        )
    return Population.model_validate(json.loads(path.read_text(encoding="utf-8")))
