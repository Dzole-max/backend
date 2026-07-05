"""API request/response schemas (Pydantic v2)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

QuestionKind = Literal["single", "multi", "likert", "open", "pairwise", "van_westendorp"]


class PanelCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    country: str = Field(min_length=2, max_length=8)
    size: int = Field(ge=5, le=1000)
    seed: int | None = None
    overrides: dict[str, dict[str, float]] | None = None
    psychographic_notes: str | None = None


class PersonaOut(BaseModel):
    id: str
    draw_index: int
    demographics: dict[str, Any]
    profile: dict[str, Any] | None

    model_config = {"from_attributes": True}


class PanelOut(BaseModel):
    id: str
    name: str
    country: str
    size: int
    seed: int
    distribution_version: str
    status: str
    created_at: datetime

    model_config = {"from_attributes": True}


class QuestionCreate(BaseModel):
    kind: QuestionKind
    text: str
    options: list[str] | None = None
    scale_max: int | None = Field(default=None, ge=2, le=10)


class StudyCreate(BaseModel):
    panel_id: str
    name: str = Field(min_length=1, max_length=200)
    kind: Literal["survey", "ad_test", "concept", "price"] = "survey"
    stimulus: str | None = None
    questions: list[QuestionCreate] = Field(min_length=1)
    mitigations: dict[str, bool] | None = None


class QuestionOut(BaseModel):
    id: str
    position: int
    kind: str
    text: str
    options: list[str] | None
    scale_max: int | None

    model_config = {"from_attributes": True}


class StudyOut(BaseModel):
    id: str
    panel_id: str
    name: str
    kind: str
    stimulus: str | None
    mitigations: dict[str, Any]
    status: str
    is_mock: bool
    created_at: datetime

    model_config = {"from_attributes": True}


class JobOut(BaseModel):
    id: str
    kind: str
    target_id: str
    status: str
    progress: int
    total: int
    detail: dict[str, Any] | None
    error: str | None

    model_config = {"from_attributes": True}


class ValidationOut(BaseModel):
    id: str
    name: str
    panel_id: str
    study_id: str | None
    country: str
    ground_truth: dict[str, Any]
    metrics: dict[str, Any] | None
    status: str
    created_at: datetime

    model_config = {"from_attributes": True}


class CostEstimate(BaseModel):
    respondent_calls: int
    estimated_input_tokens: int
    estimated_output_tokens: int
    estimated_cost_usd: float
    model: str
    is_mock: bool
