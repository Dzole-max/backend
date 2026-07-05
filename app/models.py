"""ORM models.

Design notes:
- Personas store the RNG seed, draw index, and distribution version that
  produced them — panels are reproducible artifacts.
- Every LLM call is logged (prompt, response, tokens, model) in LLMCall.
- Studies snapshot the prompts used at run time, so results remain
  auditable even after prompt templates evolve.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .db import Base


def _uuid() -> str:
    return uuid.uuid4().hex


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Panel(Base):
    __tablename__ = "panels"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    name: Mapped[str] = mapped_column(String(200))
    country: Mapped[str] = mapped_column(String(8))
    size: Mapped[int] = mapped_column(Integer)
    seed: Mapped[int] = mapped_column(Integer)
    distribution_version: Mapped[str] = mapped_column(String(40))
    audience_spec: Mapped[dict[str, Any]] = mapped_column(JSON)  # user overrides / psychographic notes
    status: Mapped[str] = mapped_column(String(20), default="draft")  # draft|generating|ready|failed
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    personas: Mapped[list[Persona]] = relationship(back_populates="panel", cascade="all, delete-orphan")
    studies: Mapped[list[Study]] = relationship(back_populates="panel")


class Persona(Base):
    __tablename__ = "personas"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    panel_id: Mapped[str] = mapped_column(ForeignKey("panels.id"))
    draw_index: Mapped[int] = mapped_column(Integer)  # position in the seeded draw sequence
    seed: Mapped[int] = mapped_column(Integer)  # panel seed (recorded per-row for reproducibility)
    distribution_version: Mapped[str] = mapped_column(String(40))
    demographics: Mapped[dict[str, Any]] = mapped_column(JSON)  # sampled skeleton
    profile: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)  # enriched persona
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    panel: Mapped[Panel] = relationship(back_populates="personas")


class Study(Base):
    __tablename__ = "studies"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    panel_id: Mapped[str] = mapped_column(ForeignKey("panels.id"))
    name: Mapped[str] = mapped_column(String(200))
    kind: Mapped[str] = mapped_column(String(30), default="survey")  # survey|ad_test|concept|price
    stimulus: Mapped[str | None] = mapped_column(Text, nullable=True)  # ad copy / concept text
    # Anti-sycophancy mitigations — toggleable so their effect is measurable.
    mitigations: Mapped[dict[str, Any]] = mapped_column(
        JSON,
        default=lambda: {
            "indifference_priming": True,
            "budget_reminder": True,
            "shuffle_options": True,
        },
    )
    status: Mapped[str] = mapped_column(String(20), default="draft")  # draft|running|complete|failed
    prompt_snapshot: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    is_mock: Mapped[bool] = mapped_column(Boolean, default=False)  # true when run under MOCK_LLM
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    panel: Mapped[Panel] = relationship(back_populates="studies")
    questions: Mapped[list[Question]] = relationship(
        back_populates="study", cascade="all, delete-orphan", order_by="Question.position"
    )
    responses: Mapped[list[Response]] = relationship(back_populates="study", cascade="all, delete-orphan")


class Question(Base):
    __tablename__ = "questions"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    study_id: Mapped[str] = mapped_column(ForeignKey("studies.id"))
    position: Mapped[int] = mapped_column(Integer)
    kind: Mapped[str] = mapped_column(String(30))  # single|multi|likert|open|pairwise|van_westendorp
    text: Mapped[str] = mapped_column(Text)
    options: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    scale_max: Mapped[int | None] = mapped_column(Integer, nullable=True)  # 5 or 7 for likert
    themes: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)  # open-text summary

    study: Mapped[Study] = relationship(back_populates="questions")


class Response(Base):
    __tablename__ = "responses"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    study_id: Mapped[str] = mapped_column(ForeignKey("studies.id"))
    question_id: Mapped[str] = mapped_column(ForeignKey("questions.id"))
    persona_id: Mapped[str] = mapped_column(ForeignKey("personas.id"))
    answer: Mapped[dict[str, Any]] = mapped_column(JSON)  # {"choice": ..} | {"rating": ..} | {"text": ..} etc.
    option_order: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)  # order shown to this respondent
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    study: Mapped[Study] = relationship(back_populates="responses")


class LLMCall(Base):
    """Audit log: every LLM call in the system passes through here."""

    __tablename__ = "llm_calls"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    purpose: Mapped[str] = mapped_column(String(40))  # enrichment|respondent|analysis
    model: Mapped[str] = mapped_column(String(60))
    study_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    panel_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    prompt: Mapped[str] = mapped_column(Text)
    system: Mapped[str | None] = mapped_column(Text, nullable=True)
    response_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    is_mock: Mapped[bool] = mapped_column(Boolean, default=False)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class ValidationStudy(Base):
    """A ground-truth comparison: real survey results uploaded as CSV,
    re-asked on a synthetic panel, scored for accuracy."""

    __tablename__ = "validation_studies"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    name: Mapped[str] = mapped_column(String(200))
    panel_id: Mapped[str] = mapped_column(ForeignKey("panels.id"))
    study_id: Mapped[str | None] = mapped_column(ForeignKey("studies.id"), nullable=True)
    country: Mapped[str] = mapped_column(String(8))
    ground_truth: Mapped[dict[str, Any]] = mapped_column(JSON)  # parsed CSV
    metrics: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    status: Mapped[str] = mapped_column(String(20), default="draft")  # draft|running|complete|failed
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class Job(Base):
    """Background job state, polled by the frontend."""

    __tablename__ = "jobs"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    kind: Mapped[str] = mapped_column(String(30))  # generate_panel|run_study|validation_run
    target_id: Mapped[str] = mapped_column(String(32))  # panel or study id
    status: Mapped[str] = mapped_column(String(20), default="pending")  # pending|running|complete|failed
    progress: Mapped[int] = mapped_column(Integer, default=0)
    total: Mapped[int] = mapped_column(Integer, default=0)
    detail: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)  # live per-respondent updates
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, onupdate=_now)
