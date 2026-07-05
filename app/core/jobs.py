"""Background job execution.

A minimal asyncio task registry: jobs persist state in the jobs table
(the frontend polls it) and run as fire-and-forget asyncio tasks inside
the API process. Swappable for a real queue later without touching the
service functions.
"""

from __future__ import annotations

import asyncio
import logging
import traceback
from typing import Any, Awaitable, Callable

from sqlalchemy import select

from ..db import SessionLocal
from ..models import Job, Panel, Persona, Question, Response, Study, ValidationStudy
from ..llm.client import get_llm_client
from ..llm import prompts
from . import analysis, enrichment, sampling, simulation, validation
from .population import load_population

logger = logging.getLogger("quorum.jobs")

_tasks: dict[str, asyncio.Task[None]] = {}

# Live per-answer state for running jobs, served by the jobs API without
# hitting the DB on every answer: job_id -> {"answers": {persona: {question: summary}}}
LIVE: dict[str, dict[str, Any]] = {}


async def _update_job(job_id: str, **fields: Any) -> None:
    async with SessionLocal() as session:
        job = await session.get(Job, job_id)
        if job is None:
            return
        for key, value in fields.items():
            setattr(job, key, value)
        await session.commit()


def spawn(job_id: str, coro: Awaitable[None]) -> None:
    async def runner() -> None:
        try:
            await _update_job(job_id, status="running")
            await coro
            await _update_job(job_id, status="complete")
        except Exception as exc:  # job failures land in the DB, not the void
            logger.exception("job %s failed", job_id)
            await _update_job(
                job_id, status="failed",
                error=f"{exc}\n{traceback.format_exc(limit=5)}",
            )
        finally:
            _tasks.pop(job_id, None)
            LIVE.pop(job_id, None)

    _tasks[job_id] = asyncio.create_task(runner())


async def generate_panel_job(job_id: str, panel_id: str) -> None:
    async with SessionLocal() as session:
        panel = await session.get(Panel, panel_id)
        if panel is None:
            raise ValueError(f"panel {panel_id} not found")
        country, n, seed = panel.country, panel.size, panel.seed
        overrides = (panel.audience_spec or {}).get("overrides")
        panel.status = "generating"
        await session.commit()

    population = load_population(country)
    skeletons = sampling.sample_skeletons(population, n, seed, overrides)
    client = get_llm_client()

    async def on_progress(done: int, total: int) -> None:
        await _update_job(job_id, progress=done, total=total)

    await _update_job(job_id, total=n)
    profiles = await enrichment.enrich_skeletons(
        client, country, skeletons, panel_id=panel_id, on_progress=on_progress
    )

    async with SessionLocal() as session:
        for skeleton in skeletons:
            idx = skeleton["draw_index"]
            session.add(
                Persona(
                    panel_id=panel_id,
                    draw_index=idx,
                    seed=seed,
                    distribution_version=population.version,
                    demographics=skeleton,
                    profile=profiles.get(idx),
                )
            )
        panel = await session.get(Panel, panel_id)
        assert panel is not None
        panel.status = "ready"
        await session.commit()


async def run_study_job(job_id: str, study_id: str) -> None:
    async with SessionLocal() as session:
        study = await session.get(Study, study_id)
        if study is None:
            raise ValueError(f"study {study_id} not found")
        questions_rows = (
            await session.scalars(select(Question).where(Question.study_id == study_id))
        ).all()
        personas_rows = (
            await session.scalars(select(Persona).where(Persona.panel_id == study.panel_id))
        ).all()
        stimulus, mitigations = study.stimulus, dict(study.mitigations or {})
        study.status = "running"
        # Snapshot the prompt templates actually used for this run.
        study.prompt_snapshot = {
            "prompts_version": prompts.PROMPTS_VERSION,
            "respondent_system_template": prompts.RESPONDENT_SYSTEM_BASE,
            "mitigations": mitigations,
        }
        from ..config import get_settings

        study.is_mock = get_settings().mock_llm
        await session.commit()

    personas = [
        simulation.PersonaSpec(p.id, p.draw_index, p.demographics, p.profile)
        for p in personas_rows
    ]
    questions = [
        simulation.QuestionSpec(q.id, q.kind, q.text, q.options, q.scale_max)
        for q in questions_rows
    ]

    client = get_llm_client()
    await _update_job(job_id, total=len(personas) * len(questions))

    # Live per-answer detail for the Population View, kept in memory and
    # served by the jobs API (persona -> question -> answer summary).
    live_answers: dict[str, dict[str, Any]] = {}
    LIVE[job_id] = {"answers": live_answers}
    write_lock = asyncio.Lock()

    async def on_progress(done: int, total: int, record: simulation.AnswerRecord) -> None:
        live_answers.setdefault(record.persona_id, {})[record.question_id] = _answer_summary(record)
        async with write_lock:
            async with SessionLocal() as session:
                session.add(
                    Response(
                        study_id=study_id,
                        question_id=record.question_id,
                        persona_id=record.persona_id,
                        answer=record.answer,
                        option_order=record.option_order,
                    )
                )
                await session.commit()
        await _update_job(job_id, progress=done, total=total)

    await simulation.simulate_study(
        client, personas, questions,
        stimulus=stimulus, mitigations=mitigations,
        study_id=study_id, on_progress=on_progress,
    )

    async with SessionLocal() as session:
        study = await session.get(Study, study_id)
        assert study is not None
        study.status = "complete"
        await session.commit()


async def validation_run_job(job_id: str, validation_id: str) -> None:
    """Run the synthetic twin study, then score it against ground truth."""
    async with SessionLocal() as session:
        v = await session.get(ValidationStudy, validation_id)
        if v is None or v.study_id is None:
            raise ValueError(f"validation study {validation_id} not found")
        study_id = v.study_id
        ground_truth = dict(v.ground_truth)

    try:
        await run_study_job(job_id, study_id)

        async with SessionLocal() as session:
            questions = (
                await session.scalars(select(Question).where(Question.study_id == study_id))
            ).all()
            responses = (
                await session.scalars(select(Response).where(Response.study_id == study_id))
            ).all()
            v = await session.get(ValidationStudy, validation_id)
            assert v is not None
            personas = {
                p.id: p
                for p in (
                    await session.scalars(select(Persona).where(Persona.panel_id == v.panel_id))
                ).all()
            }

        by_question: dict[str, list[Response]] = {}
        for r in responses:
            by_question.setdefault(r.question_id, []).append(r)

        synthetic_by_text: dict[str, dict[str, Any]] = {}
        synthetic_segments: dict[str, dict[str, dict[str, Any]]] = {}
        needed_dims = validation.crosstab_dimensions(ground_truth)
        for q in questions:
            rows = by_question.get(q.id, [])
            answers = [r.answer for r in rows]
            options = q.options or (
                [str(i) for i in range(1, (q.scale_max or 5) + 1)] if q.kind == "likert" else None
            )
            dist = analysis.question_distribution(q.kind, answers, options, q.scale_max)
            if q.kind == "likert":
                # Ground truth keys likert options by rating string already.
                dist["percentages"] = {str(k): p for k, p in dist["percentages"].items()}
            synthetic_by_text[q.text] = dist
            for dim in needed_dims:
                pairs = [
                    (r.answer, personas[r.persona_id].demographics)
                    for r in rows
                    if r.persona_id in personas
                ]
                ct = analysis.crosstab(q.kind, pairs, dim, options, q.scale_max)
                synthetic_segments.setdefault(q.text, {})[dim] = ct["segments"]

        metrics = validation.score_validation(
            ground_truth, synthetic_by_text, synthetic_segments
        )

        async with SessionLocal() as session:
            v = await session.get(ValidationStudy, validation_id)
            assert v is not None
            v.metrics = metrics
            v.status = "complete"
            await session.commit()
    except Exception:
        async with SessionLocal() as session:
            v = await session.get(ValidationStudy, validation_id)
            if v is not None:
                v.status = "failed"
                await session.commit()
        raise


def _answer_summary(record: simulation.AnswerRecord) -> Any:
    a = record.answer
    if record.error:
        return {"status": "error"}
    if "choice" in a:
        return {"status": "done", "value": a["choice"]}
    if "rating" in a:
        return {"status": "done", "value": a["rating"]}
    if "choices" in a:
        return {"status": "done", "value": ", ".join(a["choices"]) or "(none)"}
    return {"status": "done", "value": "text"}
