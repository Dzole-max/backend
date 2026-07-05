from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ..config import get_settings
from ..core import analysis, jobs
from ..db import get_session
from ..models import Job, Panel, Persona, Question, Response, Study
from ..schemas import CostEstimate, JobOut, QuestionOut, StudyCreate, StudyOut

router = APIRouter(prefix="/api/studies", tags=["studies"])

# Rough per-call token shape for cost estimation (persona sheet + question
# in, short JSON out). Deliberately conservative.
EST_INPUT_TOKENS_PER_CALL = 700
EST_OUTPUT_TOKENS_PER_CALL = 80


@router.get("", response_model=list[StudyOut])
async def list_studies(session: AsyncSession = Depends(get_session)) -> list[Study]:
    return list((await session.scalars(select(Study).order_by(Study.created_at.desc()))).all())


@router.post("", response_model=StudyOut)
async def create_study(
    payload: StudyCreate, session: AsyncSession = Depends(get_session)
) -> Study:
    panel = await session.get(Panel, payload.panel_id)
    if panel is None:
        raise HTTPException(404, "Panel not found")
    if panel.status != "ready":
        raise HTTPException(409, f"Panel is not ready (status: {panel.status})")

    for q in payload.questions:
        if q.kind in ("single", "multi") and not q.options:
            raise HTTPException(422, f"Question of kind {q.kind!r} needs options")
        if q.kind == "pairwise" and (not q.options or len(q.options) != 2):
            raise HTTPException(422, "Pairwise question needs exactly 2 options")
        if q.kind == "likert" and q.scale_max not in (5, 7):
            raise HTTPException(422, "Likert scale_max must be 5 or 7")

    study = Study(
        panel_id=payload.panel_id,
        name=payload.name,
        kind=payload.kind,
        stimulus=payload.stimulus,
        mitigations={
            "indifference_priming": True,
            "budget_reminder": True,
            "shuffle_options": True,
            **(payload.mitigations or {}),
        },
    )
    session.add(study)
    await session.flush()
    for i, q in enumerate(payload.questions):
        session.add(
            Question(
                study_id=study.id, position=i, kind=q.kind,
                text=q.text, options=q.options, scale_max=q.scale_max,
            )
        )
    await session.commit()
    return study


@router.get("/{study_id}", response_model=StudyOut)
async def get_study(study_id: str, session: AsyncSession = Depends(get_session)) -> Study:
    study = await session.get(Study, study_id)
    if study is None:
        raise HTTPException(404, "Study not found")
    return study


@router.get("/{study_id}/questions", response_model=list[QuestionOut])
async def get_questions(
    study_id: str, session: AsyncSession = Depends(get_session)
) -> list[Question]:
    return list(
        (
            await session.scalars(
                select(Question).where(Question.study_id == study_id).order_by(Question.position)
            )
        ).all()
    )


@router.get("/{study_id}/estimate", response_model=CostEstimate)
async def estimate_cost(
    study_id: str, session: AsyncSession = Depends(get_session)
) -> CostEstimate:
    study = await session.get(Study, study_id)
    if study is None:
        raise HTTPException(404, "Study not found")
    panel = await session.get(Panel, study.panel_id)
    assert panel is not None
    n_questions = len(
        (await session.scalars(select(Question).where(Question.study_id == study_id))).all()
    )
    settings = get_settings()
    calls = panel.size * n_questions
    input_tokens = calls * EST_INPUT_TOKENS_PER_CALL
    output_tokens = calls * EST_OUTPUT_TOKENS_PER_CALL
    prices = settings.price_per_mtok.get(settings.respondent_model, {"input": 0, "output": 0})
    cost = (input_tokens * prices["input"] + output_tokens * prices["output"]) / 1_000_000
    return CostEstimate(
        respondent_calls=calls,
        estimated_input_tokens=input_tokens,
        estimated_output_tokens=output_tokens,
        estimated_cost_usd=round(cost, 4),
        model=settings.respondent_model,
        is_mock=settings.mock_llm,
    )


@router.post("/{study_id}/run", response_model=JobOut, status_code=202)
async def run_study(study_id: str, session: AsyncSession = Depends(get_session)) -> Job:
    study = await session.get(Study, study_id)
    if study is None:
        raise HTTPException(404, "Study not found")
    if study.status == "running":
        raise HTTPException(409, "Study is already running")

    settings = get_settings()
    if not settings.mock_llm and not settings.anthropic_api_key:
        raise HTTPException(
            409,
            "ANTHROPIC_API_KEY is not set. Set it to run real studies, or start the "
            "backend with MOCK_LLM=1 for simulated (clearly labeled) results.",
        )

    # Re-running replaces previous responses.
    for r in (await session.scalars(select(Response).where(Response.study_id == study_id))).all():
        await session.delete(r)

    job = Job(kind="run_study", target_id=study_id)
    session.add(job)
    await session.commit()
    jobs.spawn(job.id, jobs.run_study_job(job.id, study_id))
    return job


@router.post("/{study_id}/questions/{question_id}/themes")
async def generate_themes(
    study_id: str, question_id: str, session: AsyncSession = Depends(get_session)
) -> dict[str, object]:
    from ..llm.client import LLMError, LLMRequest, get_llm_client, parse_json_loosely
    from ..llm import prompts

    question = await session.get(Question, question_id)
    if question is None or question.study_id != study_id:
        raise HTTPException(404, "Question not found in this study")
    if question.kind != "open":
        raise HTTPException(422, "Theme summaries are only available for open-text questions")
    if question.themes is not None:
        return question.themes

    rows = (
        await session.scalars(
            select(Response).where(
                Response.study_id == study_id, Response.question_id == question_id
            )
        )
    ).all()
    texts = [r.answer["text"] for r in rows if isinstance(r.answer.get("text"), str)]
    if len(texts) < 3:
        raise HTTPException(409, "Not enough open-text answers to summarize (need at least 3).")

    client = get_llm_client()
    numbered = "\n".join(f"{i + 1}. {t}" for i, t in enumerate(texts))
    try:
        result = await client.complete(
            LLMRequest(
                purpose="analysis",
                system=prompts.THEMES_SYSTEM,
                prompt=prompts.THEMES_PROMPT.format(
                    question=question.text, n=len(texts), responses=numbered
                ),
                max_tokens=2000,
                study_id=study_id,
            )
        )
        themes = parse_json_loosely(result.text)
    except LLMError as exc:
        raise HTTPException(502, f"Theme generation failed: {exc}") from exc
    if not isinstance(themes, dict) or "themes" not in themes:
        raise HTTPException(502, "Theme generation returned an unexpected format — try again.")

    question.themes = themes
    await session.commit()
    return themes


@router.get("/{study_id}/results")
async def get_results(
    study_id: str,
    crosstab_by: str | None = None,
    session: AsyncSession = Depends(get_session),
) -> dict[str, object]:
    study = await session.get(Study, study_id)
    if study is None:
        raise HTTPException(404, "Study not found")
    questions = (
        await session.scalars(
            select(Question).where(Question.study_id == study_id).order_by(Question.position)
        )
    ).all()
    responses = (
        await session.scalars(select(Response).where(Response.study_id == study_id))
    ).all()
    personas = {
        p.id: p
        for p in (
            await session.scalars(select(Persona).where(Persona.panel_id == study.panel_id))
        ).all()
    }

    by_question: dict[str, list[Response]] = {}
    for r in responses:
        by_question.setdefault(r.question_id, []).append(r)

    out_questions = []
    for q in questions:
        rows = by_question.get(q.id, [])
        answers = [r.answer for r in rows]
        entry: dict[str, object] = {
            "id": q.id,
            "kind": q.kind,
            "text": q.text,
            "options": q.options,
            "scale_max": q.scale_max,
            "themes": q.themes,
            "distribution": analysis.question_distribution(q.kind, answers, q.options, q.scale_max),
            "verbatims": [
                {
                    "persona_id": r.persona_id,
                    "answer": r.answer,
                }
                for r in rows
            ],
        }
        if crosstab_by:
            if crosstab_by not in analysis.DEMOGRAPHIC_DIMS:
                raise HTTPException(422, f"crosstab_by must be one of {analysis.DEMOGRAPHIC_DIMS}")
            pairs = [
                (r.answer, personas[r.persona_id].demographics)
                for r in rows
                if r.persona_id in personas
            ]
            entry["crosstab"] = analysis.crosstab(q.kind, pairs, crosstab_by, q.options, q.scale_max)
        if q.kind == "pairwise" and q.options and len(q.options) == 2:
            entry["ab"] = analysis.pairwise_win_rate(answers, q.options[0], q.options[1])
        if q.kind == "van_westendorp":
            valid = [a for a in answers if "error" not in a]
            entry["van_westendorp"] = analysis.van_westendorp_curves(
                [{k: a[k] for k in ("too_cheap", "bargain", "expensive", "too_expensive")} for a in valid]
            )
        out_questions.append(entry)

    return {
        "study": StudyOut.model_validate(study).model_dump(),
        "questions": out_questions,
        "n_respondents": len({r.persona_id for r in responses}),
    }
