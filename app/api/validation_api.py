from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ..config import get_settings
from ..core import jobs
from ..core.validation import GroundTruthError, parse_ground_truth_csv, questions_for_study
from ..db import get_session
from ..models import Job, Panel, Question, Study, ValidationStudy
from ..schemas import JobOut, ValidationOut

router = APIRouter(prefix="/api/validation", tags=["validation"])


@router.get("", response_model=list[ValidationOut])
async def list_validation_studies(
    session: AsyncSession = Depends(get_session),
) -> list[ValidationStudy]:
    rows = (
        await session.scalars(
            select(ValidationStudy).order_by(ValidationStudy.created_at.desc())
        )
    ).all()
    return list(rows)


@router.post("", response_model=JobOut, status_code=202)
async def create_validation_study(
    name: str = Form(...),
    panel_id: str = Form(...),
    file: UploadFile = File(...),
    session: AsyncSession = Depends(get_session),
) -> Job:
    panel = await session.get(Panel, panel_id)
    if panel is None:
        raise HTTPException(404, "Panel not found")
    if panel.status != "ready":
        raise HTTPException(409, f"Panel is not ready (status: {panel.status})")

    settings = get_settings()
    if not settings.mock_llm and not settings.anthropic_api_key:
        raise HTTPException(
            409,
            "ANTHROPIC_API_KEY is not set. Set it to run validation studies, or start "
            "the backend with MOCK_LLM=1 for simulated (clearly labeled) results.",
        )

    raw = await file.read()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise HTTPException(422, "The file is not valid UTF-8 text.") from exc
    try:
        ground_truth = parse_ground_truth_csv(text)
    except GroundTruthError as exc:
        raise HTTPException(422, str(exc)) from exc

    validation = ValidationStudy(
        name=name.strip() or "Untitled validation",
        panel_id=panel_id,
        country=panel.country,
        ground_truth=ground_truth,
        status="running",
    )
    session.add(validation)
    await session.flush()

    # The synthetic side is an ordinary study (auditable like any other).
    study = Study(
        panel_id=panel_id,
        name=f"[validation] {validation.name}",
        kind="validation",
        stimulus=None,
    )
    session.add(study)
    await session.flush()
    for i, q in enumerate(questions_for_study(ground_truth)):
        session.add(
            Question(
                study_id=study.id,
                position=i,
                kind=q["kind"],
                text=q["text"],
                options=q["options"],
                scale_max=q["scale_max"],
            )
        )
    validation.study_id = study.id

    job = Job(kind="validation_run", target_id=validation.id)
    session.add(job)
    await session.commit()

    jobs.spawn(job.id, jobs.validation_run_job(job.id, validation.id))
    return job


@router.get("/{validation_id}", response_model=ValidationOut)
async def get_validation_study(
    validation_id: str, session: AsyncSession = Depends(get_session)
) -> ValidationStudy:
    v = await session.get(ValidationStudy, validation_id)
    if v is None:
        raise HTTPException(404, "Validation study not found")
    return v
