from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from ..core import jobs
from ..db import get_session
from ..models import Job
from ..schemas import JobOut

router = APIRouter(prefix="/api/jobs", tags=["jobs"])


@router.get("/{job_id}", response_model=JobOut)
async def get_job(job_id: str, session: AsyncSession = Depends(get_session)) -> JobOut:
    job = await session.get(Job, job_id)
    if job is None:
        raise HTTPException(404, "Job not found")
    out = JobOut.model_validate(job)
    # Merge live in-memory detail (per-answer state for the Population View).
    live = jobs.LIVE.get(job_id)
    if live is not None:
        out.detail = live
    return out
