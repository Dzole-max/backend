from __future__ import annotations

import secrets

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ..core import jobs
from ..core.population import available_countries, load_population
from ..db import get_session
from ..models import Job, Panel, Persona
from ..schemas import JobOut, PanelCreate, PanelOut, PersonaOut

router = APIRouter(prefix="/api/panels", tags=["panels"])


@router.get("/countries")
async def countries() -> list[dict[str, object]]:
    out = []
    for code in available_countries():
        pop = load_population(code)
        out.append({
            "code": pop.country,
            "version": pop.version,
            "marginals": pop.marginals,
            "conditionals": {k: v.model_dump() for k, v in pop.conditionals.items()},
        })
    return out


@router.get("", response_model=list[PanelOut])
async def list_panels(session: AsyncSession = Depends(get_session)) -> list[Panel]:
    return list((await session.scalars(select(Panel).order_by(Panel.created_at.desc()))).all())


@router.post("", response_model=JobOut, status_code=202)
async def create_panel(
    payload: PanelCreate, session: AsyncSession = Depends(get_session)
) -> Job:
    try:
        load_population(payload.country)  # validate early
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc

    population = load_population(payload.country)
    panel = Panel(
        name=payload.name,
        country=payload.country.upper(),
        size=payload.size,
        seed=payload.seed if payload.seed is not None else secrets.randbelow(2**31),
        distribution_version=population.version,
        audience_spec={
            "overrides": payload.overrides,
            "psychographic_notes": payload.psychographic_notes,
        },
    )
    session.add(panel)
    await session.flush()
    job = Job(kind="generate_panel", target_id=panel.id, total=payload.size)
    session.add(job)
    await session.commit()

    jobs.spawn(job.id, jobs.generate_panel_job(job.id, panel.id))
    return job


@router.get("/{panel_id}", response_model=PanelOut)
async def get_panel(panel_id: str, session: AsyncSession = Depends(get_session)) -> Panel:
    panel = await session.get(Panel, panel_id)
    if panel is None:
        raise HTTPException(404, "Panel not found")
    return panel


@router.get("/{panel_id}/personas", response_model=list[PersonaOut])
async def get_personas(
    panel_id: str, session: AsyncSession = Depends(get_session)
) -> list[Persona]:
    rows = (
        await session.scalars(
            select(Persona).where(Persona.panel_id == panel_id).order_by(Persona.draw_index)
        )
    ).all()
    return list(rows)
