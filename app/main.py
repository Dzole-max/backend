from __future__ import annotations

from contextlib import asynccontextmanager
from collections.abc import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .api import jobs_api, panels, studies, validation_api
from .config import get_settings
from .db import init_db


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    await init_db()
    yield


app = FastAPI(title="Quorum API", version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(panels.router)
app.include_router(studies.router)
app.include_router(jobs_api.router)
app.include_router(validation_api.router)


@app.get("/api/health")
async def health() -> dict[str, object]:
    settings = get_settings()
    return {
        "status": "ok",
        "mock_llm": settings.mock_llm,
        "api_key_configured": bool(settings.anthropic_api_key),
        "respondent_model": settings.respondent_model,
        "generation_model": settings.generation_model,
    }
