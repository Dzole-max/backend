"""Persona enrichment: skeletons -> coherent individuals via Sonnet,
batched ~20 per call."""

from __future__ import annotations

import asyncio
from typing import Any

from ..llm.client import LLMClient, LLMRequest, parse_json_loosely
from ..llm.prompts import ENRICHMENT_SYSTEM, render_enrichment_prompt

BATCH_SIZE = 20


async def enrich_skeletons(
    client: LLMClient,
    country: str,
    skeletons: list[dict[str, Any]],
    *,
    panel_id: str | None = None,
    on_progress: Any = None,  # async callable(done, total) | None
) -> dict[int, dict[str, Any]]:
    """Return draw_index -> profile for all skeletons.

    Batches run concurrently (the client's semaphore bounds real
    parallelism). A batch whose response is missing a persona gets a
    minimal fallback profile rather than failing the whole panel.
    """
    batches = [skeletons[i : i + BATCH_SIZE] for i in range(0, len(skeletons), BATCH_SIZE)]
    profiles: dict[int, dict[str, Any]] = {}
    done = 0
    lock = asyncio.Lock()

    async def run_batch(batch: list[dict[str, Any]]) -> None:
        nonlocal done
        request = LLMRequest(
            purpose="enrichment",
            system=ENRICHMENT_SYSTEM,
            prompt=render_enrichment_prompt(country, batch),
            max_tokens=8000,
            panel_id=panel_id,
        )
        result = await client.complete(request)
        payload = parse_json_loosely(result.text)
        returned = {int(p["draw_index"]): p for p in payload.get("personas", []) if "draw_index" in p}
        async with lock:
            for skeleton in batch:
                idx = skeleton["draw_index"]
                profiles[idx] = returned.get(idx) or _fallback_profile(skeleton)
                done += 1
            if on_progress:
                await on_progress(done, len(skeletons))

    await asyncio.gather(*(run_batch(b) for b in batches))
    return profiles


def _fallback_profile(skeleton: dict[str, Any]) -> dict[str, Any]:
    return {
        "draw_index": skeleton["draw_index"],
        "name": None,
        "occupation": skeleton.get("employment"),
        "household": None,
        "values": [],
        "media_diet": [],
        "spending_style": None,
        "counter_stereotypical_traits": [],
        "life_context": "(enrichment unavailable for this persona)",
        "enrichment_fallback": True,
    }
