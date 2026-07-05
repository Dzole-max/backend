"""Run a full Quorum study end-to-end from the terminal.

Usage (from backend/, with the venv active):
    python cli.py --country US --size 20 --seed 42
    MOCK_LLM=1 python cli.py --country US --size 20   (offline, simulated)

Proves the Phase-1 core loop: sample -> enrich -> simulate -> aggregate.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time

from app.config import get_settings
from app.core import analysis, sampling
from app.core.enrichment import enrich_skeletons
from app.core.population import load_population
from app.core.simulation import PersonaSpec, QuestionSpec, simulate_study
from app.db import init_db
from app.llm.client import LLMError, get_llm_client

DEMO_STIMULUS = (
    "Product concept: 'Brew Zero' — a premium instant coffee that promises "
    "barista-quality taste in 10 seconds, priced at $14.99 for 20 servings."
)

DEMO_QUESTIONS = [
    QuestionSpec(
        id="q1",
        kind="single",
        text="How likely are you to buy Brew Zero in the next 3 months?",
        options=[
            "Definitely would buy",
            "Probably would buy",
            "Might or might not",
            "Probably would not buy",
            "Definitely would not buy",
        ],
    ),
    QuestionSpec(
        id="q2",
        kind="likert",
        text="Brew Zero sounds like a product made for someone like me.",
        scale_max=5,
    ),
]


async def main(country: str, size: int, seed: int) -> int:
    settings = get_settings()
    await init_db()

    mode = "MOCK (simulated — not research data)" if settings.mock_llm else "REAL API"
    print(f"Quorum CLI study  |  mode: {mode}")
    print(f"Panel: {size} personas, country={country}, seed={seed}\n")

    if not settings.mock_llm and not settings.anthropic_api_key:
        print(
            "ERROR: ANTHROPIC_API_KEY is not set.\n"
            "  - set it in the environment or backend/.env to run real studies, or\n"
            "  - run with MOCK_LLM=1 for a simulated offline run.",
            file=sys.stderr,
        )
        return 1

    population = load_population(country)
    skeletons = sampling.sample_skeletons(population, size, seed)
    print(f"Sampled {len(skeletons)} skeletons from {population.version}")

    client = get_llm_client()

    t0 = time.perf_counter()
    print("Enriching personas (Sonnet, batches of 20)...")
    profiles = await enrich_skeletons(client, country, skeletons)
    print(f"  done in {time.perf_counter() - t0:.1f}s")

    sample = profiles[skeletons[0]["draw_index"]]
    print(f"  example persona: {sample.get('name')} — {sample.get('occupation')}")
    print(f"    counter-stereotypical: {sample.get('counter_stereotypical_traits')}\n")

    personas = [
        PersonaSpec(f"p{s['draw_index']}", s["draw_index"], s, profiles[s["draw_index"]])
        for s in skeletons
    ]

    mitigations = {"indifference_priming": True, "budget_reminder": True, "shuffle_options": True}
    print(f"Running study: {len(personas)} personas x {len(DEMO_QUESTIONS)} questions ...")

    done_marks = {"n": 0}

    async def on_progress(done: int, total: int, record: object) -> None:
        done_marks["n"] = done
        print(f"\r  {done}/{total} answers", end="", flush=True)

    t1 = time.perf_counter()
    records = await simulate_study(
        client, personas, DEMO_QUESTIONS,
        stimulus=DEMO_STIMULUS, mitigations=mitigations, on_progress=on_progress,
    )
    print(f"\n  done in {time.perf_counter() - t1:.1f}s\n")

    for q in DEMO_QUESTIONS:
        answers = [r.answer for r in records if r.question_id == q.id]
        dist = analysis.question_distribution(q.kind, answers, q.options, q.scale_max)
        print(f"== {q.text}")
        if q.kind == "single":
            for opt, pct in dist["percentages"].items():
                bar = "#" * int(pct / 2)
                print(f"   {opt:<28} {pct:5.1f}%  {bar}")
        elif q.kind == "likert":
            for rating, pct in dist["percentages"].items():
                bar = "#" * int(pct / 2)
                print(f"   {rating:>2}  {pct:5.1f}%  {bar}")
            if dist["mean"] is not None:
                print(f"   mean: {dist['mean']:.2f}   top-2-box: {dist['top_box']:.1f}%")
        errors = dist.get("errors", 0)
        if errors:
            print(f"   ({errors} unparseable answers excluded)")
        print()

    if settings.mock_llm:
        print("NOTE: this run used MOCK_LLM — every number above is simulated.")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run a demo Quorum study end-to-end.")
    parser.add_argument("--country", default="US")
    parser.add_argument("--size", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        raise SystemExit(asyncio.run(main(args.country.upper(), args.size, args.seed)))
    except LLMError as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
