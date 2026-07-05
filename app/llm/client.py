"""LLM client layer.

Every model call in Quorum goes through one of these clients so that:
- concurrency is bounded (one shared semaphore),
- retries with exponential backoff are uniform,
- every prompt/response/token count is written to the llm_calls audit
  table (experiments must be reproducible),
- cost is tracked per study/panel.

`LLMClient` is provider-agnostic; `AnthropicLLMClient` is the real
implementation, `MockLLMClient` a clearly-labeled offline substitute.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

from ..config import get_settings
from ..db import SessionLocal
from ..models import LLMCall


@dataclass
class LLMRequest:
    purpose: str  # enrichment | respondent | analysis
    prompt: str
    system: str | None = None
    model: str | None = None  # defaults chosen by purpose
    max_tokens: int = 2048
    json_schema: dict[str, Any] | None = None  # structured output, if supported
    study_id: str | None = None
    panel_id: str | None = None


@dataclass
class LLMResult:
    text: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    is_mock: bool = False
    parsed: Any = field(default=None)  # populated by parse_json helpers


class LLMError(RuntimeError):
    pass


class LLMClient(Protocol):
    async def complete(self, request: LLMRequest) -> LLMResult: ...


def parse_json_loosely(text: str) -> Any:
    """Defensive JSON extraction: tolerates markdown fences and prose
    around the payload."""
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Last resort: find the outermost JSON object/array.
        for open_c, close_c in (("{", "}"), ("[", "]")):
            start = text.find(open_c)
            end = text.rfind(close_c)
            if start != -1 and end > start:
                try:
                    return json.loads(text[start : end + 1])
                except json.JSONDecodeError:
                    continue
    raise LLMError(f"Model returned unparseable JSON: {text[:300]!r}")


def _cost(model: str, input_tokens: int, output_tokens: int) -> float:
    prices = get_settings().price_per_mtok.get(model)
    if not prices:
        return 0.0
    return (input_tokens * prices["input"] + output_tokens * prices["output"]) / 1_000_000


async def _log_call(
    request: LLMRequest,
    model: str,
    *,
    text: str | None,
    input_tokens: int,
    output_tokens: int,
    is_mock: bool,
    error: str | None = None,
) -> None:
    async with SessionLocal() as session:
        session.add(
            LLMCall(
                purpose=request.purpose,
                model=model,
                study_id=request.study_id,
                panel_id=request.panel_id,
                prompt=request.prompt,
                system=request.system,
                response_text=text,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cost_usd=_cost(model, input_tokens, output_tokens),
                is_mock=is_mock,
                error=error,
            )
        )
        await session.commit()


class AnthropicLLMClient:
    """Real client. Bounded concurrency + retry with exponential backoff
    on rate limits and 5xx (in addition to the SDK's built-in retries)."""

    def __init__(self) -> None:
        import anthropic

        settings = get_settings()
        if not settings.anthropic_api_key:
            raise LLMError(
                "ANTHROPIC_API_KEY is not set. Set it in the environment (or in "
                "backend/.env), or run with MOCK_LLM=1 for offline UI development."
            )
        self._anthropic = anthropic
        self._client = anthropic.AsyncAnthropic(api_key=settings.anthropic_api_key)
        self._semaphore = asyncio.Semaphore(settings.llm_max_concurrency)
        self._max_retries = settings.llm_max_retries

    def _default_model(self, purpose: str) -> str:
        settings = get_settings()
        return settings.respondent_model if purpose == "respondent" else settings.generation_model

    async def complete(self, request: LLMRequest) -> LLMResult:
        model = request.model or self._default_model(request.purpose)
        kwargs: dict[str, Any] = {
            "model": model,
            "max_tokens": request.max_tokens,
            "messages": [{"role": "user", "content": request.prompt}],
        }
        if request.system:
            kwargs["system"] = request.system
        if request.json_schema is not None:
            kwargs["output_config"] = {
                "format": {"type": "json_schema", "schema": request.json_schema}
            }

        last_error: Exception | None = None
        async with self._semaphore:
            for attempt in range(self._max_retries + 1):
                try:
                    response = await self._client.messages.create(**kwargs)
                    if response.stop_reason == "refusal":
                        raise LLMError(f"Model refused the request (model={model}).")
                    text = "".join(
                        block.text for block in response.content if block.type == "text"
                    )
                    result = LLMResult(
                        text=text,
                        input_tokens=response.usage.input_tokens,
                        output_tokens=response.usage.output_tokens,
                        cost_usd=_cost(
                            model, response.usage.input_tokens, response.usage.output_tokens
                        ),
                    )
                    await _log_call(
                        request,
                        model,
                        text=text,
                        input_tokens=result.input_tokens,
                        output_tokens=result.output_tokens,
                        is_mock=False,
                    )
                    return result
                except (
                    self._anthropic.RateLimitError,
                    self._anthropic.InternalServerError,
                    self._anthropic.APIConnectionError,
                ) as exc:
                    last_error = exc
                    if attempt < self._max_retries:
                        delay = min(2**attempt + random.uniform(0, 1), 30)
                        await asyncio.sleep(delay)

        assert last_error is not None
        await _log_call(
            request, model, text=None, input_tokens=0, output_tokens=0,
            is_mock=False, error=str(last_error),
        )
        raise LLMError(f"LLM call failed after retries: {last_error}") from last_error


class MockLLMClient:
    """Deterministic offline stand-in for UI development and tests.

    Never pretends to be real research output: every result and every DB
    row it produces is flagged is_mock=True, and the UI labels mock runs.
    """

    async def complete(self, request: LLMRequest) -> LLMResult:
        text = self._generate(request)
        await _log_call(
            request,
            "mock",
            text=text,
            input_tokens=len(request.prompt) // 4,
            output_tokens=len(text) // 4,
            is_mock=True,
        )
        return LLMResult(
            text=text,
            input_tokens=len(request.prompt) // 4,
            output_tokens=len(text) // 4,
            cost_usd=0.0,
            is_mock=True,
        )

    def _generate(self, request: LLMRequest) -> str:
        # Deterministic per (persona system + prompt) so tests are stable
        # but different personas still answer differently.
        digest = hashlib.sha256((request.system or "").encode() + request.prompt.encode()).hexdigest()
        rng = random.Random(int(digest[:12], 16))

        if request.purpose == "enrichment":
            count = request.prompt.count('"draw_index"')
            personas = []
            for i in range(count):
                personas.append(
                    {
                        "draw_index": self._nth_draw_index(request.prompt, i),
                        "name": f"Mock Person {rng.randint(100, 999)}-{i}",
                        "occupation": rng.choice(
                            ["teacher", "nurse", "electrician", "analyst", "shop owner", "retired clerk"]
                        ),
                        "household": rng.choice(
                            ["lives alone", "married, two kids", "shares a flat", "lives with partner"]
                        ),
                        "values": rng.sample(
                            ["frugality", "novelty", "tradition", "status", "sustainability", "convenience"], 2
                        ),
                        "media_diet": rng.sample(
                            ["TikTok", "local TV news", "podcasts", "print newspaper", "YouTube", "Reddit"], 2
                        ),
                        "spending_style": rng.choice(
                            ["price-first", "brand-loyal", "research-heavy", "impulse-prone"]
                        ),
                        "counter_stereotypical_traits": [
                            rng.choice(
                                ["retired but avid gamer", "rural EV enthusiast", "high earner, extreme couponer",
                                 "teenaged opera fan", "tech-averse engineer"]
                            )
                        ],
                        "life_context": "Simulated persona generated by MOCK_LLM mode — not a real model output.",
                    }
                )
            return json.dumps({"personas": personas})

        if request.purpose == "respondent":
            # Detect the question type from the JSON contract in the prompt.
            if '"rating"' in request.prompt:
                m = re.search(r"scale from 1 to (\d+)", request.prompt)
                scale = int(m.group(1)) if m else 5
                return json.dumps(
                    {"rating": rng.randint(1, scale), "reason": "Mock respondent (MOCK_LLM mode)."}
                )
            if '"too_expensive"' in request.prompt:
                base = rng.uniform(5, 25)
                return json.dumps(
                    {
                        "too_cheap": round(base * 0.4, 2),
                        "bargain": round(base * 0.7, 2),
                        "expensive": round(base * 1.3, 2),
                        "too_expensive": round(base * 1.8, 2),
                    }
                )
            if '<"A" or "B">' in request.prompt:
                return json.dumps(
                    {"choice": rng.choice(["A", "B"]), "reason": "Mock respondent (MOCK_LLM mode)."}
                )
            options = re.findall(r'^[A-Z]\)\s*(.+)$', request.prompt, re.MULTILINE)
            if options and '"choices"' in request.prompt:
                k = rng.randint(0, min(2, len(options)))
                return json.dumps(
                    {"choices": rng.sample(options, k), "reason": "Mock respondent (MOCK_LLM mode)."}
                )
            if options:
                return json.dumps(
                    {"choice": rng.choice(options), "reason": "Mock respondent (MOCK_LLM mode)."}
                )
            return json.dumps({"text": "Mock open-text answer (MOCK_LLM mode)."})

        if '"themes"' in request.prompt:
            return json.dumps(
                {
                    "themes": [
                        {
                            "name": "Mock theme",
                            "description": "Placeholder theme generated by MOCK_LLM mode.",
                            "approx_share": 60,
                            "quotes": ["Mock open-text answer (MOCK_LLM mode)."],
                        },
                        {
                            "name": "Another mock theme",
                            "description": "Second placeholder theme (MOCK_LLM mode).",
                            "approx_share": 40,
                            "quotes": ["Mock open-text answer (MOCK_LLM mode)."],
                        },
                    ],
                    "overall_sentiment": "Simulated output — MOCK_LLM mode, not real analysis.",
                }
            )
        return json.dumps({"summary": "Mock analysis (MOCK_LLM mode)."})

    @staticmethod
    def _nth_draw_index(prompt: str, n: int) -> int:
        matches = re.findall(r'"draw_index":\s*(\d+)', prompt)
        return int(matches[n]) if n < len(matches) else n


def get_llm_client() -> LLMClient:
    if get_settings().mock_llm:
        return MockLLMClient()
    return AnthropicLLMClient()
