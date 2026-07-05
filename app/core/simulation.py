"""Respondent simulation.

Each persona answers each question through one LLM call with a strict
JSON response contract, parsed defensively. Anti-sycophancy mitigations
are per-study flags:
- indifference_priming: tell the respondent that rejection is normal
- budget_reminder: restate income constraints for purchase-intent asks
- shuffle_options: per-respondent option order (kills position bias)
"""

from __future__ import annotations

import asyncio
import random
import string
from dataclasses import dataclass
from typing import Any

from ..llm.client import LLMClient, LLMError, LLMRequest, parse_json_loosely
from ..llm import prompts


@dataclass
class QuestionSpec:
    id: str
    kind: str  # single|multi|likert|open|pairwise|van_westendorp
    text: str
    options: list[str] | None = None
    scale_max: int | None = None
    currency: str = "USD"


@dataclass
class PersonaSpec:
    id: str
    draw_index: int
    demographics: dict[str, Any]
    profile: dict[str, Any] | None


@dataclass
class AnswerRecord:
    persona_id: str
    question_id: str
    answer: dict[str, Any]
    option_order: list[str] | None
    error: str | None = None


def _stimulus_block(stimulus: str | None) -> str:
    if not stimulus:
        return ""
    return f"You are shown the following:\n---\n{stimulus}\n---\n\n"


def shuffled_options(options: list[str], persona_index: int, question_id: str, enabled: bool) -> list[str]:
    """Deterministic per-respondent option order (reproducible runs)."""
    if not enabled:
        return list(options)
    rng = random.Random(f"{persona_index}:{question_id}")
    order = list(options)
    rng.shuffle(order)
    return order


def _letters(n: int) -> list[str]:
    return list(string.ascii_uppercase[:n])


def render_question_prompt(
    question: QuestionSpec,
    stimulus: str | None,
    option_order: list[str] | None,
) -> str:
    stim = _stimulus_block(stimulus)
    if question.kind in ("single", "multi"):
        assert option_order is not None
        options_block = "\n".join(
            f"{letter}) {opt}" for letter, opt in zip(_letters(len(option_order)), option_order)
        )
        template = prompts.QUESTION_SINGLE if question.kind == "single" else prompts.QUESTION_MULTI
        return template.format(stimulus_block=stim, question=question.text, options_block=options_block)
    if question.kind == "likert":
        return prompts.QUESTION_LIKERT.format(
            stimulus_block=stim, question=question.text, scale_max=question.scale_max or 5
        )
    if question.kind == "open":
        return prompts.QUESTION_OPEN.format(stimulus_block=stim, question=question.text)
    if question.kind == "pairwise":
        assert question.options and len(question.options) == 2
        a, b = (option_order or question.options)[:2]
        return prompts.QUESTION_PAIRWISE.format(
            stimulus_block=stim, question=question.text, option_a=a, option_b=b
        )
    if question.kind == "van_westendorp":
        return prompts.QUESTION_VAN_WESTENDORP.format(stimulus_block=stim, currency=question.currency)
    raise ValueError(f"Unknown question kind: {question.kind}")


def validate_answer(
    question: QuestionSpec,
    raw: Any,
    option_order: list[str] | None,
) -> dict[str, Any]:
    """Normalize and validate a parsed model answer against the question
    contract. Raises LLMError when unusable."""
    if not isinstance(raw, dict):
        raise LLMError(f"Answer is not a JSON object: {raw!r}")

    if question.kind == "single":
        choice = _match_option(str(raw.get("choice", "")), option_order or [])
        return {"choice": choice, "reason": _clip(raw.get("reason"))}

    if question.kind == "multi":
        choices_raw = raw.get("choices", [])
        if not isinstance(choices_raw, list):
            raise LLMError("multi answer missing 'choices' list")
        choices = [_match_option(str(c), option_order or []) for c in choices_raw]
        return {"choices": choices, "reason": _clip(raw.get("reason"))}

    if question.kind == "likert":
        scale = question.scale_max or 5
        rating = raw.get("rating")
        if not isinstance(rating, (int, float)) or not (1 <= int(rating) <= scale):
            raise LLMError(f"likert rating out of range 1-{scale}: {rating!r}")
        return {"rating": int(rating), "reason": _clip(raw.get("reason"))}

    if question.kind == "open":
        text = raw.get("text")
        if not isinstance(text, str) or not text.strip():
            raise LLMError("open answer missing 'text'")
        return {"text": text.strip()}

    if question.kind == "pairwise":
        choice = str(raw.get("choice", "")).strip().upper()
        if choice not in ("A", "B"):
            raise LLMError(f"pairwise choice must be A or B, got {choice!r}")
        shown = option_order or (question.options or [])
        picked = shown[0] if choice == "A" else shown[1]
        return {"choice": picked, "reason": _clip(raw.get("reason"))}

    if question.kind == "van_westendorp":
        out: dict[str, Any] = {}
        for key in ("too_expensive", "too_cheap", "expensive", "bargain"):
            value = raw.get(key)
            if not isinstance(value, (int, float)) or value < 0:
                raise LLMError(f"van_westendorp field {key!r} invalid: {value!r}")
            out[key] = float(value)
        return out

    raise ValueError(f"Unknown question kind: {question.kind}")


def _match_option(candidate: str, options: list[str]) -> str:
    """Map a model answer back onto a canonical option, tolerating letter
    prefixes ("B) Pepsi"), case, and whitespace drift."""
    c = candidate.strip()
    # Bare letter or "B)" style
    letter = c.rstrip(")").strip().upper()
    letters = _letters(len(options))
    if letter in letters:
        return options[letters.index(letter)]
    for opt in options:
        if c.lower() == opt.lower():
            return opt
    # "B) Pepsi" style
    for i, l in enumerate(letters):
        if c.upper().startswith(f"{l})") and i < len(options):
            return options[i]
    for opt in options:
        if opt.lower() in c.lower() or c.lower() in opt.lower():
            return opt
    raise LLMError(f"Choice {candidate!r} does not match any option {options}")


def _clip(value: Any, limit: int = 500) -> str | None:
    if value is None:
        return None
    return str(value)[:limit]


async def simulate_question(
    client: LLMClient,
    persona: PersonaSpec,
    question: QuestionSpec,
    *,
    stimulus: str | None,
    mitigations: dict[str, Any],
    study_id: str | None = None,
) -> AnswerRecord:
    option_order: list[str] | None = None
    if question.options and question.kind in ("single", "multi", "pairwise"):
        option_order = shuffled_options(
            question.options,
            persona.draw_index,
            question.id,
            bool(mitigations.get("shuffle_options", True)),
        )

    system = prompts.render_respondent_system(
        persona.demographics,
        persona.profile,
        indifference_priming=bool(mitigations.get("indifference_priming", True)),
        budget_reminder=bool(mitigations.get("budget_reminder", True)),
    )
    prompt = render_question_prompt(question, stimulus, option_order)

    request = LLMRequest(
        purpose="respondent",
        system=system,
        prompt=prompt,
        max_tokens=600,
        study_id=study_id,
    )
    try:
        result = await client.complete(request)
        answer = validate_answer(question, parse_json_loosely(result.text), option_order)
        return AnswerRecord(persona.id, question.id, answer, option_order)
    except LLMError as exc:
        return AnswerRecord(
            persona.id, question.id, {"error": str(exc)}, option_order, error=str(exc)
        )


async def simulate_study(
    client: LLMClient,
    personas: list[PersonaSpec],
    questions: list[QuestionSpec],
    *,
    stimulus: str | None,
    mitigations: dict[str, Any],
    study_id: str | None = None,
    on_progress: Any = None,  # async callable(done, total, record) | None
) -> list[AnswerRecord]:
    """Run every persona through every question. Concurrency is bounded
    by the LLM client's semaphore; progress fires per completed answer."""
    total = len(personas) * len(questions)
    done = 0
    lock = asyncio.Lock()
    records: list[AnswerRecord] = []

    async def one(persona: PersonaSpec, question: QuestionSpec) -> None:
        nonlocal done
        record = await simulate_question(
            client, persona, question,
            stimulus=stimulus, mitigations=mitigations, study_id=study_id,
        )
        async with lock:
            records.append(record)
            done += 1
            if on_progress:
                await on_progress(done, total, record)

    await asyncio.gather(*(one(p, q) for p in personas for q in questions))
    return records
