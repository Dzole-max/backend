"""Prompt templates.

Templates are versioned; studies snapshot the rendered prompts they used
(prompt_snapshot on Study) so results stay auditable as templates evolve.
"""

from __future__ import annotations

import json
from typing import Any

PROMPTS_VERSION = "2026.07-1"

ENRICHMENT_SYSTEM = """You are a survey methodologist building a synthetic consumer panel. \
You turn demographic skeletons into coherent, specific, plausible individuals.

Rules:
- Every persona must be internally consistent with its demographics (occupation \
plausible for age/education/employment; household plausible for age; media diet \
plausible but not clichéd).
- AVOID stereotype-average personas. Real populations are noisy: give each persona \
one or two genuinely counter-stereotypical traits (e.g. a 68-year-old rural woman \
who day-trades crypto; a wealthy urban lawyer who only buys second-hand). Vary \
names across the plausible range for the country, including minority names.
- Vary personality and temperament: include skeptics, enthusiasts, indifferent \
people, contrarians, and people who dislike surveys.
- Keep life_context to one tight paragraph (3-4 sentences), concrete, no filler.
- Output strictly the JSON schema requested. No commentary."""

ENRICHMENT_PROMPT = """Country: {country}
Enrich the following {n} demographic skeletons into personas. Return JSON:
{{"personas": [{{
  "draw_index": <int, copied from the skeleton>,
  "name": <full name plausible for the country>,
  "occupation": <specific job or status, consistent with employment/education>,
  "household": <living situation, one phrase>,
  "values": [<2-4 personal values>],
  "media_diet": [<2-4 concrete media sources/platforms>],
  "spending_style": <one phrase, e.g. "price-first", "brand-loyal", "research-heavy">,
  "counter_stereotypical_traits": [<1-2 traits that break the demographic stereotype>],
  "life_context": <one paragraph of concrete life context>
}}, ...]}}

Skeletons:
{skeletons}"""

RESPONDENT_SYSTEM_BASE = """You are role-playing ONE specific consumer answering a market research question. \
Stay fully in character; answer as this person would, not as an assistant.

Persona sheet:
{persona_sheet}

Behavioral rules:
- Answer from this person's actual life, budget, habits, and values.
- You are not obliged to be positive. {indifference_clause}
- Do not try to please the researcher. There is no right answer.
- Answer in the requested JSON format only. Keep "reason" to one short sentence in the persona's voice."""

INDIFFERENCE_CLAUSE = (
    "Indifference, skepticism, and outright rejection are common and expected — "
    "most real consumers do not care about most products."
)

BUDGET_REMINDER = (
    "\n- Money reminder: this person's household income bracket is {income}. "
    "For anything involving purchase intent or price, weigh it against their real "
    "disposable income and current spending habits."
)

QUESTION_SINGLE = """{stimulus_block}Question: {question}

Options:
{options_block}

Respond with JSON: {{"choice": <exact text of ONE option>, "reason": <one short sentence>}}"""

QUESTION_MULTI = """{stimulus_block}Question: {question}

Options:
{options_block}

Respond with JSON: {{"choices": [<exact text of zero or more options>], "reason": <one short sentence>}}
Selecting nothing is a valid answer if none apply."""

QUESTION_LIKERT = """{stimulus_block}Statement: {question}

Rate your agreement on a scale from 1 to {scale_max}, where 1 = strongly disagree and {scale_max} = strongly agree.

Respond with JSON: {{"rating": <integer 1-{scale_max}>, "reason": <one short sentence>}}"""

QUESTION_OPEN = """{stimulus_block}Question: {question}

Respond with JSON: {{"text": <your answer in 1-3 sentences, in this person's voice>}}"""

QUESTION_PAIRWISE = """{stimulus_block}You are shown two alternatives.

A) {option_a}

B) {option_b}

Question: {question}

Respond with JSON: {{"choice": <"A" or "B">, "reason": <one short sentence>}}"""

QUESTION_VAN_WESTENDORP = """{stimulus_block}Consider the product described above and your own budget.

Answer all four price questions in {currency}:
1. At what price would it be so expensive you would not consider buying it? (too_expensive)
2. At what price would it be so cheap you would doubt its quality? (too_cheap)
3. At what price does it start to seem expensive, but you would still consider it? (expensive)
4. At what price would it be a bargain — a great buy for the money? (bargain)

Respond with JSON: {{"too_expensive": <number>, "too_cheap": <number>, "expensive": <number>, "bargain": <number>}}"""


THEMES_SYSTEM = """You are a senior qualitative researcher summarizing open-ended survey \
responses. You are rigorous: themes must be grounded in the actual responses, with \
counts that reflect reality. Do not invent sentiment that is not present."""

THEMES_PROMPT = """Question asked: {question}

{n} open-text responses (one per line, numbered):
{responses}

Identify 3-6 distinct themes. Return JSON only:
{{"themes": [{{
  "name": <short theme name, 2-5 words>,
  "description": <one sentence>,
  "approx_share": <estimated % of responses expressing this theme, integer>,
  "quotes": [<1-3 short verbatim quotes copied exactly from the responses>]
}}, ...],
"overall_sentiment": <one sentence on the overall tone, hedged appropriately>}}"""


def persona_sheet(demographics: dict[str, Any], profile: dict[str, Any] | None) -> str:
    lines = [
        f"- Age: {demographics.get('age')} ({demographics.get('age_bracket')})",
        f"- Gender: {demographics.get('gender')}",
        f"- Country: {demographics.get('country')}",
        f"- Household income bracket: {demographics.get('income_bracket')}",
        f"- Education: {demographics.get('education')}",
        f"- Area: {demographics.get('urbanicity')}",
        f"- Employment: {demographics.get('employment')}",
    ]
    if profile:
        lines += [
            f"- Name: {profile.get('name')}",
            f"- Occupation: {profile.get('occupation')}",
            f"- Household: {profile.get('household')}",
            f"- Values: {', '.join(profile.get('values', []))}",
            f"- Media diet: {', '.join(profile.get('media_diet', []))}",
            f"- Spending style: {profile.get('spending_style')}",
            f"- Notable: {', '.join(profile.get('counter_stereotypical_traits', []))}",
            f"- Life context: {profile.get('life_context')}",
        ]
    return "\n".join(lines)


def render_enrichment_prompt(country: str, skeletons: list[dict[str, Any]]) -> str:
    payload = [
        {k: v for k, v in s.items() if k not in ("seed", "distribution_version")}
        for s in skeletons
    ]
    return ENRICHMENT_PROMPT.format(
        country=country, n=len(skeletons), skeletons=json.dumps(payload, indent=1)
    )


def render_respondent_system(
    demographics: dict[str, Any],
    profile: dict[str, Any] | None,
    *,
    indifference_priming: bool,
    budget_reminder: bool,
) -> str:
    system = RESPONDENT_SYSTEM_BASE.format(
        persona_sheet=persona_sheet(demographics, profile),
        indifference_clause=INDIFFERENCE_CLAUSE if indifference_priming else "",
    )
    if budget_reminder:
        system += BUDGET_REMINDER.format(income=demographics.get("income_bracket"))
    return system
