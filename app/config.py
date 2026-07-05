"""Application configuration.

Everything environment-dependent lives here so the rest of the codebase
imports settings instead of reading os.environ directly.
"""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # SQLite for dev; swap to e.g. postgresql+asyncpg://... for production.
    database_url: str = "sqlite+aiosqlite:///./quorum.db"

    # LLM configuration. Respondents run on Haiku (cheap/fast); persona
    # enrichment and analysis summaries run on Sonnet.
    anthropic_api_key: str | None = None
    respondent_model: str = "claude-haiku-4-5-20251001"
    generation_model: str = "claude-sonnet-4-6"

    # When true, all LLM calls are served by a deterministic mock. Clearly
    # surfaced in the UI — for offline development only, never for results.
    mock_llm: bool = False

    # Concurrency bound for respondent calls.
    llm_max_concurrency: int = 10
    llm_max_retries: int = 4

    # Approximate pricing (USD per million tokens) for cost estimation.
    price_per_mtok: dict[str, dict[str, float]] = {
        "claude-haiku-4-5-20251001": {"input": 1.00, "output": 5.00},
        "claude-sonnet-4-6": {"input": 3.00, "output": 15.00},
    }


@lru_cache
def get_settings() -> Settings:
    return Settings()
