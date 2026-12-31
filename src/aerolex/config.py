"""
config.py - Application settings

WHAT: Every setting AeroLex reads, typed and validated in one place.
WHY:  v1 kept a model name in settings but hardcoded a different one in five
      modules, so changing the setting did nothing. All code must read it here.
HOW:  Pydantic reads environment variables first, then the .env file in the
      project root. Docker can therefore override any value without code changes.

Docs: https://docs.pydantic.dev/latest/concepts/pydantic_settings/
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Validated settings. Secrets are masked when printed or logged."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    anthropic_api_key: SecretStr = Field(min_length=1)
    voyage_api_key: SecretStr = Field(min_length=1)

    # The judge differs from the generator so a model never grades its own answer.
    generator_model: str = "claude-sonnet-5-6"
    classifier_model: str = "claude-haiku-5-5"
    judge_model: str = "claude-opus-5-6"
    embedding_model: str = "voyage-4"
    reranker_model: str = "rerank-3"

    # Paid calls stop when this much has been spent in total.
    spending_limit_usd: float = Field(default=10.0, gt=0)

    # Voyage allows this much without a payment method. With one, set them in .env to
    # 2000000 and 1000 (still below its limits of 2M to 16M tokens and 2,000 calls).
    voyage_tokens_per_minute: int = Field(default=10_000, gt=0)
    voyage_calls_per_minute: int = Field(default=3, gt=0)

    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    # Not "aerolex_voyage": v1 data must never mix with v2 data.
    qdrant_collection: str = "aerolex_v2"

    # Records of experiments (MLflow). A file, so saving never depends on a server.
    tracking_database: Path = PROJECT_ROOT / "data" / "mlflow.db"

    app_env: Literal["development", "staging", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"


@lru_cache
def get_settings() -> Settings:
    """Return the shared settings, loaded on first use rather than at import."""
    return Settings()
