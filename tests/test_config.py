"""Tests for settings. They never read the real .env file."""

import pytest
from pydantic import ValidationError

from aerolex.config import Settings


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic")
    monkeypatch.setenv("VOYAGE_API_KEY", "test-voyage")


def load() -> Settings:
    return Settings(_env_file=None)


@pytest.mark.parametrize("name", ["ANTHROPIC_API_KEY", "VOYAGE_API_KEY"])
def test_missing_or_blank_key_fails(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    monkeypatch.setenv(name, "")
    with pytest.raises(ValidationError):
        load()
    monkeypatch.delenv(name)
    with pytest.raises(ValidationError):
        load()


def test_environment_overrides_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QDRANT_HOST", "qdrant")
    assert load().qdrant_host == "qdrant"


def test_secrets_are_masked() -> None:
    assert "test-anthropic" not in repr(load())


def test_judge_is_not_the_generator() -> None:
    settings = load()
    assert settings.judge_model != settings.generator_model
