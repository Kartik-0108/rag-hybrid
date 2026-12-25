"""Keep developer .env credentials and provider URLs out of offline tests."""

import pytest

from app.config import Settings


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    for name in ("LLM_PROVIDER", "OPENAI_BASE_URL", "OPENAI_REASONING_EFFORT",
                 "OPENAI_MODEL", "OPENAI_API_KEY", "ANTHROPIC_MODEL", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
