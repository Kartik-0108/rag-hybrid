import asyncio
import json
from functools import partial

import httpx
import pytest

from app.config import Settings
from app.generation.grounded import generate
from app.generation.llm import ProviderClient
from app.ingestion.schemas import DocumentChunk


@pytest.mark.parametrize(("base_url", "model", "effort"), [
    (None, "test-model", None),
    ("https://generativelanguage.googleapis.com/v1beta/openai/", "gemini-3.8-flash", None),
    ("http://localhost:11434/v1/", "qwen3:8b", "none"),
    ("http://host.docker.internal:11434/v1", "qwen3:8b", "none"),
    ("https://example.test/v1", "test-model", "low"),
    ("https://example.test/v1/", "test-model", ""),
])
def test_compatible_provider(
    monkeypatch: pytest.MonkeyPatch, base_url: str | None, model: str, effort: str | None,
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_MODEL", model)
    for name, value in (("OPENAI_BASE_URL", base_url), ("OPENAI_REASONING_EFFORT", effort)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    cfg = Settings(_env_file=None)
    source = DocumentChunk(
        chunk_id="one", doc_id="manual", title="Manual", section="Logs",
        page_start=1, page_end=1, text="Retain audit logs for 90 days.",
    )
    answer = "Retain audit logs for 90 days [1]."
    draft = json.dumps({
        "answer": answer,
        "citations": [{"n": 1, "doc_id": "manual", "page_start": 1, "page_end": 1,
                       "quote": source.text}],
    })

    def respond(request: httpx.Request) -> httpx.Response:
        expected = (base_url or "https://api.openai.com/v1").removesuffix("/")
        assert request.method == "POST"
        assert str(request.url) == expected + "/chat/completions"
        assert request.headers["authorization"] == "Bearer test-key"
        payload = json.loads(request.content)
        assert payload["model"] == model
        assert payload["response_format"] == {"type": "json_object"}
        if effort:
            assert payload["reasoning_effort"] == effort
        else:
            assert "reasoning_effort" not in payload
        content = "<think>first\n[9]</think>\n<think>second</think>\n" + draft
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    monkeypatch.setattr(
        httpx, "AsyncClient", partial(httpx.AsyncClient, transport=httpx.MockTransport(respond))
    )
    result = asyncio.run(generate(
        "How long should we retain audit logs?", [(source, None)], ProviderClient(cfg), cfg,
    ))
    assert not result.abstained
    assert result.answer == answer
    assert result.citation_valid
    assert result.citations[0].chunk_id == source.chunk_id
