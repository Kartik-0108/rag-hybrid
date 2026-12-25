import asyncio

import httpx
import pytest
from fastapi.testclient import TestClient

from app.api import main
from app.api.index import Index
from app.config import Settings
from app.ingestion.schemas import DocumentChunk
from app.retrieval.pipeline import Mode


class Notes(Index):
    def search(
        self, question: str, top_k: int, mode: Mode, doc_ids: list[str] | None = None
    ) -> list[tuple[DocumentChunk, float | None]]:
        assert doc_ids == ["notes"]
        return [(DocumentChunk(
            doc_id="notes", chunk_id="example", title="Notes", section="Examples",
            page_start=44, page_end=44,
            text="An AWS Lambda function processes incoming sensor data.",
        ), 6.73)]


class Unavailable:
    def __init__(self, status: int) -> None:
        self.status = status

    async def complete(self, system: str, prompt: str) -> str:
        if self.status == 0:
            await asyncio.sleep(5)
            raise AssertionError("Expected provider deadline")
        httpx.Response(self.status, request=httpx.Request("POST", "https://example.test")).raise_for_status()
        return "malformed response"


@pytest.mark.parametrize(("status", "opt_in", "fallback", "warning"), [
    (503, True, True, "provider_http_503"),
    (429, True, True, "provider_http_429"),
    (0, True, True, "provider_timeout"),
    (503, False, False, "generation_unavailable"),
    (401, True, False, "provider_http_401"),
    (200, True, False, "invalid_generation_format"),
])
def test_scoped_provider_failure(
    monkeypatch: pytest.MonkeyPatch, status: int, opt_in: bool, fallback: bool, warning: str,
) -> None:
    monkeypatch.setattr(main, "EXCERPT_WAIT_SECONDS", 0.05)
    cfg = Settings(_env_file=None)
    with TestClient(main.create_app(cfg, Notes(cfg), Unavailable(status))) as client:
        data = client.post("/query", json={
            "question": "What is AWS Lambda?", "doc_ids": ["notes"], "allow_excerpt": opt_in,
        }).json()
    assert warning in data["warnings"]
    assert data["local_excerpt"] is fallback
    assert data["abstained"] is not fallback
    if fallback:
        assert data["citation_valid"] and data["answer_relevant"]
        assert "[1]" in data["answer"]
        assert data["citations"][0]["doc_id"] == "notes"
        assert data["citations"][0]["page_start"] == 44
    else:
        assert not data["citations"]
