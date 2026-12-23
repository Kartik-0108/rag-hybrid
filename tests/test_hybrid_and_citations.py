import asyncio
import json
from collections.abc import Sequence
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api.index import Index
from app.api.main import create_app
from app.config import Settings
from app.generation.citation_verifier import verify_citations
from app.generation.grounded import generate
from app.ingestion.schemas import DocumentChunk
from app.retrieval.hybrid import HybridRRFRetriever, RerankedRetriever

TEXT = "Retain audit logs for 90 days."
SOURCE = DocumentChunk(
    chunk_id="one", doc_id="manual", title="Manual", section="Logs",
    page_start=1, page_end=1, text=TEXT,
)


def draft(answer: str = "Retain audit logs for 90 days [1].", **changes: object) -> str:
    citation = {"n": 1, "doc_id": "manual", "page_start": 1, "page_end": 1, "quote": TEXT}
    return json.dumps({"answer": answer, "citations": [{**citation, **changes}]})


class FakeLLM:
    def __init__(self) -> None:
        self.calls = 0

    async def complete(self, system: str, prompt: str) -> str:
        self.calls += 1
        assert "[1]" in prompt and TEXT in prompt
        return draft()


class FakeEncoder:
    def documents(self, texts: list[str]) -> list[list[float]]:
        return [self.query(t) for t in texts]

    def query(self, question: str) -> list[float]:
        return [1.0, 0.0] if "logs" in question else [0.0, 1.0]


class FakeReranker:
    def rank(
        self, question: str, chunks: Sequence[DocumentChunk]
    ) -> list[tuple[DocumentChunk, float]]:
        return [(chunk, 2.0) for chunk in reversed(chunks)]


def test_rrf_order_deduplication_and_rerank_pool() -> None:
    a = SOURCE
    b = a.model_copy(update={"chunk_id": "two"})
    c = a.model_copy(update={"chunk_id": "three"})
    calls: list[int] = []

    def sparse(question: str, limit: int) -> list[DocumentChunk]:
        calls.append(limit)
        return [a, b, a]

    def dense(question: str, limit: int) -> list[DocumentChunk]:
        calls.append(limit)
        return [c, b]

    hybrid = HybridRRFRetriever(sparse, dense, bm25_top_k=3, dense_top_k=2)
    assert hybrid("logs", 10) == [b, a, c]
    assert calls == [3, 2]
    reranked = RerankedRetriever(hybrid, FakeReranker(), pool=3)
    assert reranked("logs", 1) == [c]


def test_valid_citation_and_source_identity() -> None:
    result = verify_citations(draft(), [SOURCE])
    assert not result.abstained
    assert result.citations[0].chunk_id == SOURCE.chunk_id
    assert result.citations[0].section == "Logs"


@pytest.mark.parametrize("raw", [
    "not JSON", draft("No marker"), draft("Unrelated penguins [1]"),
    draft("Retain audit logs for 5 days [1]"), draft("Retain logs [2]"),
    draft("Uncited. Retain logs [1]"), draft("Retain logs [1]\nAnother claim"),
    draft("Retain logs [0]"), draft("Retain logs [1][x]"), draft(n=2),
    draft(doc_id="other"), draft(page_start=2), draft(page_end=2),
    draft(quote="Keep logs forever"),
])
def test_unverified_output_is_withheld(raw: str) -> None:
    answer = verify_citations(raw, [SOURCE])
    assert answer.abstained and answer.warnings
    assert not answer.citations
    assert "Retain logs" not in answer.answer


def test_abstain_before_generation() -> None:
    llm = FakeLLM()
    cfg = Settings(min_rerank_score=0.5, min_evidence_overlap=0.2)
    for candidates in ([], [(SOURCE, 0.49)], [(SOURCE, None)]):
        result = asyncio.run(generate("Penguins?", candidates, llm, cfg))
        assert result.abstained
    assert llm.calls == 0


def test_api_ingestion_and_query_offline(tmp_path: Path) -> None:
    cfg = Settings(
        raw_dir=tmp_path / "raw", chunks_path=tmp_path / "chunks.jsonl",
        qdrant_path=tmp_path / "index", qdrant_url=None, min_rerank_score=0,
        min_evidence_overlap=0.1,
    )
    llm = FakeLLM()
    index = Index(cfg, FakeEncoder(), FakeReranker())
    with TestClient(create_app(cfg, index, llm)) as client:
        assert client.get("/health").json()["status"] == "ok"
        query = {"question": "Retain audit logs?", "top_k": 1}
        assert client.post("/query", json=query).json()["abstained"]
        bad = {"files": ("../escape.md", TEXT)}
        assert client.post("/ingest", files=bad).status_code == 422
        files = {"files": ("manual.md", "# Logs\n" + TEXT)}
        assert client.post("/ingest", files=files).json()["chunks"] == 1
        assert client.post("/ingest", files=files).status_code == 409
        assert client.post("/ingest").json()["chunks"] == 1
        for mode in ("bm25", "dense", "hybrid", "hybrid_rerank"):
            response = client.post("/query", json={**query, "mode": mode})
            assert response.status_code == 200
            data = response.json()
            assert not data["abstained"] and data["request_id"]
            assert data["timings"]["total_ms"] >= 0
            assert data["citations"][0]["doc_id"] == "manual"
        assert llm.calls == 4
        assert client.post("/query", json={**query, "top_k": 0}).status_code == 422


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_provider_contract_without_network(provider: str, monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx
    from pydantic import SecretStr

    from app.generation.llm import ProviderClient

    cfg = Settings(
        llm_provider=provider, openai_model="test-openai", anthropic_model="test-anthropic",
        openai_api_key=SecretStr("offline"), anthropic_api_key=SecretStr("offline"),
    )

    def respond(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert payload["model"] == f"test-{provider}"
        assert TEXT in payload["messages"][-1]["content"]
        if provider == "openai":
            assert request.url.host == "api.openai.com"
            assert request.headers["authorization"] == "Bearer offline"
            return httpx.Response(200, json={"choices": [{"message": {"content": draft()}}]})
        assert request.url.host == "api.anthropic.com"
        assert request.headers["x-api-key"] == "offline"
        return httpx.Response(200, json={"content": [{"type": "text", "text": draft()}]})

    original = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient",
        lambda timeout: original(transport=httpx.MockTransport(respond), timeout=timeout),
    )
    result = asyncio.run(generate("logs", [(SOURCE, None)], ProviderClient(cfg), cfg))
    assert not result.abstained
    assert result.citations[0].chunk_id == SOURCE.chunk_id
