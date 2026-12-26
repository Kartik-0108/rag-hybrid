import asyncio
import json
from collections.abc import AsyncIterator, Sequence
from functools import partial
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from app.api.index import Index
from app.api.main import create_app
from app.api.streaming import query_events
from app.config import Settings
from app.generation.grounded import generate
from app.generation.llm import ProviderClient
from app.ingestion.ingest import read_chunks
from app.ingestion.schemas import DocumentChunk
from app.retrieval.pipeline import live_collection

QUESTION = "What is the audit policy?"
PASSAGE = "The audit policy lasts ten days."
BODY = {"question": QUESTION, "doc_ids": ["alpha"], "allow_excerpt": True, "conversation_id": "new"}


class Encoder:
    def __init__(self) -> None:
        self.embedded: list[str] = []

    def documents(self, texts: list[str]) -> list[list[float]]:
        self.embedded.extend(texts)
        return [self.query(t) for t in texts]

    def query(self, question: str) -> list[float]:
        return [1.0, 0.0]


class Ranker:
    def rank(
        self, question: str, chunks: Sequence[DocumentChunk], doc_ids: list[str] | None = None,
    ) -> list[tuple[DocumentChunk, float]]:
        return [(c, 1.0) for c in chunks]


@pytest.fixture
def cfg(tmp_path: Path) -> Settings:
    return Settings(
        raw_dir=tmp_path / "raw", chunks_path=tmp_path / "chunks.jsonl",
        chats_db_path=tmp_path / "chats.db", qdrant_url=None, qdrant_path=tmp_path / "vectors",
        openai_api_key=None, anthropic_api_key=None, llm_provider="openai",
    )


def upload(client: TestClient, name: str = "alpha", text: str = PASSAGE) -> None:
    assert client.post("/upload", files={"file": (name + ".md", text)}).status_code == 200


def test_delete_document_and_last_document(cfg: Settings) -> None:
    encoder = Encoder()
    index = Index(cfg, encoder)
    with TestClient(create_app(cfg, index)) as client:
        upload(client)
        upload(client, "beta", "The second audit policy lasts seven days.")
        encoder.embedded.clear()
        for invalid in ("missing", "..%5Calpha", "%2E%2E%2Falpha", "C%3Aalpha"):
            assert client.delete("/documents/" + invalid).status_code in (404, 422)
        response = client.delete("/documents/alpha")
        assert response.status_code == 200
        assert response.json() == {"deleted": True, "doc_id": "alpha", "removed_chunks": 1}
        assert client.delete("/documents/alpha").status_code == 404
        assert not (cfg.raw_dir / "alpha.md").exists()
        assert (cfg.raw_dir / "beta.md").exists()
        assert [c.doc_id for c in read_chunks(cfg.chunks_path)] == ["beta"]
        for mode in ("bm25", "dense", "hybrid"):
            assert [c.doc_id for c, _ in index.search("audit", 5, mode)] == ["beta"]
        assert not encoder.embedded
        assert index.client and index.client.count(live_collection(cfg)).count == 1
    # Delete from a cold service, without reloading models or embedding anything.
    cold = Index(cfg, encoder)
    with TestClient(create_app(cfg, cold)) as client:
        assert client.delete("/documents/beta").json()["removed_chunks"] == 1
        assert cold.client and cold.client.count(live_collection(cfg)).count == 0
        assert cfg.chunks_path.read_bytes() == b""
        assert client.get("/documents").json() == []
        assert cold.search("audit", 5, "dense") == []
        assert not encoder.embedded
        upload(client)
        assert [d["doc_id"] for d in client.get("/documents").json()] == ["alpha"]


def test_failed_commit_restores_file_and_vectors(cfg: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    index = Index(cfg, Encoder())
    with TestClient(create_app(cfg, index)) as client:
        upload(client)
        replace = Path.replace

        def fail_commit(self: Path, target: Path) -> Path:
            if target == cfg.chunks_path:
                raise PermissionError("locked")
            return replace(self, target)

        monkeypatch.setattr(Path, "replace", fail_commit)
        with pytest.raises(PermissionError):
            index.delete_document("alpha")
        assert (cfg.raw_dir / "alpha.md").read_text() == PASSAGE
        assert read_chunks(cfg.chunks_path)[0].doc_id == "alpha"
        assert index.search("audit", 1, "dense")[0][0].doc_id == "alpha"
        assert index.search("audit", 1, "bm25")[0][0].doc_id == "alpha"


def events(client: TestClient, **overrides: object) -> list[tuple[str, dict[str, Any]]]:
    response = client.post("/query/stream", json={**BODY, **overrides})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"
    result = []
    for frame in response.text.replace("\r\n", "\n").strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in frame.splitlines() if ": " in line)
        if "event" in fields:
            result.append((fields["event"], json.loads(fields["data"])))
    return result


def test_scoped_stream_order_and_persistence(cfg: Settings) -> None:
    with TestClient(create_app(cfg, Index(cfg, Encoder(), Ranker()))) as client:
        upload(client)
        stream = events(client)
        assert [data.get("stage", name) for name, data in stream] == [
            "retrieving", "reranking", "generating", "token", "verifying", "done"
        ]
        final = stream[-1][1]
        assert final["answer"] == stream[3][1]["text"]
        assert final["citation_valid"] and not final["abstained"]
        assert final["citations"][0]["doc_id"] == "alpha"
        assert final["timings_ms"] == final["timings"]
        cid = final["conversation_id"]
        again = events(client, conversation_id=cid, mode="bm25")
        assert [data.get("stage", name) for name, data in again] == [
            "rewriting", "retrieving", "generating", "token", "verifying", "done"
        ]
        messages = client.get("/conversations/" + cid).json()["messages"]
        assert len(messages) == 4
        assert messages[1]["content"] == final["answer"]
        assert messages[1]["citations"] == final["citations"]
        assert events(client, doc_ids=[], conversation_id=None)[-1][1]["abstained"]
        assert len(client.get("/conversations").json()) == 1
        assert events(client, conversation_id="missing")[0][0] == "error"


def packet(fragment: str) -> bytes:
    data = json.dumps({"choices": [{"delta": {"content": fragment}}]})
    return f"data: {data}\r\n\r\n".encode()


def mock_provider(
    cfg: Settings, monkeypatch: pytest.MonkeyPatch, stream: httpx.AsyncByteStream,
) -> None:
    from pydantic import SecretStr

    cfg.openai_model = "test"
    cfg.openai_api_key = SecretStr("fake")
    cfg.openai_base_url = "https://mock.invalid/v1/"

    def respond(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://mock.invalid/v1/chat/completions"
        assert json.loads(request.content)["stream"] is True
        return httpx.Response(200, stream=stream)

    monkeypatch.setattr(
        httpx, "AsyncClient", partial(httpx.AsyncClient, transport=httpx.MockTransport(respond)),
    )


@pytest.mark.parametrize("truncated", [False, True])
def test_invalid_draft_never_saved(
    cfg: Settings, monkeypatch: pytest.MonkeyPatch, truncated: bool,
) -> None:
    class InvalidStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield packet("<thi")
            yield packet('nk>secret</think>{"answer":"Invented ')
            yield packet('claim [7].","citations":[]}')
            if not truncated:
                yield b"data: [DONE]\n\n"

    mock_provider(cfg, monkeypatch, InvalidStream())
    with TestClient(create_app(cfg, Index(cfg, Encoder(), Ranker()))) as client:
        upload(client)
        stream = events(client)
        assert [d["text"] for kind, d in stream if kind == "token"] == ["Invented ", "claim [7]."]
        kind, final = stream[-1]
        if truncated:
            assert kind == "error" and final["message"]
            assert client.get("/conversations").json() == []
        else:
            assert kind == "done" and final["abstained"] and "invalid_citation" in final["warnings"]
            history = client.get("/conversations/" + final["conversation_id"]).json()
            assert "Invented" not in json.dumps(history)
            assert history["messages"][1]["content"] == final["answer"]


def test_token_arrives_before_provider_finishes(cfg: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    async def check() -> None:
        resume = asyncio.Event()

        class PausedStream(httpx.AsyncByteStream):
            async def __aiter__(self) -> AsyncIterator[bytes]:
                yield packet('{"answer":"The audit ')
                await resume.wait()
                yield packet('policy lasts ten days [1].","citations":[{"n":1,"doc_id":"alpha",'
                             '"page_start":1,"page_end":1,"quote":"The audit policy lasts ten days."}]}')
                yield b"data: [DONE]\n\n"

        mock_provider(cfg, monkeypatch, PausedStream())
        chunk = DocumentChunk(chunk_id="one", doc_id="alpha", section="Test", title="Audit",
                              text=PASSAGE, page_start=1, page_end=1)
        async with asyncio.timeout(5):
            stream = query_events(lambda: generate(
                QUESTION, [(chunk, None)], ProviderClient(cfg), cfg,
            ))
            assert await anext(stream) == ("stage", {"stage": "generating"})
            assert await anext(stream) == ("token", {"text": "The audit "})
            resume.set()
            rest = [event async for event in stream]
            assert rest[-2] == ("stage", {"stage": "verifying"})
            assert rest[-1][0] == "done" and rest[-1][1]["citation_valid"]

    asyncio.run(check())


def test_stop_cancels_provider_before_finalization(
    cfg: Settings, monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check() -> None:
        cancelled = asyncio.Event()

        class Unfinished(httpx.AsyncByteStream):
            async def __aiter__(self) -> AsyncIterator[bytes]:
                try:
                    yield packet('{"answer":"Unverified')
                    await asyncio.Event().wait()
                finally:
                    cancelled.set()

        mock_provider(cfg, monkeypatch, Unfinished())
        chunk = DocumentChunk(chunk_id="one", doc_id="alpha", section="Test", title="Audit",
                              text=PASSAGE, page_start=1, page_end=1)
        async with asyncio.timeout(5):
            stream = query_events(lambda: generate(
                QUESTION, [(chunk, None)], ProviderClient(cfg), cfg,
            ))
            assert (await anext(stream))[0] == "stage"
            assert (await anext(stream))[0] == "token"
            await stream.aclose()
            await cancelled.wait()

    asyncio.run(check())


def test_summary_and_greeting_skip_unneeded_stages(cfg: Settings) -> None:
    with TestClient(create_app(cfg, Index(cfg, Encoder()))) as client:
        upload(client)
        summary = events(client, question="Summarize the document", conversation_id=None)
        assert [data.get("stage", name) for name, data in summary] == [
            "retrieving", "generating", "token", "verifying", "done"
        ]
        assert summary[-1][1]["citation_valid"]
        greeting = events(client, question="Hi", conversation_id=None)
        assert len(greeting) == 1 and greeting[0][0] == "done" and greeting[0][1]["greeting"]
        assert client.get("/conversations").json() == []
