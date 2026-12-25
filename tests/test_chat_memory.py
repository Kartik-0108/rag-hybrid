import asyncio
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api.index import Index
from app.api.main import create_app
from app.config import Settings
from app.generation import query_rewriter
from app.generation.excerpts import LocalExcerpt
from app.ingestion.schemas import DocumentChunk
from app.retrieval.pipeline import Mode
from app.storage.chat_store import ChatStore, TimedAnswer


@pytest.fixture
def cfg(tmp_path: Path) -> Settings:
    return Settings(
        chats_db_path=tmp_path / "nested" / "chats.db",
        openai_api_key=None, anthropic_api_key=None, chunks_path=tmp_path / "chunks.jsonl",
    )


class Search(Index):
    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self.calls: list[tuple[str, list[str] | None]] = []

    def search(
        self, question: str, top_k: int, mode: Mode, doc_ids: list[str] | None = None,
    ) -> list[tuple[DocumentChunk, float | None]]:
        self.calls.append((question, doc_ids))
        if "AWS Lambda" not in question:
            return []
        text = ("AWS Lambda is billed by request and duration." if "billed" in question
                else "AWS Lambda runs functions on demand.")
        return [(DocumentChunk(
            chunk_id="guide-1", doc_id="guide", title="Guide", section="Compute",
            page_start=1, page_end=1, text=text,
        ), None)]


class Provider:
    def __init__(self, behavior: str = "ok") -> None:
        self.behavior = behavior
        self.rewrites: list[str] = []
        self.answers: list[str] = []

    async def complete(self, system: str, prompt: str) -> str:
        if prompt.startswith("Question: "):
            self.answers.append(prompt)
            return await LocalExcerpt("AWS Lambda").complete(system, prompt)
        self.rewrites.append(prompt)
        if self.behavior == "error":
            raise RuntimeError("unavailable")
        if self.behavior == "timeout":
            await asyncio.sleep(1)
        if self.behavior == "invalid":
            return '{"answer":"do not trust this"}'
        return '{"query":"How is AWS Lambda billed?"}'


def test_chat_store_crud_and_cascade(cfg: Settings) -> None:
    store = ChatStore(cfg.chats_db_path)
    response = TimedAnswer(answer="No evidence", citations=[], warnings=["empty_context"],
                           abstained=True, timings={"total_ms": 1.2})
    first = store.save_turn(None, "First\n  question", ["a"], response)
    other = store.save_turn(None, "Another " * 20, None, response)
    assert [c.id for c in store.list_recent()] == [other, first]
    store.save_turn(first, "Follow-up", ["b"], response, "Follow-up about first")
    reopened = ChatStore(cfg.chats_db_path)
    items = reopened.list_recent()
    assert [c.id for c in items] == [first, other]
    assert items[0].title == "First question" and len(items[1].title) <= 64
    chat = reopened.get(first)
    assert chat and chat.doc_ids == ["b"]
    assert [m.role for m in chat.messages] == ["user", "assistant"] * 2
    assert chat.messages[2].rewritten_query == "Follow-up about first"
    assert chat.messages[3].abstained and chat.messages[3].warnings == ["empty_context"]
    assert chat.messages[3].timings == {"total_ms": 1.2}
    assert reopened.delete(first) and not reopened.delete(first)
    assert reopened.get(first) is None
    with closing(sqlite3.connect(cfg.chats_db_path)) as db:
        assert db.execute("SELECT DISTINCT conversation_id FROM messages").fetchall() == [(other,)]
    with pytest.raises(KeyError):
        store.save_turn(first, "Late result", None, response)


def test_stateless_does_not_open_database(cfg: Settings) -> None:
    provider = Provider()
    with TestClient(create_app(cfg, Search(cfg), provider)) as client:
        for extra in ({}, {"conversation_id": None}):
            result = client.post("/query", json={"question": "What is AWS Lambda?", **extra}).json()
            assert result["citation_valid"] and not result["abstained"]
            assert "conversation_id" not in result and "rewritten_query" not in result
    assert not provider.rewrites
    assert not cfg.chats_db_path.exists()


def test_empty_scope_is_never_broadened_and_errors_do_not_save_turns(cfg: Settings) -> None:
    index = Search(cfg)
    with TestClient(create_app(cfg, index)) as client:
        first = client.post("/query", json={
            "conversation_id": "new", "question": "Hi", "doc_ids": [],
        }).json()
        cid = first["conversation_id"]
        invalid = client.post("/query", json={
            "conversation_id": cid, "question": "Summarize the document", "doc_ids": ["missing"],
        })
        assert invalid.status_code == 404
        chat = client.get("/conversations/" + cid).json()
        assert len(chat["messages"]) == 2 and chat["doc_ids"] == []
        client.post("/query", json={"conversation_id": cid, "question": "How is it billed?"})
        assert index.calls == [("How is it billed?", [])]


@pytest.mark.parametrize("offline", [True, False])
def test_follow_up_survives_restart_and_preserves_scope(cfg: Settings, offline: bool) -> None:
    index = Search(cfg)
    provider = None if offline else Provider()
    with TestClient(create_app(cfg, index, provider)) as client:
        first = client.post("/query", json={
            "conversation_id": "new", "question": "What is AWS Lambda?", "doc_ids": ["guide"],
            "allow_excerpt": True,
        }).json()
        assert first["rewritten_query"] is None and first["citation_valid"]
        assert provider is None or (not provider.rewrites and len(provider.answers) == 1)
        cid = first["conversation_id"]
    path = "/conversations/" + cid
    with TestClient(create_app(cfg, index, provider)) as client:
        second = client.post("/query", json={
            "conversation_id": cid, "question": "How is it billed?", "allow_excerpt": True,
        }).json()
        assert second["conversation_id"] == cid and second["citation_valid"]
        assert second["answer_relevant"] and "billed" in second["answer"]
        assert second["rewritten_query"] == "How is AWS Lambda billed?"
        assert index.calls[-1] == ("How is AWS Lambda billed?", ["guide"])
        if provider:
            assert len(provider.rewrites) == 1
            assert provider.answers[-1].startswith('Question: "How is it billed?"\nSources:')
        assert client.get("/conversations").json()[0]["id"] == cid
        history = client.get(path).json()
        assert history["doc_ids"] == ["guide"]
        messages = history["messages"]
        assert len(messages) == 4 and messages[2]["content"] == "How is it billed?"
        assert messages[2]["rewritten_query"] == second["rewritten_query"]
        assert messages[3]["citations"] == second["citations"]
        assert messages[3]["metadata"]["citation_valid"]
        assert messages[3]["timings"] == second["timings"]
        client.post("/query", json={"conversation_id": cid, "question": "hi", "doc_ids": None})
        assert client.get(path).json()["doc_ids"] is None
        assert client.delete(path).status_code == 200
        assert client.get(path).status_code == client.delete(path).status_code == 404
        assert client.post("/query", json={"conversation_id": cid, "question": "hi"}).status_code == 404
        assert client.get("/conversations").json() == []


@pytest.mark.parametrize("failure", ["error", "timeout", "invalid"])
def test_rewrite_failure_uses_original_query(
    cfg: Settings, failure: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(query_rewriter, "REWRITE_TIMEOUT", 0.01)
    index = Search(cfg)
    provider = Provider(failure)
    with TestClient(create_app(cfg, index, provider)) as client:
        first = client.post("/query", json={"conversation_id": "new", "question": "What is AWS Lambda?"})
        second = client.post("/query", json={
            "conversation_id": first.json()["conversation_id"], "question": "How is it billed?",
        }).json()
        assert second["rewritten_query"] is None and second["abstained"]
        assert len(provider.rewrites) == 1 and index.calls[-1][0] == "How is it billed?"


def test_rewriter_receives_only_last_three_turns(cfg: Settings) -> None:
    provider = Provider()
    with TestClient(create_app(cfg, Search(cfg), provider)) as client:
        cid = "new"
        for i in range(5):
            result = client.post("/query", json={"conversation_id": cid, "question": f"Turn {i}"})
            cid = result.json()["conversation_id"]
        assert len(provider.rewrites) == 4
        prompt = json.loads(provider.rewrites[-1])
        assert prompt["question"] == "Turn 4"
        assert len(prompt["history"]) == 6
        assert [m["content"] for m in prompt["history"][::2]] == ["Turn 1", "Turn 2", "Turn 3"]
        assert len(client.get("/conversations/" + cid).json()["messages"]) == 10
