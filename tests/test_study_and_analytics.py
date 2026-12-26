import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api.index import DocumentInfo, Index
from app.api.main import create_app
from app.config import Settings
from app.ingestion.schemas import DocumentChunk
from app.progress import stage
from app.retrieval.pipeline import Mode

PASSAGES = {
    "guide": "Audit logs are stored for ninety days. Audit exports are encrypted every night. "
             "Audit administrators review access weekly. Audit archives require two approvals.",
    "other": "Audit reports are available for seven years.",
}


class Evidence(Index):
    def __init__(self, cfg: Settings) -> None:
        super().__init__(cfg)
        self.calls: list[tuple[str, Mode, list[str] | None]] = []

    def documents(self) -> list[DocumentInfo]:
        return [DocumentInfo(doc_id=k, title=k, chunk_count=1) for k in PASSAGES]

    def search(
        self, question: str, top_k: int, mode: Mode, doc_ids: list[str] | None = None,
    ) -> list[tuple[DocumentChunk, float | None]]:
        self.calls.append((question, mode, doc_ids))
        return [(DocumentChunk(
            chunk_id=key + "-1", doc_id=key, title=key, section="Retention",
            page_start=3, page_end=3, text=text,
        ), 1.0) for key, text in PASSAGES.items() if doc_ids is None or key in doc_ids]


@pytest.fixture
def cfg(tmp_path: Path) -> Settings:
    return Settings(
        chats_db_path=tmp_path / "chats.db", eval_reports_dir=tmp_path / "reports",
        openai_api_key=None, anthropic_api_key=None,
    )


@pytest.mark.parametrize("mode", ["summary", "notes", "quiz", "flashcards"])
def test_offline_study(cfg: Settings, mode: str) -> None:
    index = Evidence(cfg)
    with TestClient(create_app(cfg, index)) as client:
        body = {"mode": mode, "topic": "audit", "doc_ids": ["guide"], "count": 3}
        response = client.post("/study/generate", json=body)
        assert response.status_code == 200
        result = response.json()
        assert index.calls == [("audit", "hybrid_rerank", ["guide"])]
        assert result["local_excerpt"] and result["citation_valid"] and not result["abstained"]
        assert client.post("/study/generate", json=body).json() == result
        assert "seven years" not in response.text
        references = {ref["n"]: ref["quote"] for ref in result["citations"]}
        assert references
        for ref in result["citations"]:
            assert ref["doc_id"] == "guide" and ref["chunk_id"] == "guide-1"
            assert ref["page_start"] == 3 and ref["quote"] in PASSAGES["guide"]
        if mode in ("notes", "summary"):
            assert all(f"[{n}]" in result["content"] for n in references)
        else:
            assert len(result[mode]) == 3
            for item in result[mode]:
                quote = references[item["citation_ids"][0]]
                if mode == "quiz":
                    assert len(set(item["options"])) == 4
                    assert item["options"][item["answer_index"]] in quote
                    assert item["explanation"] == quote
                else:
                    assert item["back"] in quote and "____" in item["front"]
        assert client.get("/analytics/summary").json()["total_queries"] == 0


def test_limits_and_insufficient_study_evidence(cfg: Settings) -> None:
    with TestClient(create_app(cfg, Evidence(cfg))) as client:
        for extra in ({"doc_ids": []}, {"doc_ids": ["missing"]}, {"topic": "turboprops"}):
            result = client.post("/study/generate", json={"mode": "notes", **extra}).json()
            assert result["abstained"] and not result["citation_valid"] and not result["citations"]
        assert client.post("/study/generate", json={"mode": "fiction"}).status_code == 422
        for count, length in ((-1, 1), (99, 5)):
            result = client.post("/study/generate", json={"mode": "quiz", "count": count}).json()
            assert len(result["quiz"]) == length


def test_study_provider_sees_only_scoped_evidence(cfg: Settings) -> None:
    class Provider:
        async def complete(self, system: str, prompt: str) -> str:
            assert "seven years" not in prompt
            return json.dumps({"points": [
                {"source": 1, "claim": "Audit logs are stored for ninety days."},
                {"source": 2, "claim": "Audit exports are encrypted every 123 days."},
                {"source": 200, "claim": "Unrelated text."},
            ]})

    with TestClient(create_app(cfg, Evidence(cfg), Provider())) as client:
        result = client.post("/study/generate", json={"mode": "notes", "doc_ids": ["guide"]}).json()
        assert not result["local_excerpt"] and result["citation_valid"]
        assert len(result["citations"]) == 1 and "123" not in result["content"]


def test_feedback_updates_only_the_saved_assistant_message(cfg: Settings) -> None:
    with TestClient(create_app(cfg, Evidence(cfg))) as client:
        result = client.post("/query", json={"question": "hi", "conversation_id": "new"}).json()
        chat = "/conversations/" + result["conversation_id"]
        user, assistant = client.get(chat).json()["messages"]
        assert result["message_id"] == assistant["id"]
        path = f"/messages/{assistant['id']}/feedback"
        assert client.post(path, json={"rating": "maybe"}).status_code == 422
        assert client.post(f"/messages/{user['id']}/feedback", json={"rating": "up"}).status_code == 404
        assert client.post(path, json={"rating": "down", "conversation_id": "wrong"}).status_code == 404
        for rating in ("up", "down"):
            assert client.post(path, json={"rating": rating, "comment": "Test"}).status_code == 200
            summary = client.get("/analytics/summary").json()
            assert (summary["feedback_up"], summary["feedback_down"]) == (int(rating == "up"), int(rating == "down"))
        saved = client.get(chat).json()["messages"][1]
        assert saved["feedback"]["rating"] == "down"
        with closing(sqlite3.connect(cfg.chats_db_path)) as db:
            assert db.execute("SELECT rating,comment FROM message_feedback").fetchall() == [("down", "Test")]
        assert client.delete(chat).status_code == 200
        summary = client.get("/analytics/summary").json()
        assert summary["feedback_down"] == 0 and summary["total_queries"] == 1


def test_analytics_counts_sync_and_stream_once_across_restarts(cfg: Settings) -> None:
    with TestClient(create_app(cfg, Evidence(cfg))) as client:
        first = client.post("/query", json={"question": "hi", "mode": "dense"}).json()
        assert "message_id" not in first
    with TestClient(create_app(cfg, Evidence(cfg))) as client:
        body = {"question": "What is the retention policy?", "mode": "bm25",
                "conversation_id": "new", "doc_ids": []}
        response = client.post("/query/stream", json=body)
        second = json.loads([s[6:] for s in response.text.splitlines() if s.startswith("data: ")][-1])
        assert second["message_id"] and second["abstained"]
        assert client.post("/query", json={"question": ""}).status_code == 422
        stats = client.get("/analytics/summary").json()
        a, b = sorted([r["timings"]["total_ms"] for r in (first, second)])
        assert stats["total_queries"] == 2 and stats["abstention_rate"] == 0.5
        assert stats["mode_breakdown"] == {"dense": 1, "bm25": 1}
        assert stats["p50_ms"] == pytest.approx((a + b) / 2)
        assert stats["p95_ms"] == pytest.approx(a + .95 * (b - a))
        assert stats["benchmarks"] == []
        with closing(sqlite3.connect(cfg.chats_db_path)) as db:
            assert db.execute("SELECT COUNT(*) FROM query_metrics").fetchone() == (2,)
    with TestClient(create_app(cfg, Evidence(cfg))) as client:
        assert client.get("/analytics/summary").json() == stats


def test_benchmarks_select_latest_valid_report(cfg: Settings) -> None:
    cfg.eval_reports_dir.mkdir()
    for mode in ("hybrid_rerank", "bm25", "hybrid", "dense"):
        for version, score in enumerate([.5, .8]):
            metrics = {"recall@5": score, "recall@10": 1, "mrr@10": .4}
            path = cfg.eval_reports_dir / f"{mode}-{version}Z.json"
            path.write_text(json.dumps({"retriever": mode, "page": metrics, "quote": metrics,
                                        "misses": [{"question": "private"}]}), encoding="utf-8")
    (cfg.eval_reports_dir / "dense-2Z.json").write_text("{", encoding="utf-8")
    with TestClient(create_app(cfg, Evidence(cfg))) as client:
        result = client.get("/analytics/summary").json()
        assert result["total_queries"] == 0 and result["p95_ms"] == 0
        assert len(result["benchmarks"]) == 4 and "private" not in json.dumps(result)
        assert all(row["page"]["recall@5"] == .8 for row in result["benchmarks"])


def test_practice_prefers_topic_to_page_furniture(cfg: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    text = ("RFC 9111 HTTP Caching Abstract The Hypertext Transfer Protocol (HTTP) is stateless. "
            "HTTP caching can reduce response latency.")
    # The test index uses the document key as the extracted PDF title.
    title = "RFC 9111: HTTP Caching"
    monkeypatch.setitem(PASSAGES, title, text)
    with TestClient(create_app(cfg, Evidence(cfg))) as client:
        result = client.post("/study/generate", json={
            "mode": "flashcards", "topic": "HTTP caching", "doc_ids": [title],
        }).json()
        assert result["citations"][0]["quote"] == "HTTP caching can reduce response latency."
        assert all(card["back"] != "9111" for card in result["flashcards"])


def test_study_rejects_changed_claim_and_uses_verified_fallback(cfg: Settings) -> None:
    class Provider:
        async def complete(self, system: str, prompt: str) -> str:
            return json.dumps({"points": [{"source": 1, "claim": "Audit logs are never stored."}]})

    with TestClient(create_app(cfg, Evidence(cfg), Provider())) as client:
        result = client.post("/study/generate", json={"mode": "summary", "doc_ids": ["guide"]}).json()
        assert result["local_excerpt"] and result["warnings"] == ["local_excerpt_fallback"]
        assert "never" not in result["content"] and result["citation_valid"]


def test_metric_records_scoped_query_stages(cfg: Settings) -> None:
    class StagedEvidence(Evidence):
        def search(
            self, question: str, top_k: int, mode: Mode, doc_ids: list[str] | None = None,
        ) -> list[tuple[DocumentChunk, float | None]]:
            stage("reranking")
            return super().search(question, top_k, mode, doc_ids)

    with TestClient(create_app(cfg, StagedEvidence(cfg))) as client:
        response = client.post("/query", json={
            "question": "How are audit logs stored?", "allow_excerpt": True, "doc_ids": ["guide"],
        }).json()
        assert response["citation_valid"]
        assert client.get("/analytics/summary").json()["total_queries"] == 1
        with closing(sqlite3.connect(cfg.chats_db_path)) as db:
            times = db.execute("SELECT retrieval_ms,rerank_ms,generation_ms,citation_count,"
                               "doc_scope_count FROM query_metrics").fetchone()
        assert all(t > 0 for t in times[:3])
        assert times[3:] == (len(response["citations"]), 1)


def test_study_and_analytics_assets(cfg: Settings) -> None:
    with TestClient(create_app(cfg, Evidence(cfg))) as client:
        html = client.get("/").text
        for name in ("studio.js", "analytics.js", "workspace.css"):
            assert f"/static/{name}" in html
            assert client.get(f"/static/{name}").status_code == 200
        assert 'data-view="study"' in html and 'data-view="analytics"' in html
