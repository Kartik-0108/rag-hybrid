from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from threading import Event

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from app.api.index import Index
from app.api.main import create_app
from app.config import Settings
from app.ingestion.chunker import chunk_sections
from app.ingestion.ingest import ingest, read_chunks
from app.ingestion.loader import Section
from app.ingestion.schemas import DocumentChunk
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.dense import QdrantDenseRetriever
from app.retrieval.hybrid import HybridRRFRetriever, RerankedRetriever
from app.retrieval.pipeline import RetrievalPipeline
from app.retrieval.reranker import CrossEncoderReranker


class RecordingEncoder:
    def __init__(self) -> None:
        self.embedded: list[str] = []
        self.started, self.resume = Event(), Event()
        self.resume.set()

    def documents(self, texts: list[str]) -> list[list[float]]:
        self.embedded.extend(texts)
        self.started.set()
        assert self.resume.wait(10)
        return [self.query(text) for text in texts]

    def query(self, question: str) -> list[float]:
        return [1.0, 0.0] if "alpha" in question else [0.0, 1.0]


@pytest.fixture
def cfg(tmp_path: Path) -> Settings:
    return Settings(raw_dir=tmp_path / "raw", chunks_path=tmp_path / "chunks.jsonl",
                    qdrant_url=None, qdrant_path=tmp_path / "vectors")


def test_scoped_ranking_before_leg_limits() -> None:
    chunks = list(chunk_sections([
        Section(name, name, "intro", 1, f"{name} audit policy")
        for name in ("alpha", "beta", "gamma")
    ]))
    bm25 = BM25Retriever(chunks)
    db = QdrantClient(":memory:")
    try:
        dense = QdrantDenseRetriever(db, RecordingEncoder(), "test")
        dense.index(chunks)
        hybrid = HybridRRFRetriever(bm25, dense, bm25_top_k=1, dense_top_k=1)
        for retrieve in (bm25, dense, hybrid):
            assert retrieve("alpha audit", 1, doc_ids=["beta"]) == [chunks[1]]
            assert retrieve("audit", 3, doc_ids=[]) == []
            assert retrieve("audit", 3, doc_ids=["missing"]) == []
            assert {c.doc_id for c in retrieve("audit", 3, doc_ids=["beta", "gamma"])} <= {
                "beta", "gamma"
            }
        assert len(dense("audit", 5)) == 3
        assert len(bm25("audit", 5)) == 3

        class Model:
            def rerank(self, question: str, texts: Sequence[str]) -> list[float]:
                assert texts == [chunks[1].text]
                return [1.0]

        ranker = CrossEncoderReranker.__new__(CrossEncoderReranker)
        ranker.model = Model()
        assert ranker.rank("audit", chunks, doc_ids=["beta"]) == [(chunks[1], 1.0)]
        reranked = RerankedRetriever(hybrid, ranker, pool=3)
        assert reranked("audit", 1, doc_ids=["beta"]) == [chunks[1]]
    finally:
        db.close()


def test_incremental_upload_replacement_and_restart(cfg: Settings) -> None:
    encoder = RecordingEncoder()
    store = Index(cfg, encoder)
    first = {"file": ("alpha.md", "The alpha audit policy lasts ten days.")}
    second = {"file": ("beta.md", "The beta audit policy lasts five days.")}
    with TestClient(create_app(cfg, store)) as client:
        assert client.post("/upload", files=first).status_code == 200
        original = cfg.chunks_path.read_bytes()
        assert encoder.embedded == [first["file"][1]]
        assert client.post("/upload", files=second).status_code == 200
        assert encoder.embedded == [first["file"][1], second["file"][1]]
        assert cfg.chunks_path.read_bytes().startswith(original)
        assert client.post("/upload", files=second).status_code == 409
        assert client.post("/upload", files={"file": ("beta.md", " ")}).status_code == 422
        assert (cfg.raw_dir / "beta.md").read_text() == second["file"][1]
        body = {"question": "What is the audit policy?", "mode": "bm25",
                "allow_excerpt": True, "doc_ids": ["beta"]}
        data = client.post("/query", json=body).json()
        assert [c["doc_id"] for c in data["citations"]] == ["beta"]
        assert client.post("/query", json={**body, "doc_ids": []}).json()["abstained"]
        summary = {**body, "question": "summarize the document"}
        assert client.post("/query", json=summary).json()["summary_title"] == "beta"
        assert client.post("/query", json={**summary, "summary_doc_id": "alpha"}).status_code == 404
        replacement = "The beta audit policy lasts seven days."
        assert client.post("/upload", files={"file": ("beta.md", replacement)}).status_code == 200
        assert encoder.embedded == [first["file"][1], second["file"][1], replacement]
        chunks = read_chunks(cfg.chunks_path)
        assert [c.text for c in chunks] == [first["file"][1], replacement]
        assert store.pipeline and store.client
        assert store.client.count(store.pipeline.dense.collection).count == 2
        assert store.pipeline.dense("audit", 2, ["beta"]) == [chunks[1]]
        assert store.pipeline.bm25("five", 2) == []
        assert store.pipeline.bm25.index.idf == BM25Retriever(chunks).index.idf
    encoder.embedded.clear()
    reopened = Index(cfg, encoder)
    with TestClient(create_app(cfg, reopened)):
        assert reopened.search("audit", 3, "hybrid", ["alpha"]) == [(chunks[0], None)]
        assert not encoder.embedded


def test_search_during_embedding(cfg: Settings) -> None:
    encoder = RecordingEncoder()
    with TestClient(create_app(cfg, Index(cfg, encoder))) as client, ThreadPoolExecutor() as pool:
        file = ("alpha.md", "The alpha audit policy applies.")
        assert client.post("/upload", files={"file": file}).status_code == 200
        encoder.resume.clear()
        encoder.started.clear()
        upload = pool.submit(client.post, "/upload", files={"file": ("beta.md", "New notes")})
        try:
            assert encoder.started.wait(5)
            response = client.post("/query", json={
                "question": "What is the audit policy?", "mode": "hybrid",
                "allow_excerpt": True, "doc_ids": ["alpha"],
            })
            assert response.json()["citations"][0]["doc_id"] == "alpha"
            assert not upload.done()
        finally:
            encoder.resume.set()
        assert upload.result().status_code == 200


def test_publish_failure_restores_original(cfg: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    store = Index(cfg, RecordingEncoder())
    with TestClient(create_app(cfg, store)) as client:
        first = ("alpha.md", "The alpha audit policy applies.")
        client.post("/upload", files={"file": first})
        original = read_chunks(cfg.chunks_path)
        replace = Path.replace

        def fail_jsonl(path: Path, target: Path) -> Path:
            if target == cfg.chunks_path:
                raise OSError("simulated failure")
            return replace(path, target)

        monkeypatch.setattr(Path, "replace", fail_jsonl)
        with pytest.raises(OSError, match="simulated failure"):
            client.post("/upload", files={"file": ("alpha.md", "Changed text")})
        assert (cfg.raw_dir / first[0]).read_text() == first[1]
        assert read_chunks(cfg.chunks_path) == original
        assert store.pipeline and store.pipeline.dense("audit", 3) == original
        assert store.pipeline.bm25("audit", 3) == original


def test_migrate_snapshot_and_upload_without_reembedding(cfg: Settings) -> None:
    cfg.raw_dir.mkdir()
    (cfg.raw_dir / "alpha.md").write_text("Original audit guide.", encoding="utf-8")
    ingest(cfg.raw_dir, cfg.chunks_path)
    digest = sha256(cfg.chunks_path.read_bytes()).hexdigest()
    original = read_chunks(cfg.chunks_path)
    db = QdrantClient(path=str(cfg.qdrant_path))
    try:
        legacy = RetrievalPipeline(cfg, original, digest, db, RecordingEncoder())
    finally:
        db.close()
    encoder = RecordingEncoder()
    store = Index(cfg, encoder)
    with TestClient(create_app(cfg, store)) as client:
        files = {"file": ("beta.md", "New audit guide.")}
        assert client.post("/upload", files=files).status_code == 200
        assert encoder.embedded == ["New audit guide."]
        assert store.client and store.client.count(legacy.dense.collection).count == 1
        assert store.search("audit", 1, "dense", ["alpha"]) == [(original[0], None)]
