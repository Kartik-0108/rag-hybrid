from collections.abc import Sequence
from typing import Protocol

from app.ingestion.schemas import DocumentChunk
from app.progress import stage
from app.retrieval.interfaces import BaseRetriever


class Reranker(Protocol):
    def rank(
        self, question: str, chunks: Sequence[DocumentChunk], doc_ids: list[str] | None = None
    ) -> list[tuple[DocumentChunk, float]]: ...


class HybridRRFRetriever:
    def __init__(
        self, bm25: BaseRetriever, dense: BaseRetriever, *,
        k: int = 60, bm25_top_k: int = 30, dense_top_k: int = 30,
    ) -> None:
        if min(k, bm25_top_k, dense_top_k) < 1:
            raise ValueError("RRF constant and candidate limits must be positive")
        self.legs = ((bm25, bm25_top_k), (dense, dense_top_k))
        self.k = k

    def __call__(
        self, question: str, top_k: int, doc_ids: list[str] | None = None
    ) -> list[DocumentChunk]:
        if top_k <= 0 or doc_ids == []:
            return []
        chunks: dict[str, DocumentChunk] = {}
        scores: dict[str, float] = {}
        for retrieve, limit in self.legs:
            seen: set[str] = set()
            hits = (retrieve(question, limit) if doc_ids is None
                    else retrieve(question, limit, doc_ids=doc_ids))
            for rank, chunk in enumerate(hits[:limit], 1):
                key = chunk.chunk_id
                if key in seen or (doc_ids is not None and chunk.doc_id not in doc_ids):
                    continue
                seen.add(key)
                chunks.setdefault(key, chunk)
                scores[key] = scores.get(key, 0.0) + 1 / (self.k + rank)
        # Stable ties follow first appearance, with BM25 visited first.
        return [chunks[key] for key in sorted(scores, key=scores.__getitem__, reverse=True)[:top_k]]


class RerankedRetriever:
    def __init__(self, hybrid: BaseRetriever, reranker: Reranker, pool: int) -> None:
        self.hybrid = hybrid
        self.reranker = reranker
        self.pool = pool

    def scored(
        self, question: str, top_k: int, doc_ids: list[str] | None = None
    ) -> list[tuple[DocumentChunk, float]]:
        if top_k <= 0 or doc_ids == []:
            return []
        limit = max(self.pool, top_k)
        if doc_ids is not None:
            candidates = self.hybrid(question, limit, doc_ids=doc_ids)
            candidates = [c for c in candidates if c.doc_id in doc_ids]
        else:
            candidates = self.hybrid(question, limit)
        if not candidates:
            return []
        stage("reranking")
        return self.reranker.rank(question, candidates)[:top_k]

    def __call__(
        self, question: str, top_k: int, doc_ids: list[str] | None = None
    ) -> list[DocumentChunk]:
        return [chunk for chunk, _ in self.scored(question, top_k, doc_ids)]

