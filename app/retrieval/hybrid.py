from collections.abc import Sequence
from typing import Protocol

from app.ingestion.schemas import DocumentChunk
from app.retrieval.interfaces import BaseRetriever


class Reranker(Protocol):
    def rank(
        self, question: str, chunks: Sequence[DocumentChunk]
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

    def __call__(self, question: str, top_k: int) -> list[DocumentChunk]:
        if top_k <= 0:
            return []
        chunks: dict[str, DocumentChunk] = {}
        scores: dict[str, float] = {}
        for retrieve, limit in self.legs:
            seen: set[str] = set()
            for rank, chunk in enumerate(retrieve(question, limit)[:limit], 1):
                key = chunk.chunk_id
                if key in seen:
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

    def scored(self, question: str, top_k: int) -> list[tuple[DocumentChunk, float]]:
        if top_k <= 0:
            return []
        candidates = self.hybrid(question, max(self.pool, top_k))
        return self.reranker.rank(question, candidates)[:top_k] if candidates else []

    def __call__(self, question: str, top_k: int) -> list[DocumentChunk]:
        return [chunk for chunk, _ in self.scored(question, top_k)]

