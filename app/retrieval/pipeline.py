from collections.abc import Sequence
from hashlib import sha256
from typing import Literal

from qdrant_client import QdrantClient

from app.config import Settings
from app.ingestion.schemas import DocumentChunk
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.dense import QdrantDenseRetriever
from app.retrieval.hybrid import HybridRRFRetriever, RerankedRetriever, Reranker
from app.retrieval.interfaces import BaseRetriever, Embedder
from app.retrieval.reranker import CrossEncoderReranker

Mode = Literal["bm25", "dense", "hybrid", "hybrid_rerank"]


class RetrievalPipeline:
    """One corpus snapshot shared by all retrieval modes."""

    def __init__(
        self, config: Settings, chunks: Sequence[DocumentChunk], digest: str,
        client: QdrantClient, embedder: Embedder, reranker: Reranker | None = None,
        *, reuse_index: bool = False,
    ) -> None:
        self.config = config
        self.bm25 = BM25Retriever(chunks)
        # Keep collection paths short on Windows. Reports retain the full corpus hash.
        snapshot = sha256(f"{config.embedding_model}:{digest}".encode()).hexdigest()[:24]
        self.dense = QdrantDenseRetriever(client, embedder, f"rag_{snapshot}")
        # The collection name already binds the embedding model and corpus hash.
        if not (
            reuse_index and client.collection_exists(self.dense.collection)
            and client.count(self.dense.collection, exact=True).count == len(chunks)
        ):
            self.dense.index(chunks)
        self.hybrid = HybridRRFRetriever(
            self.bm25, self.dense, k=config.rrf_k,
            bm25_top_k=config.bm25_top_k, dense_top_k=config.dense_top_k,
        )
        self.reranker = reranker

    def retriever(self, mode: Mode) -> BaseRetriever:
        if mode == "bm25":
            return self.bm25
        if mode == "dense":
            return self.dense
        if mode == "hybrid":
            return self.hybrid
        if mode != "hybrid_rerank":
            raise ValueError("Unknown retrieval mode")
        if self.reranker is None:
            self.reranker = CrossEncoderReranker(self.config)
        return RerankedRetriever(self.hybrid, self.reranker, self.config.rerank_pool)



