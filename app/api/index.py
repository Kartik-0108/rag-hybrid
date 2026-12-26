from hashlib import sha256
from pathlib import Path
from typing import TypedDict
from tempfile import TemporaryDirectory
from threading import Lock

from fastapi import UploadFile
from qdrant_client import QdrantClient

from app.config import Settings
from app.ingestion.ingest import chunks_for_uploads, ingest, read_chunks, stage_chunks
from app.ingestion.uploads import publish_files, staged_removal, staged_uploads, validate_doc_id
from app.ingestion.schemas import DocumentChunk
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.dense import connect, remove_document
from app.retrieval.hybrid import RerankedRetriever, Reranker
from app.retrieval.interfaces import Embedder
from app.retrieval.pipeline import Mode, RetrievalPipeline, live_collection


class DocumentInfo(TypedDict):
    doc_id: str
    title: str
    chunk_count: int


class Index:
    """Serialize local Qdrant access and publish only complete corpus snapshots."""

    def __init__(
        self, config: Settings, embedder: Embedder | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self.config = config
        self.embedder = embedder
        self.reranker = reranker
        self.client: QdrantClient | None = None
        self.pipeline: RetrievalPipeline | None = None
        self.lock = Lock()

    def close(self) -> None:
        if self.client is not None:
            self.client.close()
            self.client = None
            self.pipeline = None

    def _build(self, path: Path) -> tuple[RetrievalPipeline, int]:
        chunks = read_chunks(path)
        if self.embedder is None:
            from app.retrieval.embedding import FastEmbedder

            self.embedder = FastEmbedder(self.config)
        if self.client is None:
            self.client = connect(self.config)
        pipeline = RetrievalPipeline(
            self.config, chunks, sha256(path.read_bytes()).hexdigest(),
            self.client, self.embedder, self.reranker, live=True,
        )
        return pipeline, len(chunks)

    def _has_chunks(self) -> bool:
        path = self.config.chunks_path
        return path.is_file() and path.stat().st_size > 0

    def delete_document(self, doc_id: str) -> int:
        validate_doc_id(doc_id)
        output = self.config.chunks_path
        with self.lock:
            if not self._has_chunks():
                return 0
            current = self.pipeline
            chunks = list(current.bm25.chunks.values()) if current else read_chunks(output)
            remaining = [chunk for chunk in chunks if chunk.doc_id != doc_id]
            removed = len(chunks) - len(remaining)
            if not removed:
                return 0
            bm25 = BM25Retriever(remaining) if remaining and current else None
            if self.client is None:
                self.client = connect(self.config)
            with TemporaryDirectory(dir=output.parent) as work:
                pending = Path(work) / "chunks.jsonl"
                stage_chunks(output, pending, [], {doc_id})
                with staged_removal(self.config.raw_dir, doc_id), remove_document(
                    self.client, live_collection(self.config), doc_id
                ):
                    pending.replace(output)
                    if current and bm25:
                        current.publish(bm25)
                    else:
                        self.pipeline = None
            return removed

    def documents(self) -> list[DocumentInfo]:
        with self.lock:
            if self.pipeline is not None:
                chunks = self.pipeline.bm25.chunks.values()
            elif self._has_chunks():
                chunks = read_chunks(self.config.chunks_path)
            else:
                return []
            docs: dict[str, DocumentInfo] = {}
            for chunk in chunks:
                if chunk.doc_id not in docs:
                    docs[chunk.doc_id] = DocumentInfo(
                        doc_id=chunk.doc_id, title=chunk.title, chunk_count=0
                    )
                docs[chunk.doc_id]["chunk_count"] += 1
            return sorted(docs.values(), key=lambda doc: doc["title"].casefold())

    def rebuild(self, files: list[UploadFile]) -> int:
        raw, output = self.config.raw_dir, self.config.chunks_path
        raw.mkdir(parents=True, exist_ok=True)
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as work:
            pending = Path(work) / "chunks.jsonl"
            if not files:
                ingest(raw, pending)
                with self.lock:
                    pipeline, count = self._build(pending)
                    pending.replace(output)
                    self.pipeline = pipeline
                    return count

            # The API serializes writers. Readers keep using this snapshot while
            # the upload is parsed, tokenized and embedded outside the search lock.
            with self.lock:
                if self.pipeline is None and self._has_chunks():
                    self.pipeline, _ = self._build(output)
                current = self.pipeline

            with staged_uploads(raw, files) as paths:
                if current is None:
                    # First upload also picks up any raw documents never indexed.
                    with self.lock, publish_files(raw, paths):
                        ingest(raw, pending)
                        pipeline, count = self._build(pending)
                        pending.replace(output)
                        self.pipeline = pipeline
                        return count

                incoming = chunks_for_uploads(paths)
                changed = {chunk.doc_id for chunk in incoming}
                old = [c for c in current.bm25.chunks.values() if c.doc_id in changed]
                stage_chunks(output, pending, incoming, {c.doc_id for c in old})
                bm25 = current.bm25.updated(incoming)
                points = list(current.dense.prepare(incoming))
                with self.lock, current.dense.replace(
                    points, sorted(changed), [c.chunk_id for c in old]
                ), publish_files(raw, paths):
                    pending.replace(output)
                    current.publish(bm25)
                return len(bm25.chunks)

    def search(
        self, question: str, top_k: int, mode: Mode, doc_ids: list[str] | None = None
    ) -> list[tuple[DocumentChunk, float | None]]:
        with self.lock:
            if self.pipeline is None:
                if not self._has_chunks():
                    return []
                self.pipeline, _ = self._build(self.config.chunks_path)
            retrieve = self.pipeline.retriever(mode)
            if isinstance(retrieve, RerankedRetriever):
                self.reranker = retrieve.reranker
                return [(chunk, score) for chunk, score in retrieve.scored(question, top_k, doc_ids)]
            return [(chunk, None) for chunk in retrieve(question, top_k, doc_ids=doc_ids)]

