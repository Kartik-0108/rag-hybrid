import re
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

from fastapi import UploadFile
from qdrant_client import QdrantClient

from app.config import Settings
from app.ingestion.ingest import ingest, read_chunks
from app.ingestion.schemas import DocumentChunk
from app.retrieval.dense import connect
from app.retrieval.hybrid import RerankedRetriever, Reranker
from app.retrieval.interfaces import Embedder
from app.retrieval.pipeline import Mode, RetrievalPipeline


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
            self.client, self.embedder, self.reranker,
        )
        return pipeline, len(chunks)

    def rebuild(self, files: list[UploadFile]) -> int:
        with self.lock:
            raw, output = self.config.raw_dir, self.config.chunks_path
            raw.mkdir(parents=True, exist_ok=True)
            output.parent.mkdir(parents=True, exist_ok=True)
            created: list[Path] = []
            remaining = 25 * 1024 * 1024
            try:
                for upload in files:
                    name = upload.filename or ""
                    if not re.fullmatch(r"[\w -][\w .-]{0,180}\.(pdf|md|markdown)", name, re.I):
                        raise ValueError("Invalid upload name")
                    dest = raw / name
                    with dest.open("xb") as stream:
                        created.append(dest)
                        while block := upload.file.read(1024 * 1024):
                            remaining -= len(block)
                            if remaining < 0:
                                raise ValueError("Upload too large")
                            stream.write(block)
                with TemporaryDirectory(dir=output.parent) as work:
                    pending = Path(work) / "chunks.jsonl"
                    ingest(raw, pending)
                    pipeline, count = self._build(pending)
                    pending.replace(output)
                    self.pipeline = pipeline
                    created.clear()
                    return count
            finally:
                for path in created:
                    path.unlink(missing_ok=True)

    def search(
        self, question: str, top_k: int, mode: Mode
    ) -> list[tuple[DocumentChunk, float | None]]:
        with self.lock:
            if self.pipeline is None:
                if not self.config.chunks_path.exists():
                    return []
                self.pipeline, _ = self._build(self.config.chunks_path)
            retrieve = self.pipeline.retriever(mode)
            if isinstance(retrieve, RerankedRetriever):
                self.reranker = retrieve.reranker
                return [(chunk, score) for chunk, score in retrieve.scored(question, top_k)]
            return [(chunk, None) for chunk in retrieve(question, top_k)]

