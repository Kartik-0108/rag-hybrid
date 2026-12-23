from collections.abc import Sequence
from itertools import batched

from qdrant_client import QdrantClient, models

from app.config import Settings
from app.ingestion.schemas import DocumentChunk
from app.retrieval.interfaces import BaseRetriever, Embedder


def connect(settings: Settings) -> QdrantClient:
    if settings.qdrant_url:
        return QdrantClient(url=str(settings.qdrant_url))
    return QdrantClient(path=str(settings.qdrant_path))


class QdrantDenseRetriever(BaseRetriever):
    def __init__(
        self, client: QdrantClient, embedder: Embedder, collection: str
    ) -> None:
        self.client = client
        self.embedder = embedder
        self.collection = collection

    def index(self, chunks: Sequence[DocumentChunk]) -> None:
        if not chunks:
            raise ValueError("Cannot index an empty corpus")
        for batch in batched(chunks, 64):
            vectors = self.embedder.documents([c.text for c in batch])
            if not self.client.collection_exists(self.collection):
                self.client.create_collection(
                    self.collection,
                    vectors_config=models.VectorParams(
                        size=len(vectors[0]), distance=models.Distance.COSINE
                    ),
                )
            points = [
                models.PointStruct(
                    id=chunk.chunk_id, vector=vector, payload=chunk.model_dump()
                )
                for chunk, vector in zip(batch, vectors, strict=True)
            ]
            self.client.upsert(self.collection, points=points, wait=True)

    def __call__(self, question: str, top_k: int) -> list[DocumentChunk]:
        if top_k <= 0 or not question.strip():
            return []
        hits = self.client.query_points(
            self.collection, query=self.embedder.query(question),
            limit=top_k, with_payload=True,
        ).points
        return [DocumentChunk.model_validate(hit.payload) for hit in hits]

