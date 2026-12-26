from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from itertools import batched

from qdrant_client import QdrantClient, models

from app.config import Settings
from app.ingestion.schemas import DocumentChunk
from app.retrieval.interfaces import BaseRetriever, Embedder


def connect(settings: Settings) -> QdrantClient:
    if settings.qdrant_url:
        return QdrantClient(url=str(settings.qdrant_url))
    return QdrantClient(path=str(settings.qdrant_path))


def _scope(doc_ids: list[str]) -> models.Filter:
    return models.Filter(must=[
        models.FieldCondition(key="doc_id", match=models.MatchAny(any=doc_ids))
    ])


@contextmanager
def remove_document(client: QdrantClient, collection: str, doc_id: str) -> Iterator[None]:
    """Only back up vectors for the removed ID. No embedding model is needed."""
    if not client.collection_exists(collection):
        yield
        return
    scope = _scope([doc_id])
    backup: list[models.PointStruct] = []
    offset = None
    while True:
        records, offset = client.scroll(
            collection, scroll_filter=scope, limit=64, offset=offset,
            with_vectors=True, with_payload=True,
        )
        backup.extend(models.PointStruct(id=r.id, vector=r.vector, payload=r.payload)
                      for r in records if r.vector is not None)
        if offset is None:
            break
    try:
        client.delete(collection, points_selector=models.FilterSelector(filter=scope), wait=True)
        yield
    except Exception:
        for batch in batched(backup, 64):
            client.upsert(collection, points=list(batch), wait=True)
        raise


class QdrantDenseRetriever(BaseRetriever):
    def __init__(
        self, client: QdrantClient, embedder: Embedder, collection: str
    ) -> None:
        self.client = client
        self.embedder = embedder
        self.collection = collection
        if client.collection_exists(collection):
            self._ensure_index()

    def _ensure_index(self) -> None:
        schema = self.client.get_collection(self.collection).payload_schema or {}
        if "doc_id" not in schema:
            self.client.create_payload_index(
                self.collection, field_name="doc_id",
                field_schema=models.PayloadSchemaType.KEYWORD, wait=True,
            )
        elif schema["doc_id"].data_type != models.PayloadSchemaType.KEYWORD:
            raise ValueError("Qdrant doc_id must be a keyword")

    def prepare(self, chunks: Sequence[DocumentChunk]) -> Iterator[models.PointStruct]:
        """Embed without touching the published collection or holding its lock."""
        for batch in batched(chunks, 64):
            vectors = self.embedder.documents([c.text for c in batch])
            for chunk, vector in zip(batch, vectors, strict=True):
                yield models.PointStruct(
                    id=chunk.chunk_id, vector=vector, payload=chunk.model_dump()
                )

    def _upsert(self, points: Sequence[models.PointStruct]) -> None:
        for batch in batched(points, 64):
            self.client.upsert(self.collection, points=list(batch), wait=True)

    def index(self, chunks: Sequence[DocumentChunk]) -> None:
        if not chunks:
            raise ValueError("Cannot index an empty corpus")
        for batch in batched(self.prepare(chunks), 64):
            if not self.client.collection_exists(self.collection):
                self.client.create_collection(
                    self.collection,
                    vectors_config=models.VectorParams(
                        size=len(batch[0].vector), distance=models.Distance.COSINE
                    ),
                )
                self._ensure_index()
            self._upsert(batch)

    def _read_points(
        self, collection: str, ids: list[str]
    ) -> list[models.PointStruct]:
        points: list[models.PointStruct] = []
        for batch in batched(ids, 64):
            records = self.client.retrieve(
                collection, ids=list(batch), with_vectors=True, with_payload=True
            )
            points.extend(models.PointStruct(id=r.id, vector=r.vector, payload=r.payload)
                          for r in records if r.vector is not None)
        return points

    def synchronize(self, chunks: Sequence[DocumentChunk], snapshot: str) -> None:
        """Reconcile the live collection with durable JSONL on startup or full ingest."""
        expected = {c.chunk_id: c for c in chunks}
        if not self.client.collection_exists(self.collection):
            if not self.client.collection_exists(snapshot):
                self.index(chunks)
                return
            # One-time migration from the read-only, digest-named Phase 7 snapshot.
            vectors = self.client.get_collection(snapshot).config.params.vectors
            self.client.create_collection(self.collection, vectors_config=vectors)
            self._ensure_index()
        present: set[str] = set()
        offset = None
        while True:
            records, offset = self.client.scroll(
                self.collection, limit=256, offset=offset, with_payload=True
            )
            stale = []
            for record in records:
                key = str(record.id)
                if key in expected and record.payload == expected[key].model_dump():
                    present.add(key)
                else:
                    stale.append(record.id)
            if stale:
                self.client.delete(self.collection, points_selector=stale, wait=True)
            if offset is None:
                break
        missing = [key for key in expected if key not in present]
        if missing and self.client.collection_exists(snapshot):
            for batch in batched(missing, 64):
                cached = self._read_points(snapshot, list(batch))
                self._upsert(cached)
                present.update(str(p.id) for p in cached)
        if pending := [c for key, c in expected.items() if key not in present]:
            self.index(pending)

    @contextmanager
    def replace(
        self, points: Sequence[models.PointStruct], doc_ids: list[str], previous: list[str]
    ) -> Iterator[None]:
        """Roll back affected vectors if publishing either file fails."""
        backup = self._read_points(self.collection, previous)
        scope = _scope(doc_ids)
        try:
            if previous:
                self.client.delete(self.collection, points_selector=scope, wait=True)
            self._upsert(points)
            yield
        except Exception:
            self.client.delete(self.collection, points_selector=scope, wait=True)
            self._upsert(backup)
            raise

    def __call__(
        self, question: str, top_k: int, doc_ids: list[str] | None = None
    ) -> list[DocumentChunk]:
        if top_k <= 0 or not question.strip() or doc_ids == []:
            return []
        hits = self.client.query_points(
            self.collection, query=self.embedder.query(question),
            query_filter=_scope(doc_ids) if doc_ids is not None else None,
            limit=top_k, with_payload=True,
        ).points
        return [DocumentChunk.model_validate(hit.payload) for hit in hits]
