import re
from collections import Counter
from collections.abc import Sequence
from copy import copy

from rank_bm25 import BM25Okapi

from app.ingestion.schemas import DocumentChunk
from app.retrieval.interfaces import BaseRetriever


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold())


class BM25Retriever(BaseRetriever):
    def __init__(self, chunks: Sequence[DocumentChunk]) -> None:
        self.chunks = {chunk.chunk_id: chunk for chunk in chunks}
        if not chunks or len(self.chunks) != len(chunks):
            raise ValueError("Expected nonempty chunks with unique IDs")
        self.index = BM25Okapi([tokenize(c.text) or [""] for c in chunks])
        self.frequencies = Counter(word for row in self.index.doc_freqs for word in row)

    def updated(self, incoming: Sequence[DocumentChunk]) -> "BM25Retriever":
        """Reuse unchanged per-chunk frequencies and refresh corpus-wide IDF."""
        delta = BM25Retriever(incoming)
        replaced = {chunk.doc_id for chunk in incoming}
        keep: list[int] = []
        retained: dict[str, DocumentChunk] = {}
        frequencies = self.frequencies.copy()
        for i, chunk in enumerate(self.chunks.values()):
            if chunk.doc_id in replaced:
                frequencies.subtract(self.index.doc_freqs[i].keys())
            else:
                keep.append(i)
                retained[chunk.chunk_id] = chunk
        updated = copy(self)
        updated.frequencies = frequencies + delta.frequencies
        updated.chunks = retained | delta.chunks
        if len(updated.chunks) != len(keep) + len(incoming):
            raise ValueError("Duplicate chunk IDs")
        index = updated.index = copy(self.index)
        index.doc_len = [self.index.doc_len[i] for i in keep] + delta.index.doc_len
        index.doc_freqs = [self.index.doc_freqs[i] for i in keep] + delta.index.doc_freqs
        index.corpus_size = len(index.doc_len)
        index.avgdl = sum(index.doc_len) / index.corpus_size
        index.idf = {}
        index._calc_idf(updated.frequencies)
        return updated

    def __call__(
        self, question: str, top_k: int, doc_ids: list[str] | None = None
    ) -> list[DocumentChunk]:
        terms = tokenize(question)
        if top_k <= 0 or not terms:
            return []
        allowed = set(doc_ids) if doc_ids is not None else None
        # A term in half the corpus has zero Okapi IDF. Filter by presence.
        vocabulary = set(terms)
        chunks = list(self.chunks.values())
        positions = [i for i, c in enumerate(chunks)
                     if (allowed is None or c.doc_id in allowed)
                     and not vocabulary.isdisjoint(self.index.doc_freqs[i])]
        if not positions:
            return []
        scores = self.index.get_batch_scores(terms, positions)
        ranked = sorted(zip(positions, scores, strict=True), key=lambda x: -x[1])
        return [chunks[i] for i, _ in ranked[:top_k]]

