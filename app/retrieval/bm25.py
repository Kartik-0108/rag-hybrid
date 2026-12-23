import re
from collections.abc import Sequence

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

    def __call__(self, question: str, top_k: int) -> list[DocumentChunk]:
        terms = tokenize(question)
        if top_k <= 0 or not terms:
            return []
        scores = self.index.get_scores(terms)
        # A term in half the corpus has zero Okapi IDF. Filter by presence.
        vocabulary = set(terms)
        matches = (
            (key, score)
            for key, score, frequencies in zip(
                self.chunks, scores, self.index.doc_freqs, strict=True
            )
            if not vocabulary.isdisjoint(frequencies)
        )
        ranked = sorted(matches, key=lambda x: -x[1])
        return [self.chunks[key] for key, _ in ranked[:top_k]]

