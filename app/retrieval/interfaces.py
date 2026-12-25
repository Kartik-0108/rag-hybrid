from collections.abc import Sequence
from typing import Protocol

from app.ingestion.schemas import DocumentChunk


class BaseRetriever(Protocol):
    def __call__(
        self, question: str, top_k: int, /, doc_ids: list[str] | None = None
    ) -> Sequence[DocumentChunk]:
        """Return up to top_k chunks, most relevant first."""
        ...


Retriever = BaseRetriever


class Embedder(Protocol):
    def documents(self, texts: list[str]) -> list[list[float]]: ...

    def query(self, question: str) -> list[float]: ...
