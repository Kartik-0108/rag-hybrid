from collections.abc import Sequence
from math import isfinite

from app.config import Settings
from app.ingestion.schemas import DocumentChunk


class CrossEncoderReranker:
    """FastEmbed ONNX cross-encoder. Scores are model-specific raw logits."""

    def __init__(self, config: Settings) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.model = TextCrossEncoder(
            model_name=config.reranker_model, cache_dir=str(config.embedding_cache)
        )

    def rank(
        self, question: str, chunks: Sequence[DocumentChunk], doc_ids: list[str] | None = None
    ) -> list[tuple[DocumentChunk, float]]:
        if doc_ids is not None:
            allowed = set(doc_ids)
            chunks = [c for c in chunks if c.doc_id in allowed]
        if not chunks:
            return []
        scores = self.model.rerank(question, [chunk.text for chunk in chunks])
        pairs = [(c, float(s)) for c, s in zip(chunks, scores, strict=True)]
        if not all(isfinite(score) for _, score in pairs):
            raise ValueError("Invalid cross-encoder score")
        return sorted(pairs, key=lambda pair: pair[1], reverse=True)

