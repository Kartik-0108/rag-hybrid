from fastembed import TextEmbedding

from app.config import Settings


class FastEmbedder:
    def __init__(self, settings: Settings) -> None:
        self.model = TextEmbedding(
            model_name=settings.embedding_model, cache_dir=str(settings.embedding_cache)
        )

    def documents(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self.model.passage_embed(texts)]

    def query(self, question: str) -> list[float]:
        return next(iter(self.model.query_embed(question))).tolist()
