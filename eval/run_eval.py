"""Call run_eval(retrieve) from the project root with a ranked retrieval function."""

import argparse
import json
from hashlib import sha256
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TypedDict, get_args

from pydantic import BaseModel, TypeAdapter

from app.config import Settings, settings_for_run
from app.ingestion.schemas import DocumentChunk, GoldEvalItem
from app.retrieval.interfaces import Retriever

Metrics = dict[str, float | None]


class Location(BaseModel):
    doc_id: str
    page_start: int
    page_end: int


class Miss(BaseModel):
    question: str
    expected_doc: str
    expected_page: int
    page_rank: int | None
    quote_rank: int | None
    top_3: list[Location]


class Report(TypedDict):
    answerable_count: int
    unanswerable_count: int
    page: Metrics
    quote: Metrics


def metrics(ranks: Sequence[int | None]) -> Metrics:
    """Each question has one target. None means no hit. Ranks start at one."""
    n = len(ranks)
    hits = [rank for rank in ranks if rank is not None and rank <= 10]
    return {
        "recall@5": sum(rank <= 5 for rank in hits) / n if n else None,
        "recall@10": len(hits) / n if n else None,
        "mrr@10": sum(1 / rank for rank in hits) / n if n else None,
    }


def _normalize(text: str) -> str:
    return " ".join(text.casefold().split())


def _first_matches(
    item: GoldEvalItem, chunks: Sequence[DocumentChunk]
) -> tuple[int | None, int | None]:
    """Find the first matching page and first quote on a matching page."""
    assert item.expected_page is not None and item.supporting_quote is not None
    quote = _normalize(item.supporting_quote)
    page_rank = None
    for rank, chunk in enumerate(chunks[:10], start=1):
        if chunk.doc_id != item.expected_doc:
            continue
        if chunk.page_start <= item.expected_page <= chunk.page_end:
            if page_rank is None:
                page_rank = rank
            if quote in _normalize(chunk.text):
                return page_rank, rank
    return page_rank, None


def evaluate(
    items: Iterable[GoldEvalItem], retrieve: Retriever, *, misses: list[Miss] | None = None
) -> Report:
    pages: list[int | None] = []
    quotes: list[int | None] = []
    unanswerable = 0
    for item in items:
        if not item.answerable:
            unanswerable += 1
            continue
        ranked = retrieve(item.question, 10)
        page, quote = _first_matches(item, ranked)
        # A quote hit implies a page hit. Capture misses at either cutoff.
        if misses is not None and (quote is None or quote > 5):
            assert item.expected_doc is not None and item.expected_page is not None
            misses.append(Miss(
                question=item.question, expected_doc=item.expected_doc,
                expected_page=item.expected_page, page_rank=page, quote_rank=quote,
                top_3=[Location.model_validate(c, from_attributes=True) for c in ranked[:3]],
            ))
        pages.append(page)
        quotes.append(quote)
    return Report(
        answerable_count=len(pages),
        unanswerable_count=unanswerable,
        page=metrics(pages),
        quote=metrics(quotes),
    )


def run_eval(
    retrieve: Retriever, settings: Settings | None = None, *,
    retriever_name: str = "retrieval", sample: bool = False,
    corpus_hash: str | None = None, chunk_count: int | None = None,
) -> Path:
    """Validate the gold set, evaluate the retriever and return the saved report path."""
    config = settings or Settings()
    dataset = config.eval_dataset_path.read_bytes()
    items = TypeAdapter(list[GoldEvalItem]).validate_json(dataset)
    misses: list[Miss] = []
    scores = evaluate(items, retrieve, misses=misses)
    report = {
        "retriever": retriever_name,
        "sample": sample,
        "dataset_sha256": sha256(dataset).hexdigest(),
        "chunks_sha256": corpus_hash,
        "chunk_count": chunk_count,
        "embedding_model": config.embedding_model if retriever_name in {"dense", "hybrid", "hybrid_rerank"} else None,
        "fusion": {
            "k": config.rrf_k, "bm25_top_k": config.bm25_top_k,
            "dense_top_k": config.dense_top_k,
        } if retriever_name.startswith("hybrid") else None,
        "reranker_model": config.reranker_model if retriever_name == "hybrid_rerank" else None,
        "rerank_pool": config.rerank_pool if retriever_name == "hybrid_rerank" else None,
        **scores,
        "misses": [miss.model_dump() for miss in misses],
    }
    config.eval_reports_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    prefix = "sample-" if sample else ""
    path = config.eval_reports_dir / f"{prefix}{retriever_name}-{timestamp}.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return path


def main() -> None:
    from app.ingestion.ingest import read_chunks

    from app.retrieval.pipeline import Mode, RetrievalPipeline

    parser = argparse.ArgumentParser()
    parser.add_argument("--retriever", choices=get_args(Mode), required=True)
    parser.add_argument("--sample", action="store_true")
    args = parser.parse_args()
    config = settings_for_run(args.sample)
    chunks = read_chunks(config.chunks_path)
    digest = sha256(config.chunks_path.read_bytes()).hexdigest()

    def save(retrieve: Retriever) -> Path:
        return run_eval(
            retrieve, config, retriever_name=args.retriever, sample=args.sample,
            corpus_hash=digest, chunk_count=len(chunks),
        )

    if args.retriever == "bm25":
        from app.retrieval.bm25 import BM25Retriever

        path = save(BM25Retriever(chunks))
    else:
        from app.retrieval.dense import connect
        from app.retrieval.embedding import FastEmbedder

        embedder = FastEmbedder(config)
        client = connect(config)
        try:
            pipeline = RetrievalPipeline(config, chunks, digest, client, embedder)
            path = save(pipeline.retriever(args.retriever))
        finally:
            client.close()
    print(json.dumps({"report": str(path)}))


if __name__ == "__main__":
    main()

