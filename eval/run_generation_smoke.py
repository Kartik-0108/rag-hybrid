"""Exercise hybrid retrieval, generation and citation verification on eight gold items."""

import argparse
import asyncio
import json
import os
import re
from collections.abc import Sequence
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import Literal

from pydantic import TypeAdapter

from app.config import Settings
from app.generation.citation_verifier import Answer, Draft, Source, terms
from app.generation.grounded import generate
from app.generation.llm import LLM, ProviderClient
from app.ingestion.ingest import read_chunks
from app.ingestion.schemas import DocumentChunk, GoldEvalItem
from app.retrieval.dense import connect
from app.retrieval.hybrid import RerankedRetriever
from app.retrieval.pipeline import RetrievalPipeline

Mode = Literal["mock", "live"]


class ExtractiveMock:
    """Copy a relevant sentence from the actual numbered prompt, without gold labels."""

    async def complete(self, system: str, prompt: str) -> str:
        query, blocks = prompt.split("\nSources:\n", 1)
        words = terms(json.loads(query.removeprefix("Question: ")))
        for block in blocks.split("\n\n"):
            marker, payload = block.split(" ", 1)
            chunk = DocumentChunk.model_validate_json(payload)
            text = re.sub(r"^\d+(?:\.\d+)*\. [^\n]*\n", "", chunk.text)
            for sentence in re.split(r"(?<=[.!?])\s+", " ".join(text.split())):
                if "[" in sentence or "]" in sentence or len(sentence.split()) < 4:
                    continue
                if len(words & terms(sentence)) < 2:
                    continue
                source = Source(
                    n=int(marker[1:-1]), doc_id=chunk.doc_id, page_start=chunk.page_start,
                    page_end=chunk.page_end, quote=sentence,
                )
                return Draft(
                    answer=f"{sentence.rstrip('.')} {marker}.", citations=[source]
                ).model_dump_json()
        return Draft(answer="", citations=[]).model_dump_json()


def select_cases(items: Sequence[GoldEvalItem]) -> list[GoldEvalItem]:
    positives = [item for item in items if item.answerable][:3]
    negatives = [item for item in items if not item.answerable]
    if len(positives) != 3 or len(negatives) != 5:
        raise ValueError("Expected at least three answerable and exactly five unanswerable items")
    return positives + negatives


def evidence_abstention(answer: Answer) -> bool:
    # Provider errors and malformed answers must not inflate the abstention rate.
    return answer.abstained and any(
        reason in {"empty_context", "below_evidence_threshold", "insufficient_evidence", "off_topic_answer"}
        for reason in answer.warnings
    )


async def measure(
    cases: Sequence[GoldEvalItem], retriever: RerankedRetriever, llm: LLM, config: Settings
) -> dict[str, object]:
    rows: list[dict[str, object]] = []
    valid = relevant = verified = abstentions = 0
    for item in cases:
        started = perf_counter()
        candidates = retriever.scored(item.question, 5)
        answer = await generate(item.question, candidates, llm, config)
        latency = (perf_counter() - started) * 1000
        passed = answer.citation_valid and answer.answer_relevant is True and not answer.abstained
        if item.answerable:
            valid += int(answer.citation_valid)
            relevant += int(answer.answer_relevant is True)
            verified += int(passed)
        elif evidence_abstention(answer):
            abstentions += 1
        rows.append({
            "question": item.question, "answerable": item.answerable,
            "latency_ms": round(latency, 3), "citation_verified": passed,
            "evidence_abstention": evidence_abstention(answer), **answer.model_dump(),
        })
    positives = sum(item.answerable for item in cases)
    negatives = len(cases) - positives
    return {
        "answerable_count": positives, "unanswerable_count": negatives,
        "verified_count": verified, "abstention_count": abstentions,
        # Both checks use all answerable questions as their denominator.
        "citation_valid_count": valid, "answer_relevant_count": relevant,
        "citation_valid_rate": valid / positives,
        "answer_relevant_rate": relevant / positives,
        "answerable_citation_pass_rate": verified / positives,
        "unanswerable_abstention_rate": abstentions / negatives,
        "results": rows,
    }


async def run_smoke(mode: Mode, config: Settings) -> Path:
    from app.retrieval.embedding import FastEmbedder

    dataset = config.eval_dataset_path.read_bytes()
    cases = select_cases(TypeAdapter(list[GoldEvalItem]).validate_json(dataset))
    llm: LLM
    if mode == "mock":
        llm = ExtractiveMock()
        config = config.model_copy(update={"qdrant_url": None})
    else:
        if config.llm_provider == "openai":
            key, model = config.openai_api_key, config.openai_model
        else:
            key, model = config.anthropic_api_key, config.anthropic_model
        if not key or not model:
            raise ValueError("Live mode requires the selected provider's API key and model")
        llm = ProviderClient(config)

    chunks = read_chunks(config.chunks_path)
    digest = sha256(config.chunks_path.read_bytes()).hexdigest()
    client = connect(config)
    try:
        pipeline = RetrievalPipeline(
            config, chunks, digest, client, FastEmbedder(config), reuse_index=True
        )
        retriever = pipeline.retriever("hybrid_rerank")
        assert isinstance(retriever, RerankedRetriever)
        summary = await measure(cases, retriever, llm, config)
    finally:
        client.close()

    now = datetime.now(UTC)
    report = {
        "timestamp": now.isoformat(), "mode": mode, "retriever": "hybrid_rerank",
        "provider": config.llm_provider if mode == "live" else "mock",
        "model": model if mode == "live" else "extractive",
        "dataset_sha256": sha256(dataset).hexdigest(), "chunks_sha256": digest,
        "chunk_count": len(chunks), **summary,
    }
    config.eval_reports_dir.mkdir(parents=True, exist_ok=True)
    path = config.eval_reports_dir / f"generation-smoke-{now:%Y%m%dT%H%M%S%fZ}.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return path


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["mock", "live"], default="mock")
    args = parser.parse_args(argv)
    if args.mode == "mock":
        os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        path = asyncio.run(run_smoke(args.mode, Settings()))
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    print(json.dumps({"report": str(path)}))


if __name__ == "__main__":
    main()

