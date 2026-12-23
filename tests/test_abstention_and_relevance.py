import asyncio
from collections.abc import Sequence

import pytest

from app.config import Settings
from app.generation.citation_verifier import Draft, Source, verify_citations
from app.generation.grounded import generate
from app.ingestion.schemas import DocumentChunk, GoldEvalItem
from app.retrieval.hybrid import RerankedRetriever
from eval.run_generation_smoke import measure

QUESTION = "What is the hostname of our staging reverse proxy?"
DEFINITION = "A reverse proxy is an intermediary that acts as an origin server."
VALUE = "The staging reverse proxy hostname is edge.staging.example.org."
CHUNK = DocumentChunk(
    chunk_id="proxy", doc_id="manual", title="Network", section="Proxies",
    page_start=21, page_end=21, text=DEFINITION,
)


def draft(quote: str, claim: str | None = None) -> str:
    return Draft(
        answer=f"{(claim or quote).rstrip('.')} [1].",
        citations=[Source(n=1, doc_id="manual", page_start=21, page_end=21, quote=quote)],
    ).model_dump_json()


class DefinitionLLM:
    def __init__(self) -> None:
        self.calls = 0

    async def complete(self, system: str, prompt: str) -> str:
        self.calls += 1
        return draft(DEFINITION)


@pytest.mark.parametrize("score", [None, 100.0])
def test_definition_is_insufficient_even_with_high_score(score: float | None) -> None:
    llm = DefinitionLLM()
    result = asyncio.run(generate(QUESTION, [(CHUNK, score)], llm, Settings()))
    assert llm.calls == 0
    assert result.abstained and result.warnings == ["insufficient_evidence"]
    assert not result.citation_valid and result.answer_relevant is None


def test_off_topic_draft_is_withheld_despite_valid_citation() -> None:
    # Even if the full passage answers the question, the cited sentence must do so.
    chunk = CHUNK.model_copy(update={"text": DEFINITION + " " + VALUE})
    llm = DefinitionLLM()
    result = asyncio.run(generate(QUESTION, [(chunk, 4.0)], llm, Settings()))
    assert llm.calls == 1
    assert result.citation_valid and result.answer_relevant is False
    assert result.abstained and result.warnings == ["off_topic_answer"]
    assert not result.citations and DEFINITION not in result.answer


def test_definition_is_relevant_to_a_definition_question() -> None:
    result = verify_citations(draft(DEFINITION), [CHUNK], question="What is a reverse proxy?")
    assert result.citation_valid and result.answer_relevant
    assert not result.abstained


def test_hostname_must_be_in_its_own_source_and_match_environment() -> None:
    chunk = CHUNK.model_copy(update={"text": VALUE})
    result = verify_citations(draft(VALUE), [chunk], QUESTION)
    assert result.citation_valid and result.answer_relevant and not result.abstained
    wrong = verify_citations(draft(VALUE, VALUE.replace("edge.", "other.")), [chunk], QUESTION)
    assert wrong.abstained and wrong.answer_relevant is False
    other = verify_citations(draft(VALUE), [chunk], QUESTION.replace("staging", "production"))
    assert other.abstained and other.answer_relevant is False


def test_invalid_reference_has_distinct_reason() -> None:
    result = verify_citations(draft(VALUE), [CHUNK], QUESTION)
    assert result.abstained and not result.citation_valid
    assert "invalid_citation" in result.warnings and "unsupported_quote" in result.warnings


def test_minimum_overlap_applies_to_reranked_context() -> None:
    llm = DefinitionLLM()
    question = "How does a reverse proxy distribute traffic?"
    result = asyncio.run(generate(
        question, [(CHUNK, 4.0)], llm, Settings(min_evidence_overlap=0.9)
    ))
    assert llm.calls == 0 and result.abstained
    assert result.warnings == ["insufficient_evidence"]


class HighScore:
    def rank(
        self, question: str, chunks: Sequence[DocumentChunk]
    ) -> list[tuple[DocumentChunk, float]]:
        return [(chunk, 5.0) for chunk in chunks]


def test_smoke_separates_grounding_from_relevance() -> None:
    chunk = CHUNK.model_copy(update={"text": DEFINITION + " " + VALUE})
    retriever = RerankedRetriever(lambda question, limit: [chunk], HighScore(), pool=5)
    cases = [
        GoldEvalItem(question=QUESTION, expected_doc="manual", expected_page=21,
                     supporting_quote=VALUE, answerable=True),
        GoldEvalItem(question="What is the production proxy hostname?", expected_doc=None,
                     expected_page=None, supporting_quote=None, answerable=False),
    ]
    report = asyncio.run(measure(cases, retriever, DefinitionLLM(), Settings()))
    assert report["citation_valid_rate"] == 1.0
    assert report["answer_relevant_rate"] == 0.0
    assert report["answerable_citation_pass_rate"] == 0.0
    assert report["unanswerable_abstention_rate"] == 1.0

@pytest.mark.parametrize(("question", "quote"), [
    (QUESTION, "The staging database hostname is db.staging.example.org."),
    ("What does Content-Type describe?", "Content-Encoding describes the content coding."),
])
def test_related_but_distinct_entities_are_not_interchangeable(question: str, quote: str) -> None:
    chunk = CHUNK.model_copy(update={"text": quote})
    result = verify_citations(draft(quote), [chunk], question)
    assert result.citation_valid and result.answer_relevant is False
    assert result.abstained and result.warnings == ["off_topic_answer"]
