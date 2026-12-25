import asyncio

from app.config import Settings
from app.generation.citation_verifier import Draft, Source, verify_citations
from app.generation.excerpts import LocalExcerpt
from app.generation.grounded import generate
from app.ingestion.schemas import DocumentChunk


QUESTION = "Explain HTTP caching in simple terms."
QUOTE = "The goal of HTTP caching is improving performance by reusing a prior response."
CHUNK = DocumentChunk(
    chunk_id="intro", doc_id="rfc9111", title="HTTP Caching", section="Introduction",
    page_start=5, page_end=5, text="HTTP uses simple terms here. " + QUOTE,
)


def test_explanation_uses_topic_instead_of_style_words() -> None:
    result = asyncio.run(generate(QUESTION, [(CHUNK, 3.88)], LocalExcerpt(), Settings(_env_file=None)))
    assert not result.abstained
    assert result.citation_valid and result.answer_relevant
    assert result.citations[0].quote == QUOTE


def test_style_words_and_http_alone_do_not_answer_caching_question() -> None:
    quote = "HTTP uses simple terms here."
    draft = Draft(
        answer="HTTP uses simple terms here [1].",
        citations=[Source(n=1, doc_id="rfc9111", page_start=5, page_end=5, quote=quote)],
    )
    result = verify_citations(draft.model_dump_json(), [CHUNK], QUESTION)
    assert result.abstained and result.warnings == ["off_topic_answer"]
