import re
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.ingestion.schemas import DocumentChunk

MARKER = re.compile(r"\[([1-9][0-9]{0,5})\]")
STOP = set("the an and for of or in a are is be to it do does how when where what why who on".split())


class Source(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    n: int = Field(gt=0)
    doc_id: str
    page_start: int
    page_end: int
    quote: str


class Draft(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    answer: str
    citations: list[Source]


class Citation(Source):
    chunk_id: str
    section: str


class Answer(BaseModel):
    answer: str
    citations: list[Citation]
    abstained: bool
    warnings: list[str]


def abstain(reason: str) -> Answer:
    return Answer(
        answer="I don't have enough verified evidence to answer.",
        citations=[], abstained=True, warnings=[reason],
    )


def terms(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.casefold())) - STOP


def _normalize(text: str) -> str:
    return " ".join(text.casefold().split())


def verify_citations(raw: str, chunks: Sequence[DocumentChunk]) -> Answer:
    """Fail closed on missing, fabricated or unsupported references."""
    try:
        draft = Draft.model_validate_json(raw)
    except ValidationError:
        return abstain("invalid_generation_format")
    if not draft.answer.strip():
        return abstain("insufficient_evidence")

    verified: dict[int, Citation] = {}
    for ref in draft.citations:
        if ref.n > len(chunks) or ref.n in verified:
            return abstain("invalid_citation_index")
        chunk = chunks[ref.n - 1]
        if (ref.doc_id, ref.page_start, ref.page_end) != (
            chunk.doc_id, chunk.page_start, chunk.page_end
        ):
            return abstain("source_metadata_mismatch")
        if not terms(ref.quote) or _normalize(ref.quote) not in _normalize(chunk.text):
            return abstain("unsupported_quote")
        verified[ref.n] = Citation(
            **ref.model_dump(), section=chunk.section, chunk_id=chunk.chunk_id
        )

    used: set[int] = set()
    for line in draft.answer.strip().splitlines():
        if not line.strip():
            continue
        # Require a single claim followed by its marker(s) on every line.
        match = re.fullmatch(r"([^\[\]\n]+?)((?:\s*\[[1-9][0-9]{0,5}\])+)[.!?]?", line.strip())
        if not match or re.search(r"[.!?]\s+\S", match[1].strip()):
            return abstain("missing_or_malformed_citation")
        claim = terms(match[1])
        supported: set[str] = set()
        for marker in MARKER.finditer(match[2]):
            n = int(marker[1])
            if n not in verified:
                return abstain("unmapped_citation")
            evidence = terms(verified[n].quote)
            if not claim.intersection(evidence):
                return abstain("unsupported_claim")
            supported.update(evidence)
            used.add(n)
        if len(claim & supported) < 0.5 * len(claim) or any(
            term.isnumeric() and term not in supported for term in claim
        ):
            return abstain("unsupported_claim")
    if not used or used != set(verified):
        return abstain("citation_set_mismatch")
    return Answer(
        answer=draft.answer.strip(), citations=[verified[n] for n in sorted(used)],
        abstained=False, warnings=[],
    )

