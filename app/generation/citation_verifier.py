import re
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.ingestion.schemas import DocumentChunk
from app.progress import stage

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
    # These describe the draft, even when we withhold it from the caller.
    citation_valid: bool = False
    answer_relevant: bool | None = None


def abstain(reason: str) -> Answer:
    return Answer(
        answer="I don't have enough verified evidence to answer.",
        citations=[], abstained=True, warnings=[reason],
    )


def terms(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.casefold())) - STOP


def _normalize(text: str) -> str:
    return " ".join(text.casefold().split())


# Query-only normalization leaves the lexical grounding check unchanged.
FILLER = set("which our my your please tell me use information convey".split())
ENVIRONMENTS = {"production", "staging", "development", "test", "prod", "dev"}
HOST = re.compile(
    r"\b(?:[a-z0-9][a-z0-9-]*\.)+[a-z][a-z0-9-]+\b"
    r"|\b[a-z][a-z0-9]*(?:-[a-z0-9]+)*-\d+\b", re.I
)


def key_terms(question: str) -> set[str]:
    # A request for simpler wording describes the response style, not its subject.
    topic = re.sub(r"\bin (?:simple terms|plain (?:english|language))\b", "", question, flags=re.I)
    return terms(topic) - FILLER


def requests_hostname(question: str) -> bool:
    """Distinguish requests for a host value from definitions of the term."""
    return bool(re.search(r"\bhost\s*name\b", question, re.I)) and not re.search(
        r"\b(?:what is (?:a|an)|define|explain|meaning of (?:a )?)\s*host\s*name\b",
        question, re.I,
    )


def _hosts(text: str) -> set[str]:
    return set(HOST.findall(text.casefold()))


def _matches_target(question: str, text: str) -> bool:
    """Keep the environment, named fields and requested resource together."""
    keys = key_terms(question)
    evidence = terms(text)
    if not (keys & ENVIRONMENTS) <= evidence:
        return False
    # Distinguish e.g. Content-Type from Content-Encoding even at high overlap.
    identifiers = re.findall(r"\b[A-Z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)+\b", question)
    if any(name.casefold() not in text.casefold() for name in identifiers):
        return False
    if requests_hostname(question):
        subject = keys - ENVIRONMENTS - {"host", "name", "hostname", "give", "show", "find"}
        if not _hosts(text) or (subject and subject.isdisjoint(evidence)):
            return False
    return True


def sufficient_evidence(
    question: str, text: str, minimum: float, *, reranked: bool = False
) -> bool:
    """Require coverage in one passage, not fragments scattered across sources."""
    keys = key_terms(question)
    if not keys or not _matches_target(question, text):
        return False
    # Short topic fragments may be synonyms. Retain the semantic score for
    # those fragments, but always verify the generated claim against the query.
    fragment = len(keys) <= 2 and not re.search(
        r"\b(what|which|who|how|when|where|why|find|give|list|show|tell|provide)\b",
        question, re.I,
    )
    if reranked and fragment and not requests_hostname(question):
        return True
    return len(keys & terms(text)) / len(keys) >= minimum


def answer_addresses(question: str, answer: str, citations: Sequence[Citation]) -> bool:
    """Check the response itself and require supporting context in its cited spans."""
    keys = key_terms(question)
    if not keys:
        return False
    for line in answer.splitlines():
        markers = {int(n) for n in MARKER.findall(line)}
        claim = MARKER.sub("", line)
        for citation in citations:
            if citation.n not in markers:
                continue
            support = terms(citation.quote)
            if not _matches_target(question, citation.quote):
                continue
            if requests_hostname(question):
                # An actual value must appear in both this claim and its own quote.
                if _hosts(claim) & _hosts(citation.quote):
                    return True
            elif len(keys & terms(claim) & support) >= 0.5 * len(keys):
                return True
    return False


def verify_citations(
    raw: str, chunks: Sequence[DocumentChunk], question: str | None = None
) -> Answer:
    """Verify grounding first. A grounded answer can still miss the question."""
    stage("verifying")
    result = _verify_grounding(raw, chunks)
    if result.abstained:
        if result.warnings[0] not in {"insufficient_evidence", "invalid_generation_format"}:
            result.warnings.insert(0, "invalid_citation")
        return result
    result.citation_valid = True
    if question is None:
        return result
    if not answer_addresses(question, result.answer, result.citations):
        withheld = abstain("off_topic_answer")
        withheld.citation_valid = True
        withheld.answer_relevant = False
        return withheld
    result.answer_relevant = True
    return result


def _verify_grounding(raw: str, chunks: Sequence[DocumentChunk]) -> Answer:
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

