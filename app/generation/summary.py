"""Extract a page-linked overview from one indexed document, entirely locally."""

import re
from collections import Counter
from collections.abc import Iterator, Sequence

from app.generation.citation_verifier import Answer, Draft, Source, abstain, terms, verify_citations
from app.ingestion.schemas import DocumentChunk
from app.progress import stage, token


def summary_target(question: str) -> str | None:
    """Return an optional document name, or None for a regular question."""
    match = re.fullmatch(
        r"(?:(?:can|could|would) you )?(?:please )?"
        r"(?:summari[sz]e|(?:give me |provide )?(?:a )?(?:brief )?summary(?: of)?)"
        r"(?:\s+(.+?))?[.!?]*", question.strip(), re.I,
    )
    if not match:
        return None
    target = (match[1] or "").strip()
    if re.fullmatch(
        r"(?:(?:the|this|my|that|your) )?(?:uploaded )?(?:pdf|document|file|notes|markdown|this|it)"
        r"(?: please)?", target, re.I,
    ):
        return ""
    return target


def excerpt_sentences(text: str) -> Iterator[str]:
    for block in re.split(r"[●•]|\n\s*\n", text):
        heading, _, rest = block.strip().partition("\n")
        if rest and len(heading.split()) <= 7 and not heading.endswith((".", "?", "!")):
            if heading.istitle() or heading.endswith(":") or re.match(r"^\d+\.", heading):
                block = rest
        for sentence in re.split(r"(?<=[.!?])\s+", " ".join(block.split())):
            # Avoid running headers, page furniture, and references without an antecedent.
            if re.search(r"\bet al\.?$|\bPage \d+\b|\(\s*\)|^This (?:directive|status code|field)\b",
                         sentence, re.I):
                continue
            if (3 <= len(sentence.split()) <= 45 and len(sentence) <= 320
                    and not re.search(r"[\[\]]|\.{3}|https?://", sentence)
                    and not sentence.endswith(":")):
                yield sentence


def summarize(chunks: Sequence[DocumentChunk]) -> Answer:
    """Choose representative sentences across the document, preserving reading order."""
    if not chunks or len({c.doc_id for c in chunks}) != 1:
        return abstain("insufficient_evidence")
    stage("generating")
    candidates = [(i, line, terms(line)) for i, chunk in enumerate(chunks)
                  for line in excerpt_sentences(chunk.text)]
    # Score by recurring vocabulary within each portion of the document.
    # Keep short documents eligible for several points from the same page.
    groups = min(5, len(candidates))
    lines: list[str] = []
    refs: list[Source] = []
    selected: list[DocumentChunk] = []
    covered: set[str] = set()
    for part in range(groups):
        region = candidates[part * len(candidates) // groups:(part + 1) * len(candidates) // groups]
        frequency = Counter(word for _, _, words in region for word in words)
        best = 0.0
        choice = None
        for i, line, words in region:
            fresh = words - covered
            if not fresh or len(fresh) < len(words) / 3:
                continue
            score = sum(frequency[w] for w in fresh) / len(words) ** 0.75
            if line.endswith("."):
                score *= 1.5
            if re.search(r"\b(?:is|are|allows?|defines?|provides?|describes?|includes?)\b", line, re.I):
                score *= 1.7
            if part == 0:
                score *= 1 + 3 / (1 + i)
            if score > best:
                choice, best = (i, line, words), score
        if choice is None:
            continue
        index, quote, words = choice
        covered.update(words)
        chunk = chunks[index]
        selected.append(chunk)
        n = len(refs) + 1
        refs.append(Source(n=n, doc_id=chunk.doc_id, page_start=chunk.page_start,
                           page_end=chunk.page_end, quote=quote))
        lines.append(f"{quote.rstrip('.')} [{n}].")
        token(("\n" if n > 1 else "") + lines[-1])
    draft = Draft(answer="\n".join(lines), citations=refs)
    # Each point gets a separate marker even when two spans came from one page.
    return verify_citations(draft.model_dump_json(), selected)
