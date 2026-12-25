import json
import re

from app.generation.citation_verifier import Draft, Source, key_terms, terms
from app.ingestion.schemas import DocumentChunk


class LocalExcerpt:
    """Copy a relevant sentence from the actual numbered prompt, without gold labels."""

    def __init__(self, search_query: str | None = None) -> None:
        self.context = key_terms(search_query) if search_query else set()

    async def complete(self, system: str, prompt: str) -> str:
        query, blocks = prompt.split("\nSources:\n", 1)
        words = key_terms(json.loads(query.removeprefix("Question: ")))
        for block in blocks.split("\n\n"):
            marker, payload = block.split(" ", 1)
            chunk = DocumentChunk.model_validate_json(payload)
            text = re.sub(r"^\d+(?:\.\d+)*\. [^\n]*\n", "", chunk.text)
            for sentence in re.split(r"(?<=[.!?])\s+", " ".join(text.split())):
                if "[" in sentence or "]" in sentence or len(sentence.split()) < 4:
                    continue
                # A follow-up still needs the original intent plus a second supporting term.
                evidence = terms(sentence)
                if not (words & evidence) or len((words | self.context) & evidence) < 2:
                    continue
                source = Source(
                    n=int(marker[1:-1]), doc_id=chunk.doc_id, page_start=chunk.page_start,
                    page_end=chunk.page_end, quote=sentence,
                )
                return Draft(
                    answer=f"{sentence.rstrip('.')} {marker}.", citations=[source]
                ).model_dump_json()
        return Draft(answer="", citations=[]).model_dump_json()
