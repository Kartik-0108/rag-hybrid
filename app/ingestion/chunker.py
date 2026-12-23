import json
import re
from collections.abc import Iterable, Iterator
from uuid import NAMESPACE_URL, uuid5

from app.ingestion.loader import Section
from app.ingestion.schemas import DocumentChunk

# Approximate tokens without requiring the embedding model during ingestion.
TOKEN = re.compile(r"\w+|[^\w\s]")


def _windows(text: str, target: int, overlap: int) -> Iterator[str]:
    tokens = list(TOKEN.finditer(text))
    ends = {
        i for i in range(1, len(tokens))
        if re.search(r"\n\s*\n", text[tokens[i - 1].end():tokens[i].start()])
    }
    start = 0
    while start < len(tokens):
        stop = min(start + target, len(tokens))
        if stop < len(tokens):
            # Prefer a nearby paragraph, then sentence, then a token boundary.
            choices = range(stop, start + max(overlap, target * 2 // 3), -1)
            stop = next((i for i in choices if i in ends), 0) or next(
                (i for i in choices if tokens[i - 1][0] in ".!?"), stop
            )
        yield text[tokens[start].start():tokens[stop - 1].end()]
        if stop == len(tokens):
            break
        start = stop - overlap


def chunk_sections(
    sections: Iterable[Section], target: int = 500, overlap: int = 75
) -> Iterator[DocumentChunk]:
    if not 0 <= overlap < target:
        raise ValueError("Require 0 <= overlap < target")
    for ordinal, part in enumerate(sections):
        for index, body in enumerate(_windows(part.text, target, overlap)):
            key = json.dumps([part.doc_id, part.page, part.section, ordinal, index, body])
            yield DocumentChunk(
                chunk_id=str(uuid5(NAMESPACE_URL, key)), doc_id=part.doc_id,
                title=part.title, section=part.section, page_start=part.page,
                page_end=part.page, text=body,
            )

