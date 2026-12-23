"""Prepare two public HTTP RFCs and a reviewable, unscored 30-question draft."""

import argparse
import json
import re
from pathlib import Path
from urllib.request import urlopen

from pypdf import PdfReader

from app.ingestion.schemas import GoldEvalItem

# RFC number, physical PDF page, section, question. Keep the category order
# stable so the JSON conforms to the evaluator's strict five-field schema.
EXACT = [
    (9110, 57, "8.3", "What does Content-Type tell a recipient?"),
    (9110, 59, "8.4", "What information does Content-Encoding convey?"),
    (9110, 62, "8.6", "Which unit does Content-Length use?"),
    (9110, 68, "8.8.3", "What value does the ETag response field provide?"),
    (9110, 89, "10.2.3", "What does Retry-After tell a user agent?"),
    (9110, 120, "14.3", "What does the Accept-Ranges response field advertise?"),
    (9111, 19, "5.1", "What time interval does the Age field estimate?"),
    (9111, 21, "5.2.1.1", "How does a max-age request directive constrain a cached response?"),
    (9111, 21, "5.2.1.2", "What does max-stale permit a client to accept?"),
    (9111, 22, "5.2.1.7", "What does a client request with only-if-cached?"),
]
CONCEPTUAL = [
    (9110, 72, "9.2.1", "What makes a request method essentially read-only?"),
    (9110, 73, "9.2.2", "When can repeating an identical request have the same intended effect?"),
    (9110, 79, "9.3.5", "What relationship is removed when a resource is deleted?"),
    (9110, 81, "9.3.7", "How can a client discover communication capabilities for a resource?"),
    (9110, 97, "12.1", "How can the server select a representation using client preferences?"),
    (9111, 12, "4.2", "When can a stored response still be considered fresh?"),
    (9111, 13, "4.2.2", "How can a cache estimate freshness if no explicit expiry is provided?"),
    (9111, 15, "4.3", "How can a cache check whether it can reuse a stored response?"),
    (9111, 19, "4.4", "Why might a successful write require removing cached entries?"),
    (9111, 24, "5.2.2.7", "How can a server restrict a response to a single user's cache?"),
]
# The evaluator scores the primary page. Secondary review pages are in README.
MULTI_PAGE = [
    (9110, 104, "12.5.4", "How do Accept-Language and Accept-Charset express different user preferences?"),
    (9110, 77, "9.3.4", "How does PUT differ from POST in what the server should do with the content?"),
    (9110, 98, "12.2", "Who selects a representation in reactive versus proactive negotiation?"),
    (9111, 21, "5.2.1.3", "How do min-fresh and the Age header describe different aspects of freshness?"),
    (9111, 23, "5.2.2.3", "How do must-understand and private restrict which caches can store a response?"),
]
UNANSWERABLE = [
    "What is our company's monthly CDN budget?",
    "Which employee approved our most recent proxy upgrade?",
    "What cache hit rate did our production cluster achieve last week?",
    "What is the hostname of our staging reverse proxy?",
    "When does our vendor's support contract expire?",
]


def download(raw: Path, number: int) -> Path:
    path = raw / f"rfc{number}.pdf"
    if not path.exists():
        with urlopen(f"https://www.rfc-editor.org/rfc/{path.name}", timeout=45) as response:
            content = response.read(10_000_001)
        if len(content) > 10_000_000 or not content.startswith(b"%PDF-"):
            raise ValueError(f"Unexpected PDF response for {path.name}")
        with path.open("xb") as output:
            output.write(content)
    return path


def candidate(reader: PdfReader, page: int, section: str) -> str:
    text = reader.pages[page - 1].extract_text()
    heading = re.search(rf"(?m)^{re.escape(section)}\. [^\n]*\n", text)
    # Some section headings are the last line of the preceding physical page.
    if section in {"5.2.1.1", "4.2"}:
        body = text
    elif heading:
        body = text[heading.end():]
    else:
        raise ValueError(f"Verify section {section} on page {page} before proceeding")
    if body.startswith("Argument syntax:"):
        body = body.split("\n", 2)[-1]
    body = " ".join(body.split())
    if not body or body.startswith("RFC 911"):
        raise ValueError(f"Missing body for section {section} on page {page}")
    return re.split(r"(?<=\.)\s+", body, maxsplit=1)[0]


def prepare(root: Path) -> Path:
    raw = root / "data/raw"
    target = root / "eval/dataset.json"
    if target.exists():
        target = target.with_name("dataset.draft.json")
    if target.exists():
        raise FileExistsError(f"Preserving {target}. Use --root with a fresh directory.")
    raw.mkdir(parents=True, exist_ok=True)
    readers = {n: PdfReader(download(raw, n)) for n in (9110, 9111)}
    items = [
        GoldEvalItem(
            question=question, answerable=True, expected_doc=f"rfc{number}",
            expected_page=page, supporting_quote=candidate(readers[number], page, section),
        )
        for number, page, section, question in EXACT + CONCEPTUAL + MULTI_PAGE
    ]
    items.extend(
        GoldEvalItem(question=q, answerable=False, expected_doc=None,
                     expected_page=None, supporting_quote=None)
        for q in UNANSWERABLE
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as output:
        json.dump([item.model_dump() for item in items], output, indent=2, ensure_ascii=False)
        output.write("\n")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    target = prepare(parser.parse_args().root)
    print(json.dumps({"draft": str(target), "questions": 30, "review_required": True}))


if __name__ == "__main__":
    main()
