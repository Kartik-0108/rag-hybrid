import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


@dataclass(frozen=True)
class Section:
    doc_id: str
    title: str
    section: str
    page: int
    text: str


def _heading(line: str, pdf: bool) -> str | None:
    match = re.fullmatch(r"#{1,6}\s+(.+)", line)
    if match:
        return match[1].strip()
    if pdf and len(line) <= 90 and (
        line.isupper() or re.match(r"^\d+(?:\.\d+)*\.?\s+[A-Z]", line)
    ):
        return line
    return None


def load_sections(path: Path, doc_id: str | None = None) -> Iterator[Section]:
    """Markdown pages use form feeds or standalone HTML pagebreak comments."""
    pdf = path.suffix.lower() == ".pdf"
    if pdf:
        reader = PdfReader(path)
        title = (reader.metadata.title if reader.metadata else None) or path.stem
        pages = (page.extract_text() or "" for page in reader.pages)
    elif path.suffix.lower() in {".md", ".markdown"}:
        text = path.read_text(encoding="utf-8-sig")
        first = re.search(r"^# +(.+)$", text, re.MULTILINE)
        title = first[1].strip() if first else path.stem
        pages = iter(re.split(r"\f|(?m:^[ \t]*<!-- pagebreak -->[ \t]*$)", text))
    else:
        raise ValueError(f"Unsupported document: {path}")

    section = title
    found = False
    for number, page_text in enumerate(pages, 1):
        lines: list[str] = []
        for line in page_text.splitlines():
            heading = _heading(line.strip(), pdf)
            if heading:
                if body := "\n".join(lines).strip():
                    yield Section(doc_id or path.stem, title, section, number, body)
                    found = True
                section = heading
                lines.clear()
            lines.append(line)
        if body := "\n".join(lines).strip():
            yield Section(doc_id or path.stem, title, section, number, body)
            found = True
    if not found:
        raise ValueError(f"No extractable text: {path}")

