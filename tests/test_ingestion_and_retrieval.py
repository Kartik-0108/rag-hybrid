from pathlib import Path

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
from qdrant_client import QdrantClient

from app.ingestion.chunker import chunk_sections
from app.ingestion.ingest import ingest, read_chunks
from app.ingestion.loader import Section, load_sections
from app.ingestion.schemas import DocumentChunk
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.dense import QdrantDenseRetriever


def test_markdown_round_trip(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "manual.md").write_text(
        "# Manual\nIntro\n## Access\nUsers\n<!-- pagebreak -->\nAdmins",
        encoding="utf-8",
    )
    output = tmp_path / "processed" / "chunks.jsonl"
    assert ingest(raw, output) == 3
    first = read_chunks(output)
    ingest(raw, output)
    assert first == read_chunks(output)
    assert len({c.chunk_id for c in first}) == 3
    assert all(c.doc_id == "manual" and c.title == "Manual" for c in first)
    assert [(c.section, c.page_start, c.page_end) for c in first] == [
        ("Manual", 1, 1), ("Access", 1, 1), ("Access", 2, 2)
    ]
    assert first[-1].text == "Admins"


def test_pdf_preserves_physical_page_numbers(tmp_path: Path) -> None:
    path = tmp_path / "guide.pdf"
    writer = PdfWriter()
    writer.add_metadata({"/Title": "Team guide"})
    writer.add_blank_page(width=200, height=200)
    page = writer.add_blank_page(width=200, height=200)
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})
    })
    stream = DecodedStreamObject()
    stream.set_data(b"BT /F1 12 Tf 5 150 Td (ACCESS) Tj 0 -20 Td (Staff only) Tj ET")
    page[NameObject("/Contents")] = stream
    writer.write(path)
    chunk, = chunk_sections(load_sections(path))
    assert chunk.page_start == chunk.page_end == 2
    assert chunk.title == "Team guide"
    assert chunk.section == "ACCESS"
    assert "Staff only" in chunk.text


def test_paragraph_boundaries_overlap_and_repeated_windows() -> None:
    section = Section("doc", "Guide", "Scope", 1, "one two three four\n\nfive six seven eight")
    chunks = list(chunk_sections([section], target=5, overlap=1))
    assert chunks[0].text == "one two three four"
    assert chunks[1].text.split() == ["four", "five", "six", "seven", "eight"]
    repeated = Section("doc", "Guide", "Scope", 2, "word " * 925)
    windows = list(chunk_sections([repeated]))
    assert [len(c.text.split()) for c in windows] == [500, 500]
    assert windows[0].chunk_id != windows[1].chunk_id
    with pytest.raises(ValueError):
        list(chunk_sections([section], target=5, overlap=5))


@pytest.fixture
def corpus() -> list[DocumentChunk]:
    return list(chunk_sections([
        Section("guide", "Guide", "Notes", i, body)
        for i, body in enumerate(["Password changes", "Audit LOG-17", "Backups"], 1)
    ]))


def test_bm25(corpus: list[DocumentChunk]) -> None:
    retrieve = BM25Retriever(corpus)
    assert retrieve("log-17", 1) == [corpus[1]]
    assert retrieve("unknown", 10) == []
    assert retrieve("audit", 0) == []


class FakeEmbedder:
    def documents(self, texts: list[str]) -> list[list[float]]:
        return [self.query(t) for t in texts]

    def query(self, question: str) -> list[float]:
        return [1.0, 0.0] if "audit" in question.lower() else [0.0, 1.0]


def test_qdrant_persistence(tmp_path: Path, corpus: list[DocumentChunk]) -> None:
    client = QdrantClient(path=str(tmp_path))
    try:
        dense = QdrantDenseRetriever(client, FakeEmbedder(), "test")
        dense.index(corpus)
        dense.index(corpus)
        assert client.count("test").count == 3
    finally:
        client.close()
    client = QdrantClient(path=str(tmp_path))
    try:
        dense = QdrantDenseRetriever(client, FakeEmbedder(), "test")
        assert dense("audit", 1) == [corpus[1]]
    finally:
        client.close()


def test_bm25_zero_idf_match(corpus: list[DocumentChunk]) -> None:
    retrieve = BM25Retriever(corpus[:2])
    assert retrieve("audit", 5) == [corpus[1]]
