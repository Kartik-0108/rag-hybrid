from pathlib import Path

from fastapi.testclient import TestClient

from app.api.main import create_app
from app.config import Settings
from app.generation.summary import summary_target
from app.ingestion.schemas import DocumentChunk


def test_summary_choices_and_source_isolation(tmp_path: Path) -> None:
    path = tmp_path / "chunks.jsonl"
    cfg = Settings(_env_file=None, chunks_path=path)
    chunks = [
        DocumentChunk(chunk_id=str(i), doc_id=doc, title=doc.title(), section="Overview",
                      page_start=i, page_end=i, text=text)
        for i, (doc, text) in enumerate([
            ("notes", "The exam covers developing applications on AWS."),
            ("notes", "Secure application code and data."),
            ("manual", "Caches can reuse a response to save bandwidth."),
        ], 1)
    ]
    with TestClient(create_app(cfg)) as client:
        body = {"question": "summarize the pdf"}
        assert client.post("/query", json=body).status_code == 409
        path.write_text("\n".join(c.model_dump_json() for c in chunks), encoding="utf-8")
        choices = client.post("/query", json=body).json()
        assert not choices["abstained"] and not choices["citations"]
        assert {d["doc_id"] for d in choices["document_choices"]} == {"notes", "manual"}
        selected = client.post("/query", json={**body, "summary_doc_id": "notes"}).json()
        assert selected["summary_title"] == "Notes"
        assert selected["citation_valid"] and not selected["abstained"]
        assert [c["page_start"] for c in selected["citations"]] == [1, 2]
        assert "[1]" in selected["answer"] and "[2]" in selected["answer"]
        assert "Caches" not in selected["answer"]
        assert client.post("/query", json={**body, "summary_doc_id": "../bad"}).status_code == 404
        path.write_text(chunks[-1].model_dump_json(), encoding="utf-8")
        assert client.post("/query", json=body).json()["summary_title"] == "Manual"


def test_summary_intent_preserves_normal_questions() -> None:
    assert summary_target("Could you summarise this document?") == ""
    assert summary_target("Summarize PPT Notes.pdf") == "PPT Notes.pdf"
    assert summary_target("What is a summary header?") is None
