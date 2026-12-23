import json
from pathlib import Path

import pytest

from app.config import Settings
from app.ingestion.schemas import DocumentChunk
from eval.compare_reports import MODES, compare_reports
from eval.run_eval import run_eval


def write_fixture(
    folder: Path, mode: str, date: str = "20260102", **changes: object
) -> None:
    scores = {"recall@5": 0.5, "recall@10": 1, "mrr@10": 0.55}
    report = {
        "sample": True, "retriever": mode, "dataset_sha256": "gold",
        "chunks_sha256": "corpus", "answerable_count": 2, "unanswerable_count": 1,
        "page": scores, "quote": scores, **changes,
    }
    path = folder / f"sample-{mode}-{date}T000000000000Z.json"
    path.write_text(json.dumps(report), encoding="utf-8")


@pytest.fixture
def reports(tmp_path: Path) -> Path:
    for mode in MODES:
        write_fixture(tmp_path, mode)
    return tmp_path


def test_latest_by_timestamp_and_deltas(reports: Path) -> None:
    write_fixture(
        reports, "dense", page={"recall@5": 1, "recall@10": 1, "mrr@10": 0.75},
        quote={"recall@5": 0, "recall@10": 0.5, "mrr@10": 0.05},
    )
    write_fixture(reports, "dense", "20260101", chunks_sha256="old")
    table = compare_reports(reports, sample=True)
    assert "| Dense | 1.000 (+0.500) | 1.000 (+0.000) | 0.750 (+0.200) " in table
    assert "| 0.000 (-0.500) | 0.500 (-0.500) | 0.050 (-0.500) | 1 |" in table
    assert "| Hybrid RRF |" in table and "| Hybrid + Rerank |" in table
    assert "No diagnostics" in compare_reports(reports, sample=True, show_failures=True)
    with pytest.raises(ValueError, match="No bm25 report"):
        compare_reports(reports)


@pytest.mark.parametrize("field", ["dataset_sha256", "chunks_sha256"])
def test_mismatched_inputs_rejected(reports: Path, field: str) -> None:
    write_fixture(reports, "hybrid", **{field: "different"})
    with pytest.raises(ValueError, match=field):
        compare_reports(reports, sample=True)


def test_null_metrics(reports: Path) -> None:
    empty = {"recall@5": None, "recall@10": None, "mrr@10": None}
    for mode in MODES:
        write_fixture(reports, mode, answerable_count=0, page=empty, quote=empty, misses=[])
    table = compare_reports(reports, sample=True, show_failures=True)
    assert table.count("N/A") == 24
    assert "No answerable questions" in table


def test_failures_from_saved_rankings(tmp_path: Path) -> None:
    gold = {
        "expected_doc": "guide", "expected_page": 4,
        "answerable": True, "supporting_quote": "gold evidence",
    }
    items = [dict(gold, question=q) for q in ("Wrong quote?", "Wrong | page?", "Late?")]
    dataset = tmp_path / "gold.json"
    dataset.write_text(json.dumps(items), encoding="utf-8")
    cfg = Settings(eval_dataset_path=dataset, eval_reports_dir=tmp_path)

    def retrieve(question: str, top_k: int) -> list[DocumentChunk]:
        assert top_k == 10
        chunks = [
            DocumentChunk(chunk_id=str(i), doc_id=f"other{i}", title="Test", section="S",
                          page_start=i, page_end=i + 1, text="unrelated")
            for i in range(1, 7)
        ]
        if question == "Wrong quote?":
            chunks[2] = chunks[2].model_copy(update={"doc_id": "guide"})
        if question == "Late?":
            chunks[5] = chunks[5].model_copy(update={
                "doc_id": "guide", "page_start": 4, "text": "gold evidence",
            })
        return chunks

    for mode in MODES:
        run_eval(retrieve, cfg, retriever_name=mode, corpus_hash="same")
    assert "Wrong quote?" not in compare_reports(tmp_path)
    output = compare_reports(tmp_path, show_failures=True)
    assert r"Wrong \| page? | guide p.4 | Miss@10 | Miss@10" in output
    assert "Wrong quote? | guide p.4 | 3 | Miss@10" in output
    assert "Late? | guide p.4 | 6 | 6" in output
    assert "other1 p.1-2, other2 p.2-3, other3 p.3-4" in output
    assert "other4" not in output and "gold evidence" not in output

