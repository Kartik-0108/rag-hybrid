import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.config import Settings
from app.ingestion.schemas import DocumentChunk, GoldEvalItem
from eval.run_eval import evaluate, metrics, run_eval


def chunk(index: int, doc: str = "guide", text: str = "other") -> DocumentChunk:
    return DocumentChunk(
        chunk_id=str(index), doc_id=doc, title="Guide", section="Review",
        page_start=3, page_end=4, text=text,
    )


GOLD = GoldEvalItem(
    question="Who reviews?", expected_doc="guide", expected_page=4,
    supporting_quote="a second reviewer", answerable=True,
)
UNKNOWN = GoldEvalItem(
    question="Unknown?", expected_doc=None, expected_page=None,
    supporting_quote=None, answerable=False,
)


def test_cutoffs_and_misses() -> None:
    result = metrics([1, 5, 6, 10, 11, None])
    assert result["recall@5"] == pytest.approx(2 / 6)
    assert result["recall@10"] == pytest.approx(4 / 6)
    assert result["mrr@10"] == pytest.approx((1 + 1/5 + 1/6 + 1/10) / 6)


def test_first_page_and_quote_ranks() -> None:
    def retrieve(question: str, top_k: int) -> list[DocumentChunk]:
        assert question == GOLD.question
        assert top_k == 10
        return [
            chunk(1, "wrong", "a second reviewer"),
            chunk(2), chunk(3), chunk(4), chunk(5),
            chunk(6, text="Ask A SECOND\nreviewer for help."),
            chunk(7, text="a second reviewer"),
        ]

    report = evaluate([GOLD, UNKNOWN], retrieve)
    assert report["answerable_count"] == report["unanswerable_count"] == 1
    assert report["page"] == {"recall@5": 1, "recall@10": 1, "mrr@10": 0.5}
    assert report["quote"] == {"recall@5": 0, "recall@10": 1, "mrr@10": 1/6}


def test_wrong_page_and_empty_results() -> None:
    wrong = chunk(1, text="a second reviewer").model_copy(update={"page_end": 3})
    for results in ([], [wrong]):
        report = evaluate([GOLD], lambda question, k: results)
        assert report["page"] == report["quote"] == {
            "recall@5": 0, "recall@10": 0, "mrr@10": 0,
        }


def test_no_answerable_questions() -> None:
    report = evaluate([UNKNOWN], lambda question, k: pytest.fail("unexpected call"))
    assert report["unanswerable_count"] == 1
    assert report["page"] == report["quote"] == {
        "recall@5": None, "recall@10": None, "mrr@10": None,
    }


def test_json_report(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset.json"
    dataset.write_text(json.dumps([GOLD.model_dump(), UNKNOWN.model_dump()]), encoding="utf-8")
    settings = Settings(eval_dataset_path=dataset, eval_reports_dir=tmp_path / "reports")
    path = run_eval(lambda question, k: [chunk(1)], settings)
    assert path.parent == settings.eval_reports_dir
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["unanswerable_count"] == 1
    assert report["page"]["recall@5"] == 1
    assert report["quote"]["recall@5"] == 0


def test_invalid_evidence_and_page_range() -> None:
    with pytest.raises(ValidationError):
        GoldEvalItem.model_validate({**GOLD.model_dump(), "supporting_quote": None})
    with pytest.raises(ValidationError):
        DocumentChunk.model_validate({**chunk(1).model_dump(), "page_end": 2})
