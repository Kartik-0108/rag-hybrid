import asyncio
import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from app.config import Settings
from app.ingestion.schemas import DocumentChunk, GoldEvalItem
from app.retrieval import embedding, pipeline
from eval import run_generation_smoke as smoke


class FakeEmbedder:
    def documents(self, texts: list[str]) -> list[list[float]]:
        return [self.query(text) for text in texts]

    def query(self, question: str) -> list[float]:
        return [1.0, 0.0]


class FakeReranker:
    def rank(
        self, question: str, chunks: Sequence[DocumentChunk]
    ) -> list[tuple[DocumentChunk, float]]:
        return [(chunk, 1.0) for chunk in chunks]


@pytest.fixture
def config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    cfg = Settings(
        eval_dataset_path=tmp_path / "gold.json", chunks_path=tmp_path / "chunks.jsonl",
        eval_reports_dir=tmp_path / "reports", qdrant_path=tmp_path / "q",
        min_rerank_score=0, openai_api_key=None, openai_model=None, llm_provider="openai",
    )
    chunk = DocumentChunk(
        chunk_id="a14376a4-decc-40ae-83d7-00dc22085a39", doc_id="manual",
        page_start=2, page_end=2, section="Limits", title="Guide",
        text="Audit logs are stored for ninety days.",
    )
    cfg.chunks_path.write_text(chunk.model_dump_json(), encoding="utf-8")
    positives = [
        GoldEvalItem(question=question, answerable=True, expected_doc="manual",
                     expected_page=2, supporting_quote=chunk.text)
        for question in ("Audit logs?", "How are logs stored?", "Missing evidence?", "Fourth item?")
    ]
    negatives = [
        GoldEvalItem(question=question, answerable=False, expected_doc=None,
                     expected_page=None, supporting_quote=None)
        for question in ("Audit logs budget?", "Salary?", "Address?", "Founder?", "Team size?")
    ]
    cfg.eval_dataset_path.write_text(
        json.dumps([item.model_dump() for item in positives + negatives]), encoding="utf-8"
    )
    monkeypatch.setattr(embedding, "FastEmbedder", lambda cfg: FakeEmbedder())
    monkeypatch.setattr(pipeline, "CrossEncoderReranker", lambda cfg: FakeReranker())
    return cfg


def test_mock_cli_tracks_passes_and_missed_abstentions(
    config: Settings, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(smoke, "Settings", lambda: config)
    monkeypatch.setattr(smoke, "ProviderClient", lambda cfg: pytest.fail("unexpected live LLM"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    smoke.main(["--mode", "mock"])
    path, = config.eval_reports_dir.glob("generation-smoke-*.json")
    assert json.loads(capsys.readouterr().out)["report"] == str(path)
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["mode"] == "mock" and report["retriever"] == "hybrid_rerank"
    assert report["answerable_count"] == 3 and report["unanswerable_count"] == 5
    assert report["verified_count"] == 2
    assert report["abstention_count"] == 4
    assert report["answerable_citation_pass_rate"] == pytest.approx(2 / 3)
    assert report["unanswerable_abstention_rate"] == 0.8
    rows = report["results"]
    assert len(rows) == 8 and all(row["latency_ms"] >= 0 for row in rows)
    assert "[1]" in rows[0]["answer"] and rows[0]["citation_verified"]
    assert rows[0]["citations"][0]["doc_id"] == "manual"
    assert rows[2]["abstained"] and not rows[2]["citation_verified"]
    assert not rows[3]["abstained"] and not rows[3]["answerable"]
    assert rows[-1]["warnings"] == ["insufficient_evidence"]


@pytest.mark.parametrize("failure", ["bad_citation", "unavailable"])
def test_provider_and_verifier_errors_do_not_earn_credit(
    config: Settings, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    async def bad_completion(self: smoke.ExtractiveMock, system: str, prompt: str) -> str:
        if failure == "unavailable":
            raise RuntimeError("Provider unavailable")
        return '{"answer":"Audit logs [9].","citations":[]}'

    monkeypatch.setattr(smoke.ExtractiveMock, "complete", bad_completion)
    path = asyncio.run(smoke.run_smoke("mock", config))
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["answerable_citation_pass_rate"] == 0
    assert report["unanswerable_abstention_rate"] == 0
    assert all(row["abstained"] and row["warnings"] for row in report["results"])


def test_live_without_credentials_fails_early(config: Settings) -> None:
    with pytest.raises(ValueError, match="API key"):
        asyncio.run(smoke.run_smoke("live", config))
    assert not config.eval_reports_dir.exists()

