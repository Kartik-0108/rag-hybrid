"""Content-free query measurements, assistant feedback and retrieval benchmarks."""

import json
import math
import sqlite3
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

METRIC_SCHEMA = """
CREATE TABLE IF NOT EXISTS query_metrics (
    id INTEGER PRIMARY KEY, mode TEXT NOT NULL, total_ms REAL NOT NULL,
    retrieval_ms REAL NOT NULL, rerank_ms REAL NOT NULL, generation_ms REAL NOT NULL,
    abstained INTEGER NOT NULL, citation_count INTEGER NOT NULL,
    doc_scope_count INTEGER NOT NULL, created_at TEXT NOT NULL
);
"""
FEEDBACK_SCHEMA = """
CREATE TABLE IF NOT EXISTS message_feedback (
    id INTEGER PRIMARY KEY,
    message_id INTEGER NOT NULL UNIQUE REFERENCES messages(id) ON DELETE CASCADE,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    rating TEXT NOT NULL CHECK (rating IN ('up','down')),
    comment TEXT, created_at TEXT NOT NULL
);
"""


class Feedback(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    rating: Literal["up", "down"]
    comment: str | None = Field(None, max_length=2000)
    conversation_id: str | None = None


class QueryMetric(BaseModel):
    mode: str
    total_ms: float
    retrieval_ms: float
    rerank_ms: float
    generation_ms: float
    abstained: bool
    citation_count: int
    doc_scope_count: int
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())

    def insert(self, db: sqlite3.Connection) -> None:
        db.execute(
            "INSERT INTO query_metrics (mode,total_ms,retrieval_ms,rerank_ms,generation_ms,"
            "abstained,citation_count,doc_scope_count,created_at) VALUES "
            "(:mode,:total_ms,:retrieval_ms,:rerank_ms,:generation_ms,:abstained,"
            ":citation_count,:doc_scope_count,:created_at)", self.model_dump(),
        )


class Benchmark(BaseModel):
    retriever: Literal["bm25", "dense", "hybrid", "hybrid_rerank"]
    page: dict[str, float | None]
    quote: dict[str, float | None]
    answerable_count: int | None = None
    unanswerable_count: int | None = None
    chunk_count: int | None = None


def benchmarks(directory: Path) -> list[Benchmark]:
    """Match run_eval's UTC filename order. Exclude sample runs and question text."""
    rows = []
    for mode in ("bm25", "dense", "hybrid", "hybrid_rerank"):
        for path in sorted(directory.glob(f"{mode}-*.json"), reverse=True):
            try:
                raw = json.loads(path.read_bytes())
                if not isinstance(raw, dict) or raw.get("sample") or raw.get("retriever") != mode:
                    continue
                row = Benchmark.model_validate(raw)
                if not all(key in group and (group[key] is None or 0 <= group[key] <= 1)
                           for group in (row.page, row.quote)
                           for key in ("recall@5", "recall@10", "mrr@10")):
                    continue
            except (ValueError, OSError):
                continue
            rows.append(row)
            break
    return rows


class Analytics(BaseModel):
    total_queries: int
    p50_ms: float
    p95_ms: float
    abstention_rate: float
    feedback_up: int
    feedback_down: int
    mode_breakdown: dict[str, int]
    benchmarks: list[Benchmark] = Field(default_factory=list)


def summarize_metrics(db: sqlite3.Connection) -> Analytics:
    times: list[float] = []
    modes: Counter[str] = Counter()
    abstained = 0
    for mode, elapsed, skipped in db.execute(
        "SELECT mode,total_ms,abstained FROM query_metrics ORDER BY total_ms"
    ):
        times.append(elapsed)
        modes[mode] += 1
        abstained += skipped
    votes = dict(db.execute("SELECT rating,COUNT(*) FROM message_feedback GROUP BY rating"))

    def percentile(p: float) -> float:
        if not times:
            return 0.0
        position = p * (len(times) - 1)
        lower = math.floor(position)
        return times[lower] + (times[math.ceil(position)] - times[lower]) * (position - lower)

    return Analytics(
        total_queries=len(times), p50_ms=percentile(.50), p95_ms=percentile(.95),
        abstention_rate=abstained / len(times) if times else 0.0,
        feedback_up=votes.get("up", 0), feedback_down=votes.get("down", 0),
        mode_breakdown=dict(modes),
    )
