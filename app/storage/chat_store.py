"""SQLite chat history. Use one short-lived connection per worker operation."""

import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from app.generation.citation_verifier import Answer, Citation
from app.storage.analytics import (
    FEEDBACK_SCHEMA, METRIC_SCHEMA, Analytics, Feedback, QueryMetric, summarize_metrics,
)


class TimedAnswer(Answer):
    timings: dict[str, float]


class Conversation(BaseModel):
    id: str
    title: str
    doc_ids: list[str] | None
    created_at: str
    updated_at: str


class Message(BaseModel):
    id: int
    conversation_id: str
    role: Literal["user", "assistant"]
    content: str
    rewritten_query: str | None
    citations: list[Citation]
    warnings: list[str]
    abstained: bool
    timings: dict[str, float]
    created_at: str
    metadata: dict[str, object] = Field(default_factory=dict)
    feedback: Feedback | None = None


class History(Conversation):
    messages: list[Message]


_SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY, title TEXT NOT NULL, doc_ids_json TEXT NOT NULL,
    created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user','assistant')),
    content TEXT NOT NULL, rewritten_query TEXT,
    citations_json TEXT NOT NULL DEFAULT '[]', warnings_json TEXT NOT NULL DEFAULT '[]',
    abstained INTEGER NOT NULL DEFAULT 0, timings_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL, metadata_json TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS chat_order ON messages(conversation_id, id);
CREATE INDEX IF NOT EXISTS recent_chats ON conversations(updated_at DESC);
"""


def _decode(row: sqlite3.Row) -> dict[str, object]:
    return {key.removesuffix("_json"): json.loads(row[key]) if key.endswith("_json") else row[key]
            for key in row.keys()}


class ChatStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._pending = path.with_name(path.name + ".metrics")
        self._initializing = Lock()
        self._ready = False

    def _initialize(self, db: sqlite3.Connection) -> None:
        with self._initializing:
            if self._ready:
                return
            db.executescript(_SCHEMA + METRIC_SCHEMA + FEEDBACK_SCHEMA)
            if self._pending.exists():
                # Move early stateless metrics atomically, including after a restart.
                db.execute("ATTACH DATABASE ? AS pending", (str(self._pending),))
                with db:
                    db.execute("BEGIN IMMEDIATE")
                    db.execute("INSERT INTO main.query_metrics SELECT NULL,mode,total_ms,"
                               "retrieval_ms,rerank_ms,generation_ms,abstained,citation_count,"
                               "doc_scope_count,created_at FROM pending.query_metrics")
                    db.execute("DELETE FROM pending.query_metrics")
                db.execute("DETACH DATABASE pending")
            self._ready = True

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys = ON")
            self._initialize(db)
            with db:
                yield db

    def record_metric(self, metric: QueryMetric) -> None:
        # Stateless requests must not create a chat database. Keep anonymous rows
        # durable until the first regular chat or analytics connection.
        with self._initializing:
            if not self.path.exists():
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with closing(sqlite3.connect(self._pending)) as db, db:
                    db.executescript(METRIC_SCHEMA)
                    metric.insert(db)
                return
        with self._connect() as db:
            metric.insert(db)

    def analytics(self) -> Analytics:
        with self._connect() as db:
            db.execute("BEGIN")
            return summarize_metrics(db)

    def rate(self, message_id: int, feedback: Feedback) -> Feedback | None:
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT conversation_id FROM messages WHERE id=? AND role='assistant'",
                             (message_id,)).fetchone()
            if not row or (feedback.conversation_id is not None and feedback.conversation_id != row[0]):
                return None
            db.execute(
                "INSERT INTO message_feedback (message_id,conversation_id,rating,comment,created_at) "
                "VALUES (?,?,?,?,?) ON CONFLICT(message_id) DO UPDATE SET rating=excluded.rating,"
                "comment=excluded.comment,created_at=excluded.created_at",
                (message_id, row[0], feedback.rating, feedback.comment, datetime.now(UTC).isoformat()),
            )
            return feedback.model_copy(update={"conversation_id": row[0]})

    def list_recent(self) -> list[Conversation]:
        with self._connect() as db:
            rows = db.execute("SELECT * FROM conversations ORDER BY updated_at DESC, rowid DESC")
            return [Conversation.model_validate(_decode(row)) for row in rows]

    def get(self, conversation_id: str, *, limit: int | None = None) -> History | None:
        with self._connect() as db:
            db.execute("BEGIN")
            row = db.execute("SELECT * FROM conversations WHERE id = ?", (conversation_id,)).fetchone()
            if row is None:
                return None
            rows = db.execute(
                "SELECT * FROM messages WHERE conversation_id = ? ORDER BY id DESC LIMIT ?",
                (conversation_id, -1 if limit is None else limit),
            )
            messages = [Message.model_validate(_decode(message)) for message in rows]
            if limit is None:
                votes = {m: Feedback(rating=r, comment=c, conversation_id=conversation_id)
                         for m, r, c in db.execute(
                             "SELECT message_id,rating,comment FROM message_feedback "
                             "WHERE conversation_id=?", (conversation_id,))}
                for message in messages:
                    message.feedback = votes.get(message.id)
            return History.model_validate({**_decode(row), "messages": messages[::-1]})

    def save_turn(
        self, conversation_id: str | None, question: str, doc_ids: list[str] | None,
        response: TimedAnswer, rewritten_query: str | None = None,
        *, request_metadata: dict[str, object] | None = None,
    ) -> str:
        return self.save_exchange(conversation_id, question, doc_ids, response, rewritten_query,
                                  request_metadata=request_metadata)[0]

    def save_exchange(
        self, conversation_id: str | None, question: str, doc_ids: list[str] | None,
        response: TimedAnswer, rewritten_query: str | None = None,
        *, request_metadata: dict[str, object] | None = None, metric: QueryMetric | None = None,
    ) -> tuple[str, int]:
        """Create on first successful turn. Commit the scope and both messages together."""
        metadata = response.model_dump(
            mode="json", exclude={"answer", "citations", "warnings", "abstained", "timings"}
        )
        citations = [c.model_dump() for c in response.citations]
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            now = datetime.now(UTC).isoformat(timespec="microseconds")
            scope = json.dumps(doc_ids)
            if conversation_id is None:
                conversation_id = str(uuid4())
                title = " ".join(question.split())
                if len(title) > 64:
                    title = title[:63].rstrip() + "…"
                db.execute(
                    "INSERT INTO conversations (id,title,doc_ids_json,created_at,updated_at) "
                    "VALUES (?,?,?,?,?)", (conversation_id, title, scope, now, now),
                )
            elif not db.execute(
                "UPDATE conversations SET doc_ids_json = ?, updated_at = ? WHERE id = ?",
                (scope, now, conversation_id),
            ).rowcount:
                raise KeyError(conversation_id)
            db.execute(
                "INSERT INTO messages (conversation_id,role,content,rewritten_query,created_at,"
                "metadata_json) VALUES (?,'user',?,?,?,?)",
                (conversation_id, question, rewritten_query, now, json.dumps(request_metadata or {})),
            )
            cursor = db.execute(
                "INSERT INTO messages (conversation_id,role,content,citations_json,warnings_json,"
                "abstained,timings_json,created_at,metadata_json) VALUES (?,'assistant',?,?,?,?,?,?,?)",
                (conversation_id, response.answer, json.dumps(citations), json.dumps(response.warnings),
                 response.abstained, json.dumps(response.timings), now, json.dumps(metadata)),
            )
            assert cursor.lastrowid is not None
            message_id = cursor.lastrowid
            if metric is not None:
                metric.insert(db)
        return conversation_id, message_id

    def delete(self, conversation_id: str) -> bool:
        with self._connect() as db:
            return bool(db.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,)).rowcount)
