"""Request-local progress hooks shared by asyncio and thread-pool stages."""

from collections.abc import Callable
from contextvars import ContextVar
from typing import Literal

Stage = Literal["rewriting", "retrieving", "reranking", "generating", "verifying"]
Sink = Callable[[str, dict[str, object]], None]
progress: ContextVar[Sink | None] = ContextVar("query_progress", default=None)


def stage(name: Stage) -> None:
    if emit := progress.get():
        emit("stage", {"stage": name})


def token(text: str) -> None:
    if text and (emit := progress.get()):
        emit("token", {"text": text})
