"""Request-local progress hooks shared by asyncio and thread-pool stages."""

from collections.abc import Callable
from contextvars import ContextVar
from time import perf_counter
from typing import Literal

Stage = Literal["rewriting", "retrieving", "reranking", "generating", "verifying"]
Sink = Callable[[str, dict[str, object]], None]
progress: ContextVar[Sink | None] = ContextVar("query_progress", default=None)


class StageClock:
    """Track elapsed stage time, including repeat attempts in the same query."""

    def __init__(self) -> None:
        self.elapsed: dict[Stage, float] = {}
        self.current: Stage | None = None
        self.start = perf_counter()

    def mark(self, name: Stage | None) -> None:
        now = perf_counter()
        if self.current:
            previous = self.elapsed.get(self.current, 0.0)
            self.elapsed[self.current] = previous + (now - self.start) * 1000
        self.current, self.start = name, now


stage_clock: ContextVar[StageClock | None] = ContextVar("stage_clock", default=None)


def stage(name: Stage) -> None:
    if clock := stage_clock.get():
        clock.mark(name)
    if emit := progress.get():
        emit("stage", {"stage": name})


def token(text: str) -> None:
    if text and (emit := progress.get()):
        emit("token", {"text": text})
