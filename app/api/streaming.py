"""Deliver query events in order, cancelling the producer when a reader leaves."""

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import suppress

from fastapi import HTTPException
from pydantic import BaseModel

from app.progress import progress

logger = logging.getLogger("uvicorn.error")
Event = tuple[str, dict[str, object]]


async def query_events(run: Callable[[], Awaitable[BaseModel]]) -> AsyncIterator[Event]:
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[Event] = asyncio.Queue()

    def emit(name: str, data: dict[str, object]) -> None:
        # The reranker and local summaries execute in worker threads.
        loop.call_soon_threadsafe(queue.put_nowait, (name, data))

    async def produce() -> None:
        handle = progress.set(emit)
        try:
            result = (await run()).model_dump(mode="json")
            # Keep the original timings field for existing answer cards.
            if "timings" in result:
                result["timings_ms"] = result["timings"]
            emit("done", result)
        except HTTPException as exc:
            emit("error", {"message": exc.detail, "status": exc.status_code})
        except Exception as exc:
            logger.error(json.dumps({"event": "stream_error", "type": type(exc).__name__}))
            emit("error", {"message": "The query could not be completed. Please retry.", "status": 500})
        finally:
            progress.reset(handle)

    task = asyncio.create_task(produce())
    try:
        while True:
            event = await queue.get()
            yield event
            if event[0] in {"done", "error"}:
                break
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
