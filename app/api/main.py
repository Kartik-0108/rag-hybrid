import asyncio
import json
import logging
import re
from collections.abc import AsyncIterator
from contextlib import aclosing, asynccontextmanager
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, ConfigDict, Field
from pypdf.errors import PdfReadError

try:
    from fastapi.sse import EventSourceResponse, ServerSentEvent
except ImportError:  # Older FastAPI installations.
    EventSourceResponse = None

from app.api.index import DocumentInfo, Index
from app.api.streaming import query_events
from app.config import Settings
from app.generation.citation_verifier import Answer, abstain
from app.generation.excerpts import LocalExcerpt
from app.generation.grounded import generate
from app.generation.llm import LLM, ProviderClient
from app.generation.query_rewriter import HISTORY_LIMIT, rewrite_query
from app.generation.study import StudyRequest, StudyResult, generate_study
from app.generation.summary import summarize, summary_target
from app.ingestion.ingest import read_chunks
from app.progress import StageClock, stage, stage_clock
from app.retrieval.pipeline import Mode
from app.storage.analytics import Analytics, Feedback, QueryMetric, benchmarks
from app.storage.chat_store import ChatStore, Conversation, History, TimedAnswer

logger = logging.getLogger("uvicorn.error")
EXCERPT_WAIT_SECONDS = 10.0
DEFAULT_TOP_K = 5


class Query(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    question: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=DEFAULT_TOP_K, ge=1, le=30)
    mode: Mode = "hybrid_rerank"
    allow_excerpt: bool = False
    summary_doc_id: str | None = Field(default=None, min_length=1)
    doc_ids: list[str] | None = None
    conversation_id: str | None = Field(default=None, min_length=1, max_length=128)


class Result(TimedAnswer):
    request_id: str
    local_excerpt: bool = False
    greeting: bool = False
    summary_title: str | None = None
    document_choices: list[DocumentInfo] = Field(default_factory=list)


class ConversationResult(Result):
    conversation_id: str
    message_id: int
    rewritten_query: str | None


def _overview(store: Index, doc_id: str) -> Answer:
    with store.lock:
        chunks = (store.pipeline.bm25.chunks.values() if store.pipeline is not None
                  else read_chunks(store.config.chunks_path))
        selected = [chunk for chunk in chunks if chunk.doc_id == doc_id]
    return summarize(selected)


def create_app(
    settings: Settings | None = None, index: Index | None = None, llm: LLM | None = None
) -> FastAPI:
    cfg = settings or Settings()
    store = index or Index(cfg)
    chats = ChatStore(cfg.chats_db_path)
    indexing = asyncio.Lock()
    provider = llm or ProviderClient(cfg)
    configured = llm is not None or bool(
        (cfg.openai_api_key and cfg.openai_model) if cfg.llm_provider == "openai"
        else (cfg.anthropic_api_key and cfg.anthropic_model)
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            await run_in_threadpool(store.close)

    api = FastAPI(title="Hybrid RAG", lifespan=lifespan)

    web = Path(__file__).resolve().parents[1] / "web"
    api.mount("/static", StaticFiles(directory=web), name="static")

    @api.get("/", include_in_schema=False)
    async def home() -> FileResponse:
        return FileResponse(web / "index.html", headers={"Cache-Control": "no-cache"})

    @api.get("/documents")
    async def documents() -> list[DocumentInfo]:
        return await run_in_threadpool(store.documents)

    @api.delete("/documents/{doc_id:path}")
    async def delete_document(doc_id: str) -> dict[str, bool | int | str]:
        try:
            async with indexing:
                removed = await run_in_threadpool(store.delete_document, doc_id)
        except ValueError as exc:
            raise HTTPException(422, "Invalid document ID or source") from exc
        if not removed:
            raise HTTPException(404, "Document not found")
        logger.info(json.dumps({"event": "document_deleted", "removed_chunks": removed}))
        return {"deleted": True, "doc_id": doc_id, "removed_chunks": removed}

    @api.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @api.post("/ingest")
    async def ingest(files: list[UploadFile] | None = None) -> dict[str, int | str]:
        request_id = str(uuid4())
        try:
            async with indexing:
                count = await run_in_threadpool(store.rebuild, files or [])
        except FileExistsError as exc:
            raise HTTPException(409, "Upload already exists") from exc
        except (ValueError, PdfReadError) as exc:
            raise HTTPException(422, "Check filenames, document text and upload size") from exc
        logger.info(json.dumps({"event": "ingest", "request_id": request_id, "chunks": count}))
        return {"request_id": request_id, "chunks": count}

    @api.post("/upload")
    async def upload(file: UploadFile) -> dict[str, int | str]:
        if Path(file.filename or "").suffix.lower() not in {".pdf", ".md"}:
            raise HTTPException(422, "Choose a PDF or Markdown (.md) file")
        if file.size is not None and file.size > 25 * 1024 * 1024:
            raise HTTPException(413, "File exceeds 25 MiB")
        return await ingest([file])

    @api.get("/conversations")
    async def conversations() -> list[Conversation]:
        return await run_in_threadpool(chats.list_recent)

    @api.get("/conversations/{conversation_id}")
    async def conversation(conversation_id: str) -> History:
        history = await run_in_threadpool(chats.get, conversation_id)
        if history is None:
            raise HTTPException(404, "Conversation not found")
        return history

    @api.delete("/conversations/{conversation_id}")
    async def delete_conversation(conversation_id: str) -> dict[str, bool]:
        if not await run_in_threadpool(chats.delete, conversation_id):
            raise HTTPException(404, "Conversation not found")
        return {"deleted": True}

    @api.post("/study/generate")
    async def study(body: StudyRequest) -> StudyResult:
        if indexing.locked() and store.pipeline is None:
            raise HTTPException(503, "Documents are being indexed. Retry when indexing finishes.")
        query_text = body.topic
        if not query_text:
            titles = [doc["title"] for doc in await documents()
                      if body.doc_ids is None or doc["doc_id"] in body.doc_ids]
            query_text = " ".join(titles)[:1000] or "Overview and key concepts"
        candidates = await run_in_threadpool(
            store.search, query_text, DEFAULT_TOP_K, "hybrid_rerank", body.doc_ids,
        )
        result = await generate_study(body, candidates, cfg, provider if configured else None)
        logger.info(json.dumps({"event": "study", "mode": body.mode, "abstained": result.abstained,
                                "citations": len(result.citations), "local": result.local_excerpt}))
        return result

    @api.post("/messages/{message_id}/feedback")
    async def feedback(message_id: int, body: Feedback) -> Feedback:
        saved = await run_in_threadpool(chats.rate, message_id, body)
        if saved is None:
            raise HTTPException(404, "Assistant message not found")
        return saved

    @api.get("/analytics/summary")
    async def analytics_summary() -> Analytics:
        summary = await run_in_threadpool(chats.analytics)
        summary.benchmarks = await run_in_threadpool(benchmarks, cfg.eval_reports_dir)
        return summary

    @api.post("/query")
    async def query(body: Query) -> ConversationResult | Result:
        start = perf_counter()
        chat_id = None if body.conversation_id == "new" else body.conversation_id
        history = None
        if chat_id is not None:
            history = await run_in_threadpool(chats.get, chat_id, limit=HISTORY_LIMIT)
            if history is None:
                raise HTTPException(404, "Conversation not found")
            if "doc_ids" not in body.model_fields_set:
                body.doc_ids = history.doc_ids

        greeting = bool(re.fullmatch(r"(?:hi|hello|hey)(?: there)?[.!?\s]*", body.question, re.I))
        rewritten = None
        if history and history.messages and not greeting and summary_target(body.question) is None:
            stage("rewriting")
            rewrite_start = perf_counter()
            search_query = await rewrite_query(
                body.question, history.messages, provider if configured else None
            )
            if search_query != body.question:
                rewritten = search_query
            rewrite_ms = (perf_counter() - rewrite_start) * 1000
        else:
            rewrite_ms = None

        clock = StageClock()
        handle = stage_clock.set(clock)
        try:
            result = await answer_query(body, greeting, rewritten)
        finally:
            clock.mark(None)
            stage_clock.reset(handle)
        if rewrite_ms is not None:
            result.timings["rewrite_ms"] = rewrite_ms
        if history:
            result.timings["total_ms"] = (perf_counter() - start) * 1000
        metric = QueryMetric(
            mode=body.mode, total_ms=result.timings["total_ms"],
            retrieval_ms=clock.elapsed.get("retrieving", 0.0),
            rerank_ms=clock.elapsed.get("reranking", 0.0),
            generation_ms=clock.elapsed.get("generating", 0.0),
            abstained=result.abstained, citation_count=len(result.citations),
            doc_scope_count=1 if body.summary_doc_id else len(set(body.doc_ids or [])),
        )
        if body.conversation_id is None:
            await run_in_threadpool(chats.record_metric, metric)
            return result
        try:
            saved_id, message_id = await run_in_threadpool(
                chats.save_exchange, chat_id, body.question, body.doc_ids, result, rewritten,
                metric=metric,
                request_metadata=body.model_dump(exclude={"question", "conversation_id"}),
            )
        except KeyError as exc:
            raise HTTPException(404, "Conversation was deleted") from exc
        return ConversationResult(**result.model_dump(), conversation_id=saved_id, message_id=message_id,
                                  rewritten_query=rewritten)

    if EventSourceResponse is not None:
        @api.post("/query/stream", response_class=EventSourceResponse)
        async def query_stream(body: Query) -> AsyncIterator[ServerSentEvent]:
            async with aclosing(query_events(lambda: query(body))) as events:
                async for name, data in events:
                    yield ServerSentEvent(event=name, data=data)
    else:
        @api.post("/query/stream")
        async def legacy_stream(body: Query) -> StreamingResponse:
            async def frames() -> AsyncIterator[str]:
                async with aclosing(query_events(lambda: query(body))) as events:
                    async for name, data in events:
                        yield f"event: {name}\ndata: {json.dumps(data)}\n\n"

            return StreamingResponse(frames(), media_type="text/event-stream",
                                     headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    async def answer_query(body: Query, greeting: bool, rewritten: str | None) -> Result:
        start = perf_counter()
        request_id = str(uuid4())
        if greeting:
            reply = Result(
                answer="Hi! What would you like to know about your documents?",
                greeting=True, citations=[], warnings=[], abstained=False, request_id=request_id,
                timings={"retrieval_ms": 0, "generation_and_verification_ms": 0,
                         "total_ms": (perf_counter() - start) * 1000},
            )
            logger.info(json.dumps({"event": "greeting", "request_id": request_id}))
            return reply
        if indexing.locked() and store.pipeline is None:
            raise HTTPException(503, "Documents are being indexed. Retry when indexing finishes.")
        target = summary_target(body.question)
        if body.summary_doc_id and target is None:
            raise HTTPException(422, "Choose a document only for a summary request.")
        if target is not None:
            docs = await documents()
            if body.doc_ids is not None:
                docs = [doc for doc in docs if doc["doc_id"] in body.doc_ids]
                if not docs:
                    raise HTTPException(404, "No selected documents are indexed.")
            if body.summary_doc_id:
                matches = [d for d in docs if d["doc_id"] == body.summary_doc_id]
                if not matches:
                    raise HTTPException(404, "This document is no longer indexed. Refresh the library.")
            else:
                name = target.casefold().removesuffix(".pdf").removesuffix(".md")
                matches = [d for d in docs if not target or name in
                           (d["doc_id"].casefold(), d["title"].casefold())]
            if not target or matches:
                if not docs:
                    raise HTTPException(409, "Upload a PDF or Markdown file to summarize it.")
                if len(matches) != 1:
                    return Result(
                        answer="Which document would you like me to summarize?",
                        document_choices=matches, citations=[], abstained=False, warnings=[],
                        request_id=request_id, timings={"total_ms": (perf_counter() - start) * 1000},
                    )
                doc = matches[0]
                stage("retrieving")
                summary = await run_in_threadpool(_overview, store, doc["doc_id"])
                elapsed = (perf_counter() - start) * 1000
                logger.info(json.dumps({"event": "summary", "request_id": request_id,
                                        "total_ms": elapsed, "abstained": summary.abstained}))
                return Result(**summary.model_dump(), request_id=request_id,
                              summary_title=doc["title"], local_excerpt=True,
                              timings={"total_ms": elapsed})
        stage("retrieving")
        candidates = await run_in_threadpool(
            store.search, rewritten or body.question, body.top_k, body.mode, body.doc_ids
        )
        retrieved = perf_counter()
        local = body.allow_excerpt and not configured
        if local:
            answer = await generate(body.question, candidates, LocalExcerpt(rewritten), cfg)
        else:
            # Only clients that accept excerpts opt into a shorter provider deadline.
            try:
                async with asyncio.timeout(EXCERPT_WAIT_SECONDS if body.allow_excerpt else None):
                    answer = await generate(body.question, candidates, provider, cfg)
            except TimeoutError:
                answer = abstain("provider_timeout")
            if body.allow_excerpt and answer.abstained and any(
                code in {"provider_timeout", "provider_connection_failed", "provider_http_429",
                         "provider_http_408"} or code.startswith("provider_http_5")
                for code in answer.warnings
            ):
                # Reuse only the scoped candidates. All evidence and citation gates still apply.
                excerpt = await generate(body.question, candidates, LocalExcerpt(rewritten), cfg)
                if not excerpt.abstained:
                    excerpt.warnings = answer.warnings
                    answer = excerpt
                    local = True
        end = perf_counter()
        timings = {
            "retrieval_ms": (retrieved - start) * 1000,
            "generation_and_verification_ms": (end - retrieved) * 1000,
            "total_ms": (end - start) * 1000,
        }
        logger.info(json.dumps({
            "event": "query", "request_id": request_id, "mode": body.mode,
            "timings": timings, "abstained": answer.abstained,
            "local_excerpt": local, "warnings": answer.warnings,
        }))
        return Result(**answer.model_dump(), timings=timings, request_id=request_id, local_excerpt=local)

    return api


app = create_app()

