import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, ConfigDict, Field
from pypdf.errors import PdfReadError

from app.api.index import DocumentInfo, Index
from app.config import Settings
from app.generation.citation_verifier import Answer
from app.generation.excerpts import LocalExcerpt
from app.generation.grounded import generate
from app.generation.llm import LLM, ProviderClient
from app.retrieval.pipeline import Mode

logger = logging.getLogger("uvicorn.error")


class Query(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    question: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=30)
    mode: Mode = "hybrid_rerank"
    allow_excerpt: bool = False


class Result(Answer):
    request_id: str
    timings: dict[str, float]
    local_excerpt: bool = False


def create_app(
    settings: Settings | None = None, index: Index | None = None, llm: LLM | None = None
) -> FastAPI:
    cfg = settings or Settings()
    store = index or Index(cfg)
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

    @api.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @api.post("/ingest")
    async def ingest(files: list[UploadFile] | None = None) -> dict[str, int | str]:
        request_id = str(uuid4())
        try:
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

    @api.post("/query")
    async def query(body: Query) -> Result:
        start = perf_counter()
        request_id = str(uuid4())
        candidates = await run_in_threadpool(store.search, body.question, body.top_k, body.mode)
        retrieved = perf_counter()
        local = body.allow_excerpt and not configured
        answer = await generate(body.question, candidates, LocalExcerpt() if local else provider, cfg)
        end = perf_counter()
        timings = {
            "retrieval_ms": (retrieved - start) * 1000,
            "generation_and_verification_ms": (end - retrieved) * 1000,
            "total_ms": (end - start) * 1000,
        }
        logger.info(json.dumps({
            "event": "query", "request_id": request_id, "mode": body.mode,
            "timings": timings, "abstained": answer.abstained,
        }))
        return Result(**answer.model_dump(), timings=timings, request_id=request_id, local_excerpt=local)

    return api


app = create_app()

