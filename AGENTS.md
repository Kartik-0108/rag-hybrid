# Project: Hybrid Search RAG Pipeline

## Stack & Environment
- Python 3.13 on Windows (PowerShell). Always use virtual environment commands.
- Backend: FastAPI + Pydantic v2 (`pydantic-settings` for config).
- Vector Store: Qdrant (Docker) with dense vectors + separate BM25 index keyed by identical `chunk_id`.
- Reranking: Cross-encoder (start with pluggable interface).
- LLM: Provider-agnostic wrapper supporting OpenAI (GPT-4o) or Anthropic (Claude Sonnet).
- Deployment: Docker + `docker-compose.yml`.

## Architecture Rules
- Follow the folder layout: `app/api`, `app/ingestion`, `app/retrieval`, `app/generation`, `eval/`, `tests/`.
- Every chunk must preserve metadata: `chunk_id`, `doc_id`, `title`, `section`, `page_start`, `page_end`, `text`.
- Never do blind character-splitting without respecting page/section boundaries.
- Hybrid retrieval must fuse Dense + BM25 via Reciprocal Rank Fusion (RRF, k=60) before reranking.
- Every LLM answer must use inline `[n]` citations mapped to retrieved `chunk_id`s, with a post-generation verifier and an abstention path when evidence is insufficient.

## Coding Conventions
- Full type hints, async FastAPI endpoints, structured JSON logging.
- Keep modules small and swappable via abstract interfaces (embedder, retriever, reranker, llm).
- Never hardcode API keys; read from `.env` via `app/config.py`.
- Do not modify existing test assertions during implementation tasks.

## Verification Before Finishing
- Run `pytest` and ensure all tests pass.
- Do not run `git push` unless explicitly asked.
- Before making changes spanning more than 5 files, show a short plan and wait for confirmation.