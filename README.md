# Hybrid RAG retrieval benchmarks

This project compares BM25, dense retrieval, reciprocal rank fusion (RRF)
and cross-encoder reranking on the same questions and document chunks.

## Architecture

```mermaid
flowchart TD
    Docs["PDF and Markdown"] --> Ingest["Page and section extraction"]
    Ingest --> Chunks["Chunks with stable IDs and page metadata"]
    Chunks --> BM["BM25"]
    Chunks --> Emb["BGE embeddings"] --> Dense["Qdrant"]
    Query["Question"] --> BM
    Query --> Dense
    BM --> Fusion["RRF, k = 60"]
    Dense --> Fusion
    Fusion --> Rank["MiniLM cross-encoder"]
    BM --> Eval["Evaluate page and quote ranks"]
    Dense --> Eval
    Fusion --> Eval
    Rank --> Eval
    Eval --> Reports["JSON reports by mode"] --> Compare["Markdown comparison and misses"]
    Rank --> Gate{"Enough evidence?"}
    Gate -->|Yes| LLM["Numbered sources and LLM"]
    Gate -->|No| Abstain["Abstain"]
    LLM --> Verify{"Citations verified?"}
    Verify -->|Yes| Answer["Answer with inline citations"]
    Verify -->|No| Abstain
```

The diagram shows the default API path. The benchmark scores retrieval
before the evidence threshold and never calls an LLM.

## Quickstart

Run from the project root in PowerShell with Python 3.13 and uv.
Skip environment creation if the project already has a working `.venv`.

```powershell
uv venv --python 3.13 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
```

### Reproduce the sample

The fictional handbook in `eval/sample/raw/` matches the three starter
questions in `eval/dataset.json`. Sample runs use `data/processed/sample.jsonl`
and separate `sample-*.json` reports.

```powershell
.\.venv\Scripts\python.exe -m app.ingestion.ingest --sample
foreach ($mode in 'bm25','dense','hybrid','hybrid_rerank') {
    .\.venv\Scripts\python.exe -m eval.run_eval --retriever $mode --sample
    if ($LASTEXITCODE -ne 0) { throw "Evaluation failed for $mode" }
}
.\.venv\Scripts\python.exe -m eval.compare_reports --sample --show-failures
```

## Untuned results

**The 30-question internal benchmark is pending.** It requires the source
documents and matching gold JSON. The table below covers only the fictional
handbook (12 chunks). Both answerable examples ranked first in every mode.
This small sample cannot establish a performance advantage.

**Sample** - 3 questions - 2 answerable

Scores use a 0 to 1 scale. Parentheses show absolute deltas vs BM25.

| Mode | Page Recall@5 | Page Recall@10 | Page MRR@10 | Quote Recall@5 | Quote Recall@10 | Quote MRR@10 | unanswerable_count |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1 |
| Dense | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1 |
| Hybrid RRF | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1 |
| Hybrid + Rerank | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1 |

## Prepare a public 30-question draft

The optional generator downloads [RFC 9110, HTTP Semantics](https://www.rfc-editor.org/rfc/rfc9110.pdf)
and [RFC 9111, HTTP Caching](https://www.rfc-editor.org/rfc/rfc9111.pdf).
To keep public documents out of an internal index, run it under an isolated
root. The following PowerShell settings apply to this session only.

```powershell
.\.venv\Scripts\python.exe -m scripts.prepare_sample_corpus --root data/processed/public
$env:RAW_DIR = "data/processed/public/data/raw"
$env:CHUNKS_PATH = "data/processed/public/chunks.jsonl"
$env:EVAL_DATASET_PATH = "data/processed/public/eval/dataset.json"
$env:EVAL_REPORTS_DIR = "eval/reports/public"
```

Omit `--root` to put the PDFs directly in `data/raw/`. The script reuses
existing PDFs. It writes `eval/dataset.json` if absent, otherwise
`eval/dataset.draft.json`, and never overwrites an existing draft.
Use the printed path as `EVAL_DATASET_PATH` for the reviewed set.

Review each proposed question against the physical PDF page and replace
any incomplete or misleading quote with an exact span. Check the extracted
chunk text as well, especially for ligatures. Keep these drafts out of
published benchmark results until review is complete.

| Items | Type | Review |
|---|---|---|
| 1–10 | Exact term | Check the term and its definition. |
| 11–20 | Conceptual | Confirm the passage supports the paraphrase. |
| 21–25 | Multi-page | Review both pages. Only the primary page is scored. |
| 26–30 | Unanswerable | Confirm neither PDF answers the question. |

For items 21–25, the primary and secondary page pairs are RFC 9110
104/102, 77/76 and 98/97, then RFC 9111 21/19 and 23/24.
The single-target metrics cannot measure whether both pages were retrieved.
After review, run the commands below in the same shell. Close the shell
before switching back to an internal corpus.

## Run the 30-question benchmark

For a separate internal benchmark, place text PDFs and Markdown files under `data/raw/`. Set `EVAL_DATASET_PATH`
in a local `.env` to your 30-question gold JSON file. Keep internal questions and quotes
out of version control. Use the starter schema with null evidence fields for
unanswerable questions.

- Use the relative file path without its extension as `expected_doc`, e.g.
  `policy/access` for `data/raw/policy/access.pdf`. Avoid duplicate IDs.
- PDF pages start at 1 and include blank pages in the numbering. Scanned
  documents need OCR beforehand. Check extracted headings and text.
- Markdown starts on page 1. A standalone `<!-- pagebreak -->` or a form feed
  starts a new page. Use ATX headings such as `## Access`.
- Each chunk stays within one section and page. The 500-token target and
  75-token overlap count words and punctuation approximately. The embedding
  tokenizer may truncate long passages.

```powershell
.\.venv\Scripts\python.exe -m app.ingestion.ingest
if ($LASTEXITCODE -ne 0) { throw "Ingestion failed" }
foreach ($mode in 'bm25','dense','hybrid','hybrid_rerank') {
    .\.venv\Scripts\python.exe -m eval.run_eval --retriever $mode
    if ($LASTEXITCODE -ne 0) { throw "Evaluation failed for $mode" }
}
.\.venv\Scripts\python.exe -m eval.compare_reports
.\.venv\Scripts\python.exe -m eval.compare_reports --show-failures
```

Confirm the output shows 30 questions before publishing the table. The
comparison selects the latest UTC filename for each mode in `eval/reports/`.
It rejects mixed dataset hashes, chunk hashes or answerability counts.
The default excludes sample reports. Use `--reports-dir` to compare an archive.

### Read the misses

New reports save the question, expected document and page, first matching
ranks and up to three retrieved document/page ranges for misses at 5 or 10.
Treat report files and diagnostic output as internal data. The comparison
never reruns a retriever. Older aggregate reports require a fresh run for
question-level details.

- **Page Miss@10** means no top-ten chunk covered the expected page in the
  expected document. Check the indexed document ID and page numbers first.
- **Page hit, quote Miss@10** means a chunk covered the page but no top-ten
  result contained the full quote there. Check extraction, paragraph splits
  and where other chunks from the page ranked.
- **Ranks 6–10** count toward Recall@10 but miss Recall@5.

Each run builds its index from `data/processed/chunks.jsonl`. BM25 uses
in-memory Okapi scoring. FastEmbed downloads BGE on first use and embeds locally.
Qdrant defaults to `data/qdrant/`. Set `QDRANT_URL=http://localhost:6333`
to use a running server. The server receives vectors and full chunk payloads.
Each corpus and model combination uses a separate persistent collection.

Compare reports in `eval/reports/` with identical dataset and chunk hashes.
Page hits require a matching document and inclusive page range. Quote hits
also require the quote in that chunk, ignoring case and whitespace differences.
Each answerable question contributes one first-hit rank per metric group.
Misses contribute zero. With no answerable questions, metrics are null.
Unanswerable questions only contribute to `unanswerable_count`.

## Hybrid retrieval and evaluation

Each leg contributes at most one
`1 / (60 + rank)` vote per chunk, starting at rank 1. Ties follow first
appearance, BM25 first. The default leg limits are 30 each. Reranking scores
the first 30 fused candidates (at least the requested result count) with
FastEmbed's ONNX MiniLM cross-encoder. The model downloads on first use.
Model loading failures surface as errors so a reranked run cannot silently
turn into a fusion-only run. Reports record both model IDs and search limits.

## Run the API

Copy the needed settings from `.env.example` into a local `.env`.
Set `LLM_PROVIDER=openai` with `OPENAI_MODEL` and `OPENAI_API_KEY`, or
`LLM_PROVIDER=anthropic` with `ANTHROPIC_MODEL` and `ANTHROPIC_API_KEY`.
Choose a model supporting the provider's Chat Completions JSON mode or
Messages API respectively. Only use a provider authorized for your documents.
Each eligible question and the selected source text go to that provider.
The retrieval evaluation CLI never calls an LLM.

```powershell
docker compose up --build -d --wait
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod -Method Post http://127.0.0.1:8000/ingest
$body = @{ question = "How long are audit logs retained?"; top_k = 5; mode = "hybrid_rerank" }
Invoke-RestMethod -Method Post http://127.0.0.1:8000/query -ContentType application/json -Body ($body | ConvertTo-Json)
```

- `/health` checks API liveness. It does not load models or call providers.
- `/ingest` with no body rebuilds both indexes from `data/raw/`.
  Alternatively send multipart field `files` with PDF or Markdown files.
  Uploads add to the raw directory and rebuild the full corpus. Use simple
  filenames, up to 25 MiB combined. Existing names return 409. Inspect
  interactive API docs at http://127.0.0.1:8000/docs.
- `/query` accepts `bm25`, `dense`, `hybrid` and `hybrid_rerank` (default).
  It returns the answer, inline references, verified quotes, source metadata,
  abstention status, warnings, request ID and timings in milliseconds.
- For reranked queries, `MIN_RERANK_SCORE` is a raw model score (default 0).
  Other modes use the fraction of distinct meaningful question terms in each
  chunk (default 0.15). These initial thresholds only gate generation.
  Retrieval reports use the full ranking without generation thresholds.
- Each claim must have inline markers with matching document and page data
  and a supporting span copied from the chunk. The verifier checks lexical
  overlap, which cannot prove semantic entailment. Missing credentials,
  insufficient evidence or verification failures produce an abstention.
- Compose binds the API to loopback and keeps Qdrant internal. Raw documents
  persist on the host. Named volumes retain chunks, vectors and model caches.
  Use `docker compose down` to stop the stack. This API has no authentication.
  Restrict access to trusted local clients.

For local development without Docker, leave `QDRANT_URL` unset and run
`.\.venv\Scripts\python.exe -m uvicorn app.api.main:app` from the repo root.
Use one process per local Qdrant directory. Stop the local API before running
a dense evaluation against that directory. For offline tests, injected fakes
replace the embedder, cross-encoder and LLM while local Qdrant remains real.


