# Hybrid RAG retrieval benchmarks

This project compares BM25, dense retrieval, reciprocal rank fusion (RRF)
and cross-encoder reranking on the same questions and document chunks.

## Untuned baseline for RFC 9110 and RFC 9111

**Hybrid RRF + MiniLM found the supporting quote for 21 of 25 questions in
the first five results and 24 of 25 in the first ten.** The four runs used
the same 1,717 chunks and 30 questions. Retrieval metrics exclude the five
unanswerable questions, which are evaluated separately for abstention.

Generated with `python -m eval.compare_reports` from the saved reports.
Deltas use unrounded scores.

**Benchmark** - 30 questions - 25 answerable

Scores use a 0 to 1 scale. Parentheses show absolute deltas vs BM25.

| Mode | Page Recall@5 | Page Recall@10 | Page MRR@10 | Quote Recall@5 | Quote Recall@10 | Quote MRR@10 | unanswerable_count |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 | 0.680 | 0.800 | 0.589 | 0.680 | 0.800 | 0.589 | 5 |
| Dense | 0.560 (-0.120) | 0.800 (+0.000) | 0.417 (-0.172) | 0.560 (-0.120) | 0.800 (+0.000) | 0.417 (-0.172) | 5 |
| Hybrid RRF | 0.720 (+0.040) | 0.840 (+0.040) | 0.566 (-0.023) | 0.720 (+0.040) | 0.840 (+0.040) | 0.566 (-0.023) | 5 |
| Hybrid + Rerank | 0.840 (+0.160) | 0.960 (+0.160) | 0.693 (+0.103) | 0.840 (+0.160) | 0.960 (+0.160) | 0.691 (+0.102) | 5 |

### Key Findings

- **Exact HTTP headers and directives favored BM25.** On the ten exact-term
  questions, BM25 found 9 of 10 quotes in the top five, compared with 8 of 10
  for dense retrieval. BM25 found `Age` and `only-if-cached` where dense
  missed them. Dense found `ETag` where BM25 missed it.
- **Reranking improved early retrieval.** Recall@5 rose from 0.680 with BM25
  to 0.720 with RRF and 0.840 with MiniLM reranking. The +0.160 gain over
  BM25 represents four more hits. Recall@10 reached 0.960.
- **Page and quote recall matched** at both cutoffs for every mode. That
  argues against widespread chunk-boundary errors on this set. The small
  reranked MRR gap (0.693 page, 0.691 quote) shows that the first relevant
  page can still precede the chunk containing the quote.

## Architecture

![Architecture](docs/architecture.svg)

<details>
<summary>Mermaid source</summary>

```text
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

</details>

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

## Prepare the RFC corpus (optional)

The benchmark uses `eval/dataset.json`. If the RFC PDFs are already in
`data/raw/`, skip to [Run the benchmark](#run-the-30-question-benchmark).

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

Use the two RFC PDFs in `data/raw/` with the matching `eval/dataset.json`.
For a separate internal benchmark, set `RAW_DIR` and `EVAL_DATASET_PATH`
in a local `.env` to the documents directory and corresponding gold JSON. Keep internal questions and quotes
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

## Generation smoke test

Run from the project root after the retrieval benchmark. The offline command
requires the cached BGE and MiniLM weights and local chunks. It reuses the
local Qdrant collection for the same model and corpus when complete.

```powershell
.\.venv\Scripts\python.exe -m eval.run_generation_smoke --mode mock
```

The runner sends the first three answerable questions and all five
unanswerable questions through `hybrid_rerank` with the API default of
five results. The mock extracts sentences from the numbered context without
seeing gold answers. The same evidence gate and citation verifier run in
both modes. To use a configured provider, set the credentials described
below and run `.\.venv\Scripts\python.exe -m eval.run_generation_smoke --mode live`.
Live mode transmits eligible questions and passages to the provider.

Each `eval/reports/generation-smoke-*.json` includes the answers, citations,
warnings and per-question latency in milliseconds from retrieval through
verification, excluding index and model setup. Keep reports private for
internal corpora.

| Mock check | Passed | Rate |
|---|---:|---:|
| Answerable questions with verified citations | 3/3 | 1.000 |
| Unanswerable questions with evidence-based abstention | 4/5 | 0.800 |

The mock cited a reverse proxy definition when asked for the staging proxy's
hostname. The quote passed lexical verification but did not answer the question.
The abstention score counts empty or insufficient evidence and excludes provider
errors and malformed or rejected answers from the success count.

## Chat in the browser

Run `docker compose up --build -d --wait` and open [Folio](http://localhost:8000/).
FastAPI serves the HTML, CSS and JavaScript directly. The sidebar lists
documents from the current index. For a fresh Docker volume with files
already in `data/raw/`, run the following once and refresh the list.

```powershell
Invoke-RestMethod -Method Post http://localhost:8000/ingest
```

Drop a PDF or Markdown file on the sidebar or use **browse**. Each upload
uses `POST /upload` (multipart field `file`, .pdf or .md, up to 25 MiB).
After the initial import, only new or changed files are parsed and embedded.
You can search the previous index while an upload is being prepared.
Uploading changed content with the same document ID replaces its previous
file and chunks. Identical uploads return 409. The ID is the relative file
path without its extension, so use distinct stems to keep both versions.
`GET /documents` returns the document ID, title and chunk count.
Use the trash icon beside a document to remove it. After confirmation,
`DELETE /documents/{doc_id}` removes the raw file, JSONL chunks and live
BM25 and Qdrant entries. Saved chats still contain their original answers
and quotes. Delete those chats separately if needed. If you delete the only
selected document, select another document or **All documents** to resume.

Check one or more documents in the sidebar to limit searches and summaries.
Choose **All documents** or clear the last check to search the whole library.
Select a retrieval mode, then ask a question or use a starter. Click a
numbered citation to inspect its source, page, section and quote. Amber
banners show the reason for an abstention. **New chat** starts a fresh thread
with all documents selected. **Chat history** reopens saved turns, citations
and document selections. The current tab remembers the active chat across
refreshes. Use a chat's trash icon to delete its messages and keep its documents.

### Conversation memory

Folio saves complete turns in SQLite at `CHATS_DB_PATH` (default
`data/chats.db`). Compose uses the named `chats` volume at
`/srv/data/chats`. History is shared by everyone with access to this
unauthenticated server. Use it only with trusted local clients.

For API calls, omit `conversation_id` or send `null` for stateless queries.
Send `"conversation_id":"new"` to save the first turn and use the returned
ID on subsequent requests. Omitted `doc_ids` inherit the saved scope.
Send `"doc_ids":null` to reset it. `GET /conversations` lists recent chats,
`GET /conversations/{id}` loads the full thread and `DELETE /conversations/{id}`
removes the chat and its messages.

For follow-up searches the configured provider can receive the last six
messages, including prior answers, even if you change the document selection.
Start a new chat to keep topics separate. A rewritten search such as
“How is AWS Lambda billed?” appears in **Developer details**. Generation and
verification use the original question and retrieved passages. The first turn
skips rewriting. If rewriting fails or exceeds five seconds, Folio searches
the original question. Without a provider, simple references such as “it”
after “What is AWS Lambda?” can be resolved locally.

### Streaming answers

The browser sends the same JSON request as `POST /query` to
`POST /query/stream` and reads Server-Sent Events. Each `stage` identifies
work actually performed. OpenAI-compatible endpoints stream answer text
in `token` events. A local excerpt arrives as one passage. **Stop** aborts
the request. Draft text is unverified and may be withdrawn.

Use only the `done` payload to display final answers, verification flags,
citations or abstentions. It includes the usual `timings` and the same
values under `timings_ms`. Only completed turns with a conversation ID
are saved. An `error` event ends a failed stream. Discard any draft on
error or disconnect. The original `POST /query` continues to return JSON.

The browser sends `allow_excerpt: true`. When the selected provider lacks
a key or model, the app tries to quote a matching sentence from the
retrieved passages and labels the result **Local excerpt**. It still checks
evidence, citations and relevance. Direct API requests keep the default
provider behavior unless they opt in. When excerpts are enabled, Folio
allows 10 seconds for generation after retrieval. On timeout, connection
failure, rate limiting or a server error, it tries a verified excerpt from
the same search results. This can be an example rather than a full answer.
Provider failures never bypass citation or evidence checks.
With a configured provider, eligible
queries and retrieved passages go to that provider.

### Study studio

Select documents in the sidebar, open **Study**, choose a format and optionally
enter a topic. **Generate** uses Hybrid + Rerank within the current selection,
independent of the Chat mode. Click a numbered citation to inspect its page
and passage. A summary or set of notes covers the retrieved passages only.

```powershell
$body = @{ mode = 'quiz'; doc_ids = @('rfc9111'); topic = 'Cache-Control'; count = 5 }
Invoke-RestMethod -Method Post http://localhost:8000/study/generate -ContentType 'application/json' -Body ($body | ConvertTo-Json)
```

`summary` and `notes` return Markdown in `content`. The `quiz` and `flashcards`
arrays link each exercise to the returned `citations` by `citation_ids`.
The item limit defaults to 5 and is clamped to 1–15. Short sources can
yield fewer exercises. An empty scope or insufficient evidence produces
`abstained: true`. A configured provider receives the topic and selected
passages. Without a provider or a usable response, Folio builds study
material directly from verified excerpts. Fill-in-the-blank exercises
use terms from those passages and require no external quiz service.

### Feedback and analytics

Rate a saved answer with either thumb. The latest vote replaces the previous
one. Saved query responses and stream completions include `message_id` for
`POST /messages/{message_id}/feedback`, which accepts `{"rating":"up"}` or
`{"rating":"down"}` and an optional `comment`. Deleting a chat deletes its votes.

**Analytics** reads `GET /analytics/summary`. Counts start when this version
is installed. Each completed chat query, including a streamed or stateless
one, records a single measurement. Study requests are excluded. Latency
percentiles use linear interpolation. The helpful percentage is the share
of ratings marked helpful. The benchmark table reads the latest valid
non-sample report for each mode from `eval/reports/`, mounted read-only in Compose.

SQLite stores metrics without prompts, answers or document IDs. They survive
chat deletion. If stateless requests arrive before the chat database exists,
their metrics wait in a sibling `.metrics` SQLite file until the first chat
or analytics connection imports them. Feedback comments are stored with
the corresponding vote and are visible to clients with access to that chat.

## Switching LLM Providers (Gemini API & Local Ollama)

Keep `LLM_PROVIDER=openai` and copy **one** profile from [`.env.example`](.env.example)
into `.env`. Replace the key, model and URL together. The chosen endpoint receives
the bearer key, question and selected document passages.

- **OpenAI** uses `https://api.openai.com/v1` when `OPENAI_BASE_URL` is unset.
- **[Google AI Studio](https://aistudio.google.com/docs/openai)** uses
  `OPENAI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/`,
  `OPENAI_MODEL=gemini-3.8-flash` and your Gemini key in `OPENAI_API_KEY`.
  Leave `OPENAI_REASONING_EFFORT` unset to omit it from requests.
- **[Local Ollama](https://docs.ollama.com/api/openai-compatibility)** requires a running
  Ollama server. Run `ollama pull qwen3:8b`, set `OPENAI_MODEL=qwen3:8b` and
  `OPENAI_API_KEY=ollama`, and use `OPENAI_BASE_URL=http://localhost:11434/v1/`
  for native Python or `http://host.docker.internal:11434/v1/` for Docker Desktop.
  `OPENAI_REASONING_EFFORT=none` requests thinking off where supported.
  Set [`OLLAMA_CONTEXT_LENGTH=8192`](https://docs.ollama.com/context-length)
  in the **Ollama server environment** and restart Ollama to reduce truncation
  of retrieved chunks. Increase it if the prompt and response exceed that window.

Restart the local API or run `docker compose up --build -d --wait` after switching.
The existing index can be reused.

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
$body = @{ question = "Which unit does Content-Length use?"; top_k = 5; mode = "hybrid_rerank" }
Invoke-RestMethod -Method Post http://127.0.0.1:8000/query -ContentType application/json -Body ($body | ConvertTo-Json)
```

- `/health` checks API liveness. It does not load models or call providers.
- `/ingest` with no body rebuilds both indexes from `data/raw/`.
  Alternatively send multipart field `files` with PDF or Markdown files.
  Uploads update only the submitted documents. Use simple
  filenames, up to 25 MiB combined. Inspect
  interactive API docs at http://127.0.0.1:8000/docs.
- `/query` accepts `bm25`, `dense`, `hybrid` and `hybrid_rerank` (default).
  Pass `"doc_ids": ["rfc9111"]` to restrict both search legs before fusion.
  Send `null` for the entire library. An empty list matches
  nothing. Use IDs from `GET /documents`. Document filters are search controls,
  not access controls.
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

### Example requests and responses

These examples came from FastAPI's test client using the RFC index and
the offline mock LLM. Timings are rounded to two decimal places.
The first response preserves the PDF's ligature in “field”.

#### Verified citation

`POST /query`

```json
{
  "question": "Which unit does Content-Length use?",
  "top_k": 5,
  "mode": "hybrid_rerank"
}
```

Response

```json
{
  "answer": "The \"Content-Length\" header \ufb01eld indicates the associated representation's data length as a decimal non-negative integer number of octets [1].",
  "citations": [
    {
      "n": 1,
      "doc_id": "rfc9110",
      "page_start": 62,
      "page_end": 62,
      "quote": "The \"Content-Length\" header \ufb01eld indicates the associated representation's data length as a decimal non-negative integer number of octets.",
      "chunk_id": "4c58566a-a105-5a0b-86e0-c49e58e836a8",
      "section": "8.6. Content-Length"
    }
  ],
  "abstained": false,
  "warnings": [],
  "request_id": "ddc85c65-f172-481c-b80b-127717c928da",
  "timings": {
    "retrieval_ms": 2564.3,
    "generation_and_verification_ms": 42.89,
    "total_ms": 2607.19
  }
}
```

#### Abstention

`POST /query`

```json
{
  "question": "What is our company's monthly CDN budget?",
  "top_k": 5,
  "mode": "hybrid_rerank"
}
```

Response

```json
{
  "answer": "I don't have enough verified evidence to answer.",
  "citations": [],
  "abstained": true,
  "warnings": [
    "below_evidence_threshold"
  ],
  "request_id": "7fa22140-6708-4745-a834-e1d9792c5bcc",
  "timings": {
    "retrieval_ms": 5821.41,
    "generation_and_verification_ms": 0.1,
    "total_ms": 5821.51
  }
}
```
