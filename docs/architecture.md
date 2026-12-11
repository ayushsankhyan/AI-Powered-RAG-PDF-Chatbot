# Architecture and design decisions

## Request flow

**Ingest.** `pypdf` extracts text per page. Text is cleaned (hyphenated line breaks re-joined,
whitespace collapsed) and split by a recursive chunker that never crosses a page boundary, so every
chunk cites exactly one page. Documents are content-addressed (SHA-256 of the bytes), so uploading
the same PDF twice is a no-op. Pages with no extractable text are counted and reported as likely
scans instead of being dropped silently.

**Index.** One list of chunks backs two indexes: FAISS `IndexFlatIP` over unit vectors (cosine
similarity) and an in-house BM25. The index saves to three files (`vectors.faiss`,
`chunks.jsonl`, `meta.json`) and records which embedder built it; loading with a different
embedder is refused, because mixing vector spaces silently ruins retrieval.

**Ask.** A follow-up question is rewritten into a standalone query using the recent history. Dense
and BM25 each return `candidate_k` results; reciprocal rank fusion merges them; a reranker reorders
the fused list; the top `top_k` chunks are numbered and placed inside `<sources>` tags. The model
must cite `[n]` for every fact or say the documents do not contain the answer. Markers are parsed
back into citations with document, page and snippet.

**Agent.** A bounded tool loop (see [agents.md](agents.md)) that reuses the same retrieval.

## Decisions

| Decision | Alternatives considered | Why |
| --- | --- | --- |
| Hybrid retrieval with RRF | Dense only; weighted score averaging | Dense misses exact identifiers ("ISO 3691-4", "R7"); BM25 misses paraphrase. RRF needs no score calibration between the two. |
| Page-aware chunking | Fixed windows across pages | Citations stay exact; the cost is a few short chunks at page ends. |
| FAISS in process + Cloud Storage copy | Vertex AI Vector Search, AlloyDB pgvector | Vector Search bills for an always-on endpoint, which breaks a free-trial budget. For thousands of chunks, exact search in memory is faster and free. |
| Gemini embeddings by default, ONNX locally | sentence-transformers with torch | Removing torch shrinks the image by gigabytes and makes Cloud Run cold starts short. `fastembed` keeps a no-API option. |
| Own agent loop plus an ADK adapter | ADK only; LangGraph | The explicit loop is easy to trace, bound and unit test with a scripted fake model. ADK provides the managed path (dev UI, Agent Engine) over the same tools. |
| Provider interfaces + fakes | Mocking SDKs in each test | 62 tests and the CI eval gate run offline in seconds with no keys or cost. |
| Prompt sources in tags, marked untrusted | Plain concatenation | Reduces prompt injection from document text; the agent prompt says the same about tool output. |

## Limits and the upgrade path

* **Single writer.** The API runs with `max-instances 1` because each instance holds the index in
  memory and mirrors it to Cloud Storage. Scaling out means moving the index to a shared store:
  AlloyDB or Cloud SQL with pgvector for transactional updates, or Vertex AI Vector Search for very
  large corpora. The `DocumentIndex` interface is the seam for that change.
* **One shared library.** All API users share one index. Multi-tenancy would add a tenant id to
  chunks and filter on it, which `HybridRetriever.retrieve(doc_ids=...)` already supports.
* **Scanned PDFs** are detected but not OCR'd. Gemini can read PDF pages as images; adding that as
  a fallback for empty pages is the natural next step.
* **Exact search** is O(n) per query. Past roughly a million chunks, switch FAISS to an IVF or HNSW
  index.

## Observability

With `DOCMIND_LOG_JSON=true` (the container default) each log line is a JSON object with a
`severity` field, which Cloud Logging parses into structured entries. Ingestion logs page and chunk
counts and latency; every agent tool call is logged with its arguments; answers and agent runs
return `latency_ms`, and tool-calling responses carry token usage.
