# RAG design notes

## Request path

```mermaid
flowchart LR
  PDF[PDF files] --> VALID[Validation and page extraction]
  VALID --> CHUNK[Overlapping page-aware chunks]
  CHUNK --> BM[BM25 lexical index]
  CHUNK --> EMB[Optional Gemini retrieval embeddings]
  Q[Question and recent turns] --> REWRITE[Resolve follow-up references]
  REWRITE --> QEMB[Optional retrieval-query embedding]
  REWRITE --> BM
  QEMB --> DENSE[Cosine semantic search]
  EMB --> DENSE
  BM --> FUSE[Reciprocal Rank Fusion]
  DENSE --> FUSE
  FUSE --> MMR[MMR diversity selection]
  MMR --> GEN[Gemini 3.5 Flash-Lite or local evidence response]
  GEN --> CITE[Page citations and excerpts]
```

## Why this retrieval design

- **Page-aware chunking** narrows long pages to passages while overlap keeps sentences and nearby context intact. Each passage keeps its source filename, PDF page, and chunk number.
- **BM25** gives a strong local path for exact terms, identifiers, and measurements without credentials or external calls.
- **Gemini `RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY` embeddings** find paraphrases when a key is configured. Document vectors are generated in small batches and remain session-scoped in memory.
- **Reciprocal Rank Fusion** combines lexical and semantic rankings without pretending their raw scores share one scale.
- **Maximal Marginal Relevance** selects relevant passages while reducing duplicate context in the prompt.
- **Grounded answer generation** treats PDF content as untrusted data, requires source labels, and gives the model an explicit abstention instruction. Source excerpts are returned separately so readers can inspect them.
- **Citation validation** checks that generated labels match retrieved filenames and page numbers. A failed check returns passages directly. Matching labels establishes source identity. Readers still need to check whether the cited text supports the claim.
- **Follow-up rewriting** resolves references using recent questions. If Gemini is absent or unavailable, local retrieval includes the preceding question as context.
- **Graceful degradation** falls back to BM25 if embedding calls fail. If answer generation fails, retrieved passages remain available instead of turning the question into an error screen.

## Evaluation

`python -m evals.retrieval_benchmark` runs five fixed questions against the bundled synthetic PDFs and reports Recall@5, mean reciprocal rank, and unsupported-query abstention accuracy. These are regression checks for this tiny fixture, not claims of general RAG quality. For a larger evaluation, add queries written independently of the chunking implementation and adjudicated relevant pages; report metrics both with and without Gemini embeddings.

## Deployment boundary

The API stores the current session, chunks, and vectors in process memory. It is appropriate for a single-instance portfolio demo. Restarts delete sessions and separate API instances do not share indexes. A multi-user production service needs authenticated sessions, Redis or another shared TTL store, abuse controls, rate limiting, and explicit data-retention policy before exposing private documents.
