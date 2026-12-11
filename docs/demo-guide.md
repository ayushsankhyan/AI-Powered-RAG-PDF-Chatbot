# Demo and interview guide

## Five-minute demo

1. **Open the UI**, load the sample Northwind documents (Documents tab).
2. **Grounded answer:** "What is the payload capacity of the R7, and how does it compare with the
   R5?" Open Sources and show the page citations.
3. **Follow-up:** "And its battery warranty?" The question is rewritten using the history.
4. **Refusal:** "What is Northwind's share price?" The system says the documents do not cover it.
5. **Agent mode:** "By what percentage did revenue grow from FY2025 to FY2026, and what fraction of
   robots shipped were R7s?" Open the trace: searches, then calculator calls, then a cited answer.
6. **Evaluation tab:** show how each retrieval component moves MRR and nDCG.
7. **API docs:** open `/docs` on the Cloud Run URL and run `/v1/agent/run`.

## Talking points

* **Why hybrid retrieval?** Dense embeddings miss exact identifiers like "ISO 3691-4"; BM25 misses
  paraphrase. Reciprocal rank fusion combines ranks, not scores, so no calibration is needed.
* **How do you know it works?** A golden set with page-level labels, retrieval and answer metrics,
  an LLM judge for faithfulness, and a CI gate that fails on retrieval regressions.
* **How do you stop hallucination?** Sources are numbered and fenced; the prompt requires a
  citation per fact and an explicit refusal; citations are parsed and checked against the sources;
  refusal accuracy is measured on unanswerable questions.
* **Why build the agent loop yourself and also use ADK?** The loop is small, bounded and fully
  testable with a scripted model; ADK gives the managed runtime and dev UI over the same tools.
* **Cost on GCP?** Scale-to-zero Cloud Run, an index file in Cloud Storage instead of an always-on
  vector database, Flash-Lite as the default model. Idle cost is near zero.
* **What would you change at scale?** Shared vector store (pgvector or Vertex AI Vector Search) to
  lift the single-instance limit, tenant isolation, OCR for scanned pages, async ingestion with a
  queue, and tracing with OpenTelemetry.
