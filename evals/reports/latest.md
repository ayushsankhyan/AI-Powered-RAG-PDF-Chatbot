# Evaluation report

LLM `fake` · embedder `hash-512` · top_k 6 · chunk size 900

> Offline run: hashing embedder, no learned model. It checks the pipeline and gates regressions in CI; run `make eval-live` for real Gemini numbers.

## Retrieval (page level)

| Configuration | Hit rate | Recall | MRR | nDCG |
| --- | --- | --- | --- | --- |
| dense | 0.955 | 0.932 | 0.761 | 0.801 |
| bm25 | 1.000 | 1.000 | 1.000 | 0.996 |
| hybrid | 1.000 | 1.000 | 0.848 | 0.888 |
| hybrid + lexical rerank | 1.000 | 1.000 | 1.000 | 0.996 |
