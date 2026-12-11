"""Hybrid retrieval: dense and BM25 candidates fused with reciprocal rank fusion, then reranked."""

from __future__ import annotations

from collections.abc import Sequence

from docmind.models import RetrievedChunk
from docmind.providers.base import Embedder
from docmind.retrieval.index import DocumentIndex
from docmind.retrieval.rerank import Reranker


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[int]], k: int = 60
) -> list[tuple[int, float]]:
    """Fuse ranked id lists: score(d) = sum over lists of 1 / (k + rank). Robust to the two
    retrievers' scores being on different scales, which is why it beats score averaging."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda pair: pair[1], reverse=True)


class HybridRetriever:
    def __init__(
        self,
        index: DocumentIndex,
        embedder: Embedder,
        reranker: Reranker | None = None,
        candidate_k: int = 24,
        rrf_k: int = 60,
        mode: str = "hybrid",
    ) -> None:
        if mode not in {"hybrid", "dense", "sparse"}:
            raise ValueError(f"unknown retrieval mode {mode}")
        self.index = index
        self.embedder = embedder
        self.reranker = reranker
        self.candidate_k = candidate_k
        self.rrf_k = rrf_k
        self.mode = mode

    def retrieve(
        self, query: str, k: int = 6, doc_ids: set[str] | None = None
    ) -> list[RetrievedChunk]:
        if not len(self.index):
            return []
        # Over-fetch when filtering by document so the filter does not starve the result.
        fetch = self.candidate_k * (4 if doc_ids else 1)
        dense = (
            self.index.search_dense(self.embedder.embed_query(query), fetch)
            if self.mode in {"hybrid", "dense"}
            else []
        )
        sparse = self.index.search_sparse(query, fetch) if self.mode in {"hybrid", "sparse"} else []

        def keep(i: int) -> bool:
            return doc_ids is None or self.index.chunks[i].doc_id in doc_ids

        dense_ids = [i for i, _ in dense if keep(i)]
        sparse_ids = [i for i, _ in sparse if keep(i)]
        dense_rank = {i: r for r, i in enumerate(dense_ids, start=1)}
        sparse_rank = {i: r for r, i in enumerate(sparse_ids, start=1)}
        fused = reciprocal_rank_fusion([dense_ids, sparse_ids], self.rrf_k)[: self.candidate_k]
        candidates = [
            RetrievedChunk(
                chunk=self.index.chunks[i],
                score=score,
                dense_rank=dense_rank.get(i),
                sparse_rank=sparse_rank.get(i),
            )
            for i, score in fused
        ]
        if self.reranker is not None:
            candidates = self.reranker.rerank(query, candidates)
        return candidates[:k]
