"""Rerankers reorder fused candidates before they reach the prompt.

* `LexicalReranker`: no model. Blends the fused score with query-term coverage and a phrase bonus.
  Cheap and a measurable gain on keyword-heavy questions (see the eval report).
* `CrossEncoderReranker`: an ONNX MS MARCO cross-encoder through fastembed. Better, but adds about
  100 MB and CPU time, so it is opt-in.
"""

from __future__ import annotations

from itertools import pairwise
from typing import Protocol

from docmind.models import RetrievedChunk
from docmind.retrieval.bm25 import tokenize


class Reranker(Protocol):
    def rerank(self, query: str, candidates: list[RetrievedChunk]) -> list[RetrievedChunk]: ...


class LexicalReranker:
    def __init__(self, weight: float = 0.5) -> None:
        self.weight = weight

    def rerank(self, query: str, candidates: list[RetrievedChunk]) -> list[RetrievedChunk]:
        if not candidates:
            return candidates
        terms = set(tokenize(query))
        top = max(c.score for c in candidates) or 1.0
        query_bigrams = _bigrams(tokenize(query))
        rescored = []
        for c in candidates:
            tokens = tokenize(c.chunk.text)
            coverage = len(terms & set(tokens)) / len(terms) if terms else 0.0
            phrase = (
                len(query_bigrams & _bigrams(tokens)) / len(query_bigrams) if query_bigrams else 0.0
            )
            blended = (1 - self.weight) * (c.score / top) + self.weight * (
                0.7 * coverage + 0.3 * phrase
            )
            rescored.append(c.model_copy(update={"score": blended}))
        return sorted(rescored, key=lambda c: c.score, reverse=True)


def _bigrams(tokens: list[str]) -> set[tuple[str, str]]:
    return set(pairwise(tokens))


class CrossEncoderReranker:
    def __init__(self, model: str) -> None:
        try:
            from fastembed.rerank.cross_encoder import TextCrossEncoder
        except ImportError as exc:  # pragma: no cover - optional extra
            raise RuntimeError("fastembed is not installed: pip install 'docmind[local]'") from exc
        self._model = TextCrossEncoder(model_name=model)

    def rerank(self, query: str, candidates: list[RetrievedChunk]) -> list[RetrievedChunk]:
        if not candidates:
            return candidates
        scores = list(self._model.rerank(query, [c.chunk.text for c in candidates]))
        rescored = [
            c.model_copy(update={"score": float(s)})
            for c, s in zip(candidates, scores, strict=True)
        ]
        return sorted(rescored, key=lambda c: c.score, reverse=True)


def build_reranker(name: str, cross_encoder_model: str = "") -> Reranker | None:
    if name == "none":
        return None
    if name == "lexical":
        return LexicalReranker()
    if name == "cross-encoder":
        return CrossEncoderReranker(cross_encoder_model)
    raise ValueError(f"unknown reranker {name}")
