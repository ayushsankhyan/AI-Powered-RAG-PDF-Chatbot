"""Retrieval and answer metrics. Retrieval metrics are computed at page level: a retrieved chunk
counts as relevant when its (source, page) is one of the expected pages."""

from __future__ import annotations

import math
import re

from docmind.evals.dataset import ExpectedPage
from docmind.models import Citation, RetrievedChunk


def _relevance(retrieved: list[RetrievedChunk], expected: list[ExpectedPage]) -> list[bool]:
    targets = {(e.source, e.page) for e in expected}
    return [(r.chunk.source, r.chunk.page) in targets for r in retrieved]


def hit_rate(retrieved: list[RetrievedChunk], expected: list[ExpectedPage]) -> float:
    return float(any(_relevance(retrieved, expected)))


def recall(retrieved: list[RetrievedChunk], expected: list[ExpectedPage]) -> float:
    if not expected:
        return 0.0
    found = {(r.chunk.source, r.chunk.page) for r in retrieved}
    return sum((e.source, e.page) in found for e in expected) / len(expected)


def mrr(retrieved: list[RetrievedChunk], expected: list[ExpectedPage]) -> float:
    for rank, relevant in enumerate(_relevance(retrieved, expected), start=1):
        if relevant:
            return 1.0 / rank
    return 0.0


def ndcg(retrieved: list[RetrievedChunk], expected: list[ExpectedPage]) -> float:
    rel = _relevance(retrieved, expected)
    seen: set[tuple[str, int]] = set()
    dcg = 0.0
    for rank, (r, is_rel) in enumerate(zip(retrieved, rel, strict=True), start=1):
        key = (r.chunk.source, r.chunk.page)
        if is_rel and key not in seen:  # count each relevant page once
            seen.add(key)
            dcg += 1.0 / math.log2(rank + 1)
    ideal = sum(
        1.0 / math.log2(rank + 1) for rank in range(1, min(len(expected), len(retrieved)) + 1)
    )
    return dcg / ideal if ideal else 0.0


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower())


def fact_recall(answer: str, facts: list[str]) -> float:
    if not facts:
        return 1.0
    text = _normalise(answer)
    return sum(_normalise(f) in text for f in facts) / len(facts)


def citation_precision(citations: list[Citation], expected: list[ExpectedPage]) -> float:
    """Share of cited pages that are expected pages. Undefined (returned as None by the caller)
    when nothing is cited."""
    if not citations:
        return 0.0
    targets = {(e.source, e.page) for e in expected}
    return sum((c.source, c.page) in targets for c in citations) / len(citations)
