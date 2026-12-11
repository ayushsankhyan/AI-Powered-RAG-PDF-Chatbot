"""Turn [n] markers in an answer into structured citations."""

from __future__ import annotations

import re

from docmind.models import Citation, RetrievedChunk

_MARKER = re.compile(r"\[(\d+)\]")
NOT_FOUND = "do not contain this information"


def extract_citations(answer: str, retrieved: list[RetrievedChunk]) -> list[Citation]:
    seen: set[int] = set()
    citations: list[Citation] = []
    for match in _MARKER.finditer(answer):
        n = int(match.group(1))
        if n in seen or not 1 <= n <= len(retrieved):
            continue
        seen.add(n)
        chunk = retrieved[n - 1].chunk
        citations.append(
            Citation(
                marker=n,
                chunk_id=chunk.chunk_id,
                source=chunk.source,
                page=chunk.page,
                snippet=chunk.text[:280],
            )
        )
    return sorted(citations, key=lambda c: c.marker)


def invalid_markers(answer: str, n_sources: int) -> list[int]:
    """Markers that point at no source: a cheap hallucination signal."""
    return sorted({int(m) for m in _MARKER.findall(answer) if not 1 <= int(m) <= n_sources})


def is_refusal(answer: str) -> bool:
    return NOT_FOUND in answer.lower()
