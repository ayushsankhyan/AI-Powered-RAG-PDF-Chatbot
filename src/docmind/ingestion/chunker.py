"""Page-aware recursive chunking.

Chunks never cross a page boundary, so every chunk maps to exactly one citable page. Inside a page
the text is split on paragraph, then line, then sentence, then word boundaries until each piece
fits `chunk_size` characters; neighbouring pieces are merged back up to that size with
`chunk_overlap` characters carried between consecutive chunks.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from docmind.models import Chunk, Page

_SEPARATORS = ["\n\n", "\n", r"(?<=[.!?])\s+", " "]


def _split(text: str, size: int, separators: list[str]) -> list[str]:
    if len(text) <= size:
        return [text]
    if not separators:
        return [text[i : i + size] for i in range(0, len(text), size)]
    sep, rest = separators[0], separators[1:]
    parts = re.split(sep, text) if sep.startswith("(") else text.split(sep)
    out: list[str] = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        out.extend(_split(part, size, rest) if len(part) > size else [part])
    return out


def _merge(pieces: list[str], size: int, overlap: int) -> list[str]:
    chunks: list[str] = []
    current = ""
    for piece in pieces:
        candidate = f"{current} {piece}".strip() if current else piece
        if len(candidate) <= size:
            current = candidate
            continue
        if current:
            chunks.append(current)
            tail = current[-overlap:] if overlap else ""
            # Start the overlap on a word boundary.
            if tail and " " in tail:
                tail = tail[tail.index(" ") + 1 :]
            current = f"{tail} {piece}".strip() if tail else piece
            if len(current) > size:
                current = piece
        else:
            current = piece
    if current:
        chunks.append(current)
    return chunks


def chunk_pages(
    pages: Iterable[Page], chunk_size: int = 900, chunk_overlap: int = 150
) -> list[Chunk]:
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    chunks: list[Chunk] = []
    position = 0
    for page in pages:
        if not page.text.strip():
            continue
        for text in _merge(_split(page.text, chunk_size, _SEPARATORS), chunk_size, chunk_overlap):
            chunks.append(
                Chunk(
                    chunk_id=f"{page.doc_id}:{page.page}:{position}",
                    doc_id=page.doc_id,
                    source=page.source,
                    page=page.page,
                    text=text,
                    position=position,
                )
            )
            position += 1
    return chunks
