"""PDF text extraction."""

from __future__ import annotations

import hashlib
import io
import re
from pathlib import Path

from pypdf import PdfReader

from docmind.models import Page

_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")
_WS = re.compile(r"[ \t ]+")
_MANY_NEWLINES = re.compile(r"\n{3,}")


def safe_filename(name: str) -> str:
    """Strip any directory parts and unsafe characters from an uploaded file name."""
    base = Path(name.replace("\\", "/")).name
    cleaned = _UNSAFE.sub("_", base).strip("._")
    return cleaned or "document.pdf"


def document_id(data: bytes) -> str:
    """Content-addressed id, so the same PDF uploaded twice is indexed once."""
    return hashlib.sha256(data).hexdigest()[:16]


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Re-join words hyphenated across line breaks: "retriev-\nal" -> "retrieval".
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = _WS.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    return _MANY_NEWLINES.sub("\n\n", text).strip()


def load_pdf(data: bytes, source: str) -> list[Page]:
    """Extract one `Page` per PDF page. Pages with no extractable text are kept with empty text
    so callers can report scanned pages instead of silently dropping them."""
    reader = PdfReader(io.BytesIO(data))
    doc_id = document_id(data)
    pages: list[Page] = []
    for number, pdf_page in enumerate(reader.pages, start=1):
        try:
            raw = pdf_page.extract_text() or ""
        except Exception:  # pypdf raises a variety of errors on malformed pages
            raw = ""
        pages.append(Page(doc_id=doc_id, source=source, page=number, text=clean_text(raw)))
    return pages
