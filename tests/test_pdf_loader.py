from types import SimpleNamespace

import pytest

from utils import pdf_loader


def test_load_pdf_preserves_page_and_filename(monkeypatch):
    class FakeReader:
        is_encrypted = False
        pages = [SimpleNamespace(extract_text=lambda: "  First page text  "), SimpleNamespace(extract_text=lambda: "Second page")]

    monkeypatch.setattr(pdf_loader, "PdfReader", lambda *_args, **_kwargs: FakeReader())
    docs = pdf_loader.load_pdf(b"%PDF-test", "report.pdf")

    assert [doc.page_content for doc in docs] == ["First page text", "Second page"]
    assert [doc.metadata for doc in docs] == [
        {"source": "report.pdf", "page": 1},
        {"source": "report.pdf", "page": 2},
    ]


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        (b"", "file is empty"),
        (b"not a pdf", "not a valid PDF"),
    ],
)
def test_load_pdf_rejects_empty_or_invalid_input(content, expected):
    with pytest.raises(pdf_loader.PDFValidationError, match=expected):
        pdf_loader.load_pdf(content, "bad.pdf")


def test_load_pdf_gives_scanned_pdf_feedback(monkeypatch):
    class FakeReader:
        is_encrypted = False
        pages = [SimpleNamespace(extract_text=lambda: "")]

    monkeypatch.setattr(pdf_loader, "PdfReader", lambda *_args, **_kwargs: FakeReader())
    with pytest.raises(pdf_loader.PDFValidationError, match="need OCR"):
        pdf_loader.load_pdf(b"%PDF-test", "scan.pdf")


def test_load_pdf_rejects_oversized_file():
    content = b"%PDF-" + b"0" * pdf_loader.MAX_FILE_BYTES
    with pytest.raises(pdf_loader.PDFValidationError, match="20 MB"):
        pdf_loader.load_pdf(content, "large.pdf")
