from io import BytesIO

from pypdf import PdfReader
from dataclasses import dataclass

MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_TOTAL_BYTES = 50 * 1024 * 1024
MAX_PAGES_PER_FILE = 300


class PDFValidationError(ValueError):
    """An uploaded PDF is invalid or exceeds an app limit."""


@dataclass
class Document:
    page_content: str
    metadata: dict


def load_pdf(content: bytes, filename: str) -> list[Document]:
    if not content:
        raise PDFValidationError(f"{filename}: the file is empty.")
    if len(content) > MAX_FILE_BYTES:
        raise PDFValidationError(f"{filename}: exceeds the 20 MB per-file limit.")
    if not content.startswith(b"%PDF-"):
        raise PDFValidationError(f"{filename}: this file is not a valid PDF.")

    try:
        reader = PdfReader(BytesIO(content), strict=False)
        if reader.is_encrypted:
            try:
                decrypted = reader.decrypt("")
            except Exception as exc:
                raise PDFValidationError(f"{filename}: password-protected PDFs are not supported.") from exc
            if not decrypted:
                raise PDFValidationError(f"{filename}: password-protected PDFs are not supported.")
        if len(reader.pages) > MAX_PAGES_PER_FILE:
            raise PDFValidationError(f"{filename}: exceeds the 300-page limit.")

        documents = []
        for page_number, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                documents.append(
                    Document(
                        page_content=text,
                        metadata={"page": page_number, "source": filename},
                    )
                )
    except PDFValidationError:
        raise
    except Exception as exc:
        raise PDFValidationError(f"{filename}: could not read this PDF.") from exc

    if not documents:
        raise PDFValidationError(
            f"{filename}: no selectable text was found. Scanned PDFs need OCR before upload."
        )
    return documents
