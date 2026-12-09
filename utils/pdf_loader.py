from io import BytesIO

from langchain_core.documents import Document
from pypdf import PdfReader


def load_pdf(content: bytes, filename: str) -> list[Document]:
    reader = PdfReader(BytesIO(content))
    documents = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text()
        if text.strip():
            documents.append(
                Document(page_content=text, metadata={"page": page_number, "source": filename})
            )
    return documents
