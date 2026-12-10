"""Page-aware overlapping chunks for retrieval without losing citations."""

from utils.pdf_loader import Document

CHUNK_WORDS = 420
CHUNK_OVERLAP = 64


def chunk_documents(documents: list[Document]) -> list[Document]:
    """Split extracted pages into overlapping windows and retain page metadata."""
    chunks: list[Document] = []
    step = CHUNK_WORDS - CHUNK_OVERLAP
    for page in documents:
        words = page.page_content.split()
        if not words:
            continue
        for start in range(0, len(words), step):
            segment = words[start : start + CHUNK_WORDS]
            if not segment:
                break
            metadata = {**page.metadata, "chunk": len(chunks) + 1}
            chunks.append(Document(" ".join(segment), metadata))
            if start + CHUNK_WORDS >= len(words):
                break
    return chunks


def count_chunks(documents: list[Document]) -> int:
    """Estimate chunks without allocating their text copies."""
    step = CHUNK_WORDS - CHUNK_OVERLAP
    return sum(
        0 if not page.page_content.split() else 1 + max(0, (len(page.page_content.split()) - CHUNK_WORDS + step - 1) // step)
        for page in documents
    )
