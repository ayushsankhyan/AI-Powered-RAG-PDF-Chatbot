from docmind.ingestion.chunker import chunk_pages
from docmind.ingestion.loader import clean_text, document_id, load_pdf, safe_filename
from docmind.models import Page


def test_safe_filename_strips_paths_and_unsafe_characters():
    assert safe_filename("../../etc/passwd") == "passwd"
    assert safe_filename("C:\\Users\\me\\My Report (v2).pdf") == "My_Report_v2_.pdf"
    assert safe_filename("...") == "document.pdf"


def test_clean_text_joins_hyphenated_words_and_collapses_space():
    assert (
        clean_text("retriev-\nal   augmented\n\n\n\ngeneration")
        == "retrieval augmented\n\ngeneration"
    )


def test_load_pdf_returns_one_page_per_pdf_page(sample_pdf_bytes):
    pages = load_pdf(sample_pdf_bytes, "spec.pdf")
    assert [p.page for p in pages] == [1, 2, 3, 4, 5]
    assert "600 kg" in pages[1].text
    assert all(p.doc_id == document_id(sample_pdf_bytes) for p in pages)


def _page(text: str, page: int = 1) -> Page:
    return Page(doc_id="d", source="s.pdf", page=page, text=text)


def test_chunks_respect_size_and_never_cross_pages():
    text = " ".join(f"Sentence number {i} is here." for i in range(200))
    chunks = chunk_pages([_page(text, 1), _page(text, 2)], chunk_size=300, chunk_overlap=50)
    assert all(len(c.text) <= 300 for c in chunks)
    assert {c.page for c in chunks} == {1, 2}
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    assert [c.position for c in chunks] == list(range(len(chunks)))


def test_chunks_overlap_carries_context():
    text = " ".join(f"word{i}" for i in range(400))
    chunks = chunk_pages([_page(text)], chunk_size=200, chunk_overlap=40)
    first_tail = chunks[0].text.split()[-1]
    assert first_tail in chunks[1].text


def test_empty_pages_produce_no_chunks():
    assert chunk_pages([_page("   ")]) == []


def test_overlap_must_be_smaller_than_size():
    import pytest

    with pytest.raises(ValueError):
        chunk_pages([_page("x")], chunk_size=100, chunk_overlap=100)
