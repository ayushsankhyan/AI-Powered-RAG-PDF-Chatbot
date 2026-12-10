from types import SimpleNamespace

from utils import chatbot
from utils.pdf_loader import Document
from utils.vector_store import create_vector_store


class FakeVectorStore:
    def __init__(self, matches):
        self.matches = matches

    def similarity_search_with_relevance_scores(self, question, k):
        assert question
        return self.matches[:k]


def make_doc(text, filename, page):
    return SimpleNamespace(page_content=text, metadata={"source": filename, "page": page})


def test_local_mode_returns_excerpts_with_filenames_and_pages():
    docs = [
        (make_doc("The study included 40 participants.", "study.pdf", 2), 0.82),
        (make_doc("The follow-up lasted six months.", "appendix.pdf", 4), 0.67),
    ]

    result = chatbot.ask_question(None, docs, "How many participants?")

    assert "study.pdf, p. 2" in result
    assert "appendix.pdf, p. 4" in result
    assert "40 participants" in result
    assert "Gemini API key" in result


def test_no_relevant_evidence_abstains():
    store = FakeVectorStore([
        (make_doc("This is unrelated.", "notes.pdf", 1), 0.12),
    ])

    evidence = chatbot.retrieve_evidence(store, "What is the patient's age?")

    assert evidence == []
    assert chatbot.ask_question(None, evidence, "What is the patient's age?") == chatbot.NO_EVIDENCE_ANSWER


def test_retrieval_keeps_multi_document_page_metadata():
    docs = [
        (make_doc("Finding A", "first.pdf", 1), 0.91),
        (make_doc("Finding B", "second.pdf", 3), 0.76),
        (make_doc("Low relevance", "third.pdf", 1), 0.1),
    ]
    evidence = chatbot.retrieve_evidence(FakeVectorStore(docs), "Compare findings")

    assert [(doc.metadata["source"], doc.metadata["page"]) for doc, _ in evidence] == [
        ("first.pdf", 1),
        ("second.pdf", 3),
    ]


def test_gemini_answer_receives_source_labeled_evidence(monkeypatch):
    captured = {}

    class FakeModels:
        def generate_content(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(text="40 participants [study.pdf, p. 2]")

    class FakeClient:
        def __init__(self, api_key, http_options):
            assert api_key == "test-key"
            assert http_options.timeout == 30000
            self.models = FakeModels()

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    from google import genai
    monkeypatch.setattr(genai, "Client", FakeClient)
    answer = chatbot.ask_question(
        "test-key",
        [(make_doc("The study included 40 participants.", "study.pdf", 2), 0.9)],
        "How many participants?",
    )

    assert answer.endswith("[study.pdf, p. 2]")
    assert "[study.pdf, p. 2]" in captured["contents"]
    assert captured["model"] == "gemini-3.5-flash-lite"


def test_local_index_finds_matching_passage_and_rejects_unrelated_query():
    index = create_vector_store([
        Document("The recorded water pH value was 7.1.", {"source": "water.pdf", "page": 2}),
        Document("The office used 1200 kWh of electricity.", {"source": "energy.pdf", "page": 1}),
    ])

    hits = chatbot.retrieve_evidence(index, "What was the water pH value?")
    assert hits
    assert hits[0][0].metadata == {"source": "water.pdf", "page": 2}
    assert chatbot.retrieve_evidence(index, "What is the launch code?") == []


def test_page_chunks_keep_metadata_and_overlap_context():
    from utils.chunking import CHUNK_OVERLAP, CHUNK_WORDS, chunk_documents

    text = " ".join(f"term{index}" for index in range(CHUNK_WORDS + 80))
    original = Document(text, {"source": "long.pdf", "page": 7})
    chunks = chunk_documents([original])

    assert len(chunks) == 2
    assert chunks[0].metadata["source"] == chunks[1].metadata["source"] == "long.pdf"
    assert chunks[0].metadata["page"] == chunks[1].metadata["page"] == 7
    assert chunks[0].metadata["chunk"] != chunks[1].metadata["chunk"]
    first_words = chunks[0].page_content.split()
    second_words = chunks[1].page_content.split()
    assert first_words[-CHUNK_OVERLAP:] == second_words[:CHUNK_OVERLAP]


def test_hybrid_index_ranks_semantic_paraphrase_and_keeps_sources():
    documents = [
        Document("Electricity use was 18,400 kilowatt hours.", {"source": "energy.pdf", "page": 1}),
        Document("The fountain water acidity was neutral.", {"source": "water.pdf", "page": 1}),
    ]
    index = create_vector_store(documents, embeddings=[[1.0, 0.0], [0.0, 1.0]])

    hits = index.similarity_search_with_relevance_scores("power consumption", k=2, query_embedding=[1.0, 0.0])

    assert hits[0][0].metadata["source"] == "energy.pdf"
    assert hits[0][1] > 0.4


def test_embedding_failure_keeps_local_bm25_available(monkeypatch):
    from utils import embeddings, vector_store

    def unavailable(*_args, **_kwargs):
        raise RuntimeError("quota exhausted")

    monkeypatch.setattr(embeddings, "embed_documents", unavailable)
    index, mode = vector_store.build_evidence_index(
        [Document("The water pH was 7.2.", {"source": "water.pdf", "page": 1})],
        api_key="test-key",
    )

    assert mode == "bm25"
    assert not index.semantic_enabled
    assert index.similarity_search("water pH", 1)[0].metadata["page"] == 1
