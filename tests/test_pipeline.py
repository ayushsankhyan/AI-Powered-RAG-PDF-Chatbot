from docmind.models import ChatTurn
from docmind.providers.llms import FakeLLM
from docmind.rag.citations import extract_citations, invalid_markers, is_refusal
from docmind.rag.pipeline import RAGPipeline
from docmind.storage import IndexStore


def test_ingest_indexes_all_samples(pipeline):
    assert len(pipeline.index.documents) == 3
    assert all(d.pages == 5 and d.empty_pages == 0 for d in pipeline.index.documents.values())


def test_ingesting_the_same_pdf_twice_is_a_no_op(pipeline, sample_pdf_bytes):
    before = len(pipeline.index)
    pipeline.ingest_pdf(sample_pdf_bytes, "copy.pdf")
    assert len(pipeline.index) == before


def test_ask_returns_a_cited_grounded_answer(pipeline):
    answer = pipeline.ask("What is the payload capacity of the R7?")
    assert "600 kg" in answer.answer
    assert answer.grounded
    assert answer.citations[0].source == "northwind_r7_product_spec.pdf"
    assert answer.citations[0].page == 2


def test_followups_are_rewritten_before_retrieval(pipeline):
    pipeline.llm = FakeLLM(responses={"<followup>": "R7 battery warranty length"})
    answer = pipeline.ask(
        "and the battery?", [ChatTurn(role="user", content="Tell me about the R7")]
    )
    assert answer.standalone_question == "R7 battery warranty length"


def test_ask_with_empty_index_says_so(settings):
    from docmind.service import build_pipeline

    answer = build_pipeline(settings, persist=False).ask("anything")
    assert "No documents" in answer.answer and not answer.grounded


def test_prompt_marks_sources_as_untrusted(pipeline):
    fake = pipeline.llm
    pipeline.ask("What is the gross margin?")
    prompt = fake.prompts[-1]
    assert "<sources>" in prompt and "[1]" in prompt and "<question>" in prompt


def test_stream_yields_tokens_and_sources(pipeline):
    _standalone, retrieved, tokens = pipeline.ask_stream("Who is the CEO?")
    text = "".join(tokens)
    assert retrieved and "Meera Kulkarni" in text


def test_citation_helpers(pipeline):
    retrieved = pipeline.retrieve("payload", k=3)
    cites = extract_citations("Fact [1]. Other [2][1]. Bad [9].", retrieved)
    assert [c.marker for c in cites] == [1, 2]
    assert invalid_markers("x [9] [1]", 3) == [9]
    assert is_refusal("The provided documents do not contain this information.")


def test_pipeline_persists_and_reloads_through_the_store(settings, sample_pdf_bytes):
    from docmind.providers.embeddings import HashingEmbedder

    store = IndexStore(settings.index_dir)
    embedder = HashingEmbedder()
    first = RAGPipeline.open(settings, FakeLLM(), embedder, store)
    first.ingest_pdf(sample_pdf_bytes, "spec.pdf")
    second = RAGPipeline.open(settings, FakeLLM(), embedder, store)
    assert len(second.index) == len(first.index) > 0
    store.clear()
    assert RAGPipeline.open(settings, FakeLLM(), embedder, store).index.documents == {}
