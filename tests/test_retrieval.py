import numpy as np
import pytest

from docmind.models import Chunk, DocumentInfo
from docmind.providers.embeddings import HashingEmbedder
from docmind.retrieval import BM25, DocumentIndex, HybridRetriever, reciprocal_rank_fusion
from docmind.retrieval.index import EmbedderMismatchError
from docmind.retrieval.rerank import LexicalReranker


def test_bm25_ranks_the_document_with_the_rare_term_first():
    bm25 = BM25()
    bm25.add(["the robot carries boxes", "battery charging takes 35 minutes", "robot robot robot"])
    top = bm25.top_k("how long does charging take", 3)
    assert top[0][0] == 1
    assert bm25.top_k("zebra", 3) == []


def test_rrf_rewards_items_ranked_well_by_both_lists():
    fused = reciprocal_rank_fusion([[1, 2, 3], [3, 1, 4]], k=60)
    assert fused[0][0] == 1
    assert {i for i, _ in fused} == {1, 2, 3, 4}


def _index(texts: list[str]) -> tuple[DocumentIndex, HashingEmbedder]:
    embedder = HashingEmbedder(dim=256)
    index = DocumentIndex(embedder.dim, embedder.name)
    chunks = [
        Chunk(chunk_id=f"d:{i + 1}:{i}", doc_id="d", source="a.pdf", page=i + 1, text=t, position=i)
        for i, t in enumerate(texts)
    ]
    index.add(
        chunks,
        embedder.embed_documents(texts),
        DocumentInfo(doc_id="d", source="a.pdf", pages=len(texts), chunks=len(texts), words=0),
    )
    return index, embedder


TEXTS = [
    "Annual leave is 24 days per year.",
    "The R7 robot carries a payload of 600 kg.",
    "Revenue grew to 412 crore in FY2026.",
]


@pytest.mark.parametrize("mode", ["dense", "sparse", "hybrid"])
def test_each_mode_finds_the_payload_chunk(mode):
    index, embedder = _index(TEXTS)
    hits = HybridRetriever(index, embedder, mode=mode).retrieve("R7 payload capacity", k=2)
    assert hits[0].chunk.page == 2


def test_hybrid_records_both_ranks_and_reranker_keeps_order_sane():
    index, embedder = _index(TEXTS)
    hits = HybridRetriever(index, embedder, LexicalReranker()).retrieve("revenue FY2026", k=3)
    assert hits[0].chunk.page == 3
    assert hits[0].dense_rank is not None and hits[0].sparse_rank is not None


def test_doc_filter_excludes_other_documents():
    index, embedder = _index(TEXTS)
    assert HybridRetriever(index, embedder).retrieve("payload", k=3, doc_ids={"other"}) == []


def test_index_round_trips_to_disk(tmp_path):
    index, embedder = _index(TEXTS)
    index.save(tmp_path)
    loaded = DocumentIndex.load(tmp_path, expected_embedder=embedder.name)
    assert len(loaded) == 3
    assert loaded.documents["d"].source == "a.pdf"
    q = embedder.embed_query("payload 600 kg")
    assert loaded.search_dense(q, 1)[0][0] == index.search_dense(q, 1)[0][0]
    assert loaded.search_sparse("revenue", 1)[0][0] == 2


def test_loading_with_a_different_embedder_is_refused(tmp_path):
    index, _ = _index(TEXTS)
    index.save(tmp_path)
    with pytest.raises(EmbedderMismatchError):
        DocumentIndex.load(tmp_path, expected_embedder="gemini:other:768")


def test_adding_vectors_of_the_wrong_dimension_fails():
    index, _ = _index(TEXTS)
    chunk = Chunk(chunk_id="x", doc_id="x", source="x.pdf", page=1, text="x")
    with pytest.raises(EmbedderMismatchError):
        index.add(
            [chunk],
            np.ones((1, 8), dtype=np.float32),
            DocumentInfo(doc_id="x", source="x.pdf", pages=1, chunks=1, words=1),
        )


def test_hashing_embedder_is_deterministic_and_normalised():
    e = HashingEmbedder(64)
    a, b = e.embed_query("hello world"), e.embed_query("hello world")
    assert np.allclose(a, b)
    assert abs(float(np.linalg.norm(a)) - 1.0) < 1e-5
