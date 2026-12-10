"""Hybrid BM25 + dense retrieval with reciprocal-rank fusion and MMR."""

from collections import Counter
import logging
from math import log, sqrt
import re

from utils.pdf_loader import Document
from utils.chunking import chunk_documents

TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9'-]{1,}", re.IGNORECASE)
STOP_WORDS = {
    "a", "about", "after", "again", "all", "also", "an", "and", "are", "as", "be", "because", "before",
    "between", "but", "by", "can", "could", "did", "do", "does", "each", "for", "from", "how",
    "into", "is", "it", "its", "many", "more", "most", "much", "of", "on", "one", "or", "our",
    "please", "should", "some", "such", "than", "that", "the", "their", "there", "these",
    "they", "this", "those", "through", "was", "were", "what", "when", "where", "which",
    "who", "why", "with", "would", "you", "your",
    "report", "reports", "document", "documents", "pdf", "pdfs", "say", "says", "tell", "me",
}
BM25_K1 = 1.5
BM25_B = 0.75
RRF_K = 60
MMR_LAMBDA = 0.72


def _tokens(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_RE.findall(text) if token.lower() not in STOP_WORDS]


def _unit(vector) -> list[float]:
    values = [float(value) for value in vector]
    norm = sqrt(sum(value * value for value in values))
    return [value / norm for value in values] if norm else []


def cosine(left: list[float], right: list[float]) -> float:
    if not left or len(left) != len(right):
        return 0.0
    return sum(a * b for a, b in zip(left, right))


class EvidenceIndex:
    """In-memory per-session index that preserves source metadata on every chunk."""

    def __init__(self, documents: list[Document], embeddings: list[list[float]] | None = None):
        self.documents = documents
        self.term_counts = [Counter(_tokens(item.page_content)) for item in documents]
        self.lengths = [sum(counts.values()) for counts in self.term_counts]
        self.average_length = sum(self.lengths) / max(len(self.lengths), 1)
        document_frequency = Counter()
        for counts in self.term_counts:
            document_frequency.update(counts.keys())
        self.document_frequency = document_frequency
        self.embeddings = [_unit(vector) for vector in embeddings] if embeddings else []
        self.semantic_enabled = len(self.embeddings) == len(documents) and bool(documents)

    def _bm25(self, query: Counter) -> list[float]:
        count = len(self.documents)
        scores = [0.0] * count
        for query_term, query_frequency in query.items():
            frequency = self.document_frequency.get(query_term, 0)
            if not frequency:
                continue
            inverse_frequency = log(1 + (count - frequency + 0.5) / (frequency + 0.5))
            for index, term_counts in enumerate(self.term_counts):
                term_frequency = term_counts.get(query_term, 0)
                if not term_frequency:
                    continue
                length_norm = 1 - BM25_B + BM25_B * self.lengths[index] / max(self.average_length, 1)
                saturation = term_frequency * (BM25_K1 + 1) / (term_frequency + BM25_K1 * length_norm)
                scores[index] += inverse_frequency * saturation * (1 + log(query_frequency))
        return scores

    def _mmr(self, candidates: list[tuple[int, float]], k: int) -> list[tuple[int, float]]:
        selected: list[tuple[int, float]] = []
        remaining = candidates.copy()
        while remaining and len(selected) < k:
            best_position = 0
            best_score = float("-inf")
            for position, (candidate_index, relevance) in enumerate(remaining):
                redundancies = []
                for chosen_index, _ in selected:
                    if self.semantic_enabled:
                        redundancies.append(max(0.0, cosine(self.embeddings[candidate_index], self.embeddings[chosen_index])))
                    else:
                        left = set(self.term_counts[candidate_index])
                        right = set(self.term_counts[chosen_index])
                        redundancies.append(len(left & right) / max(len(left | right), 1))
                diversity_score = max(redundancies, default=0.0)
                mmr_score = MMR_LAMBDA * relevance - (1 - MMR_LAMBDA) * diversity_score
                if mmr_score > best_score:
                    best_position, best_score = position, mmr_score
            selected.append(remaining.pop(best_position))
        return selected

    def similarity_search_with_relevance_scores(
        self, question: str, k: int = 5, query_embedding: list[float] | None = None
    ):
        query = Counter(_tokens(question))
        if not query and not query_embedding:
            return []
        lexical_scores = self._bm25(query)
        lexical_ranked = sorted(
            ((index, score) for index, score in enumerate(lexical_scores) if score > 0),
            key=lambda item: item[1], reverse=True,
        )[: max(20, k)]
        if query_embedding and self.semantic_enabled:
            query_vector = _unit(query_embedding)
            dense_scores = [cosine(query_vector, vector) for vector in self.embeddings]
            dense_ranked = sorted(
                ((index, score) for index, score in enumerate(dense_scores) if score >= 0.35),
                key=lambda item: item[1], reverse=True,
            )[: max(20, k)]
            ranks: dict[int, float] = {}
            for rank, (index, _) in enumerate(lexical_ranked, start=1):
                ranks[index] = ranks.get(index, 0) + 1 / (RRF_K + rank)
            for rank, (index, _) in enumerate(dense_ranked, start=1):
                ranks[index] = ranks.get(index, 0) + 1 / (RRF_K + rank)
            candidates = sorted(((index, min(score * 30.5, 1.0)) for index, score in ranks.items()), key=lambda item: item[1], reverse=True)
        else:
            best = max((score for _, score in lexical_ranked), default=0.0)
            candidates = [(index, score / best) for index, score in lexical_ranked] if best else []

        chosen = self._mmr(candidates, k)
        return [(self.documents[index], score) for index, score in chosen]

    def similarity_search(self, question: str, k: int = 5):
        return [document for document, _score in self.similarity_search_with_relevance_scores(question, k)]


def create_vector_store(documents: list[Document], embeddings: list[list[float]] | None = None, *_legacy, **_kwargs) -> EvidenceIndex:
    return EvidenceIndex(documents, embeddings)


def build_evidence_index(documents: list[Document], api_key: str | None = None, embedding_model: str | None = None):
    """Chunk and index pages; degrade to local BM25 when Gemini embedding is unavailable."""
    chunks = chunk_documents(documents)
    if api_key:
        try:
            from utils.embeddings import embed_documents

            vectors = embed_documents([chunk.page_content for chunk in chunks], api_key, embedding_model)
            return EvidenceIndex(chunks, vectors), "hybrid"
        except Exception as exc:
            logging.getLogger(__name__).warning("Gemini embeddings unavailable; using BM25 for this session (%s).", type(exc).__name__)
    return EvidenceIndex(chunks), "bm25"
