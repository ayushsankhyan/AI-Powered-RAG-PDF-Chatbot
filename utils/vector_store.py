from collections import Counter
from math import log, sqrt
import re

from utils.pdf_loader import Document

TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9'-]{1,}", re.IGNORECASE)


def _tokens(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_RE.findall(text)]


class EvidenceIndex:
    """Small session-scoped TF-IDF index for local evidence retrieval."""

    def __init__(self, documents: list[Document]):
        self.documents = documents
        self.term_counts = [Counter(_tokens(item.page_content)) for item in documents]
        document_frequency = Counter()
        for counts in self.term_counts:
            document_frequency.update(counts.keys())
        self.idf = {
            term: log(1 + (len(documents) - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequency.items()
        }
        self.norms = [self._norm(counts) for counts in self.term_counts]

    def _norm(self, counts: Counter) -> float:
        return sqrt(sum((1 + log(count)) ** 2 * self.idf.get(term, 0) ** 2 for term, count in counts.items()))

    def similarity_search_with_relevance_scores(self, question: str, k: int = 5):
        query = Counter(_tokens(question))
        query_norm = self._norm(query)
        if not query_norm:
            return []
        scored = []
        for document, counts, norm in zip(self.documents, self.term_counts, self.norms):
            if not norm:
                continue
            dot = sum(
                (1 + log(count)) * (1 + log(query[term])) * self.idf.get(term, 0) ** 2
                for term, count in counts.items()
                if query.get(term)
            )
            score = dot / (norm * query_norm)
            if score:
                scored.append((document, min(score, 1.0)))
        return sorted(scored, key=lambda item: item[1], reverse=True)[:k]


def create_vector_store(documents: list[Document], *_legacy, **_kwargs) -> EvidenceIndex:
    return EvidenceIndex(documents)
