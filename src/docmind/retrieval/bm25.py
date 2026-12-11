"""Okapi BM25 over chunk text. Small enough to own, so there is no extra dependency."""

from __future__ import annotations

import math
import re
from collections import Counter

_TOKEN = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "how",
        "i",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "does",
        "do",
        "did",
        "can",
        "about",
        "into",
        "than",
        "then",
        "there",
        "their",
        "they",
        "them",
        "these",
        "those",
        "you",
        "your",
        "we",
        "our",
    ]
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.doc_freqs: list[Counter[str]] = []
        self.doc_lens: list[int] = []
        self.df: Counter[str] = Counter()

    def add(self, texts: list[str]) -> None:
        for text in texts:
            tokens = tokenize(text)
            freqs = Counter(tokens)
            self.doc_freqs.append(freqs)
            self.doc_lens.append(len(tokens))
            self.df.update(freqs.keys())

    def __len__(self) -> int:
        return len(self.doc_lens)

    def scores(self, query: str) -> list[float]:
        n = len(self.doc_lens)
        if n == 0:
            return []
        avgdl = sum(self.doc_lens) / n or 1.0
        terms = tokenize(query)
        out = [0.0] * n
        for term in set(terms):
            df = self.df.get(term, 0)
            if df == 0:
                continue
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            for i, freqs in enumerate(self.doc_freqs):
                tf = freqs.get(term, 0)
                if tf:
                    norm = tf + self.k1 * (1 - self.b + self.b * self.doc_lens[i] / avgdl)
                    out[i] += idf * tf * (self.k1 + 1) / norm
        return out

    def top_k(self, query: str, k: int) -> list[tuple[int, float]]:
        scored = [(i, s) for i, s in enumerate(self.scores(query)) if s > 0]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:k]
