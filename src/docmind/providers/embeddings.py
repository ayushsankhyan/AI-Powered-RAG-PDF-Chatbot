"""Embedding providers: Gemini (API or Vertex AI), fastembed (local ONNX), and a hashing embedder
that needs no model or network, used by tests and offline CI evals."""

from __future__ import annotations

import hashlib
import re
from itertools import pairwise
from typing import Any

import numpy as np

from docmind.providers.base import l2_normalize

_TOKEN = re.compile(r"[a-z0-9]+")


class HashingEmbedder:
    """Feature-hashed bag of unigrams and bigrams. Deterministic and dependency free; good enough
    for lexical-ish similarity in tests, not a substitute for a learned model."""

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim
        self.name = f"hash-{dim}"

    def _vector(self, text: str) -> np.ndarray:
        tokens = _TOKEN.findall(text.lower())
        features = tokens + [f"{a}_{b}" for a, b in pairwise(tokens)]
        vec = np.zeros(self.dim, dtype=np.float32)
        for feature in features:
            digest = hashlib.md5(feature.encode(), usedforsecurity=False).digest()
            index = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] & 1 else -1.0
            vec[index] += sign
        return vec

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return l2_normalize(np.stack([self._vector(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return l2_normalize(self._vector(text))[0]


class GeminiEmbedder:
    """`gemini-embedding-001` with task types, truncated to `dim` dimensions (Matryoshka)."""

    batch_size = 100

    def __init__(self, client: Any, model: str, dim: int = 768) -> None:
        self.client = client
        self.model = model
        self.dim = dim
        self.name = f"gemini:{model}:{dim}"

    def _embed(self, texts: list[str], task_type: str) -> np.ndarray:
        from google.genai import types

        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            response = self.client.models.embed_content(
                model=self.model,
                contents=batch,
                config=types.EmbedContentConfig(
                    task_type=task_type, output_dimensionality=self.dim
                ),
            )
            vectors.extend(e.values for e in response.embeddings)
        # Truncated Gemini embeddings are not unit length; normalise for inner-product search.
        return l2_normalize(np.array(vectors, dtype=np.float32))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([text], "RETRIEVAL_QUERY")[0]


class FastEmbedEmbedder:
    """Local ONNX embeddings (no torch). Install with `pip install docmind[local]`."""

    def __init__(self, model: str) -> None:
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise RuntimeError("fastembed is not installed: pip install 'docmind[local]'") from exc
        self._model = TextEmbedding(model_name=model)
        probe = next(iter(self._model.embed(["probe"])))
        self.dim = len(probe)
        self.name = f"fastembed:{model}"

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return l2_normalize(np.array(list(self._model.passage_embed(texts)), dtype=np.float32))

    def embed_query(self, text: str) -> np.ndarray:
        return l2_normalize(np.array(list(self._model.query_embed([text])), dtype=np.float32))[0]
