"""A persisted document index: FAISS for dense vectors plus BM25 for keywords, over one list of
chunks. Saved as three files so it can be copied to and from Cloud Storage."""

from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np

from docmind.models import Chunk, DocumentInfo
from docmind.retrieval.bm25 import BM25


class EmbedderMismatchError(RuntimeError):
    pass


class DocumentIndex:
    def __init__(self, dim: int, embedder_name: str) -> None:
        self.dim = dim
        self.embedder_name = embedder_name
        self.faiss: faiss.Index = faiss.IndexFlatIP(dim)  # inner product on unit vectors = cosine
        self.bm25 = BM25()
        self.chunks: list[Chunk] = []
        self.documents: dict[str, DocumentInfo] = {}

    def __len__(self) -> int:
        return len(self.chunks)

    def has_document(self, doc_id: str) -> bool:
        return doc_id in self.documents

    def add(self, chunks: list[Chunk], vectors: np.ndarray, info: DocumentInfo) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors differ in length")
        if len(chunks):
            vectors = np.ascontiguousarray(vectors, dtype=np.float32)
            if vectors.shape[1] != self.dim:
                raise EmbedderMismatchError(
                    f"vector dim {vectors.shape[1]} does not match index dim {self.dim}"
                )
            self.faiss.add(vectors)
            self.bm25.add([c.text for c in chunks])
            self.chunks.extend(chunks)
        self.documents[info.doc_id] = info

    def search_dense(self, query_vector: np.ndarray, k: int) -> list[tuple[int, float]]:
        if not self.chunks:
            return []
        q = np.ascontiguousarray(query_vector.reshape(1, -1), dtype=np.float32)
        scores, ids = self.faiss.search(q, min(k, len(self.chunks)))
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0], strict=True) if i >= 0]

    def search_sparse(self, query: str, k: int) -> list[tuple[int, float]]:
        return self.bm25.top_k(query, k)

    def chunks_for(self, doc_id: str) -> list[Chunk]:
        return [c for c in self.chunks if c.doc_id == doc_id]

    def find_document(self, name_or_id: str) -> DocumentInfo | None:
        if name_or_id in self.documents:
            return self.documents[name_or_id]
        needle = name_or_id.lower().strip()
        for info in self.documents.values():
            if info.source.lower() == needle:
                return info
        for info in self.documents.values():
            if needle and needle in info.source.lower():
                return info
        return None

    # --- persistence -----------------------------------------------------------------------

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.faiss, str(directory / "vectors.faiss"))
        with (directory / "chunks.jsonl").open("w", encoding="utf-8") as fh:
            for chunk in self.chunks:
                fh.write(chunk.model_dump_json() + "\n")
        meta = {
            "dim": self.dim,
            "embedder": self.embedder_name,
            "documents": [d.model_dump() for d in self.documents.values()],
        }
        (directory / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path, expected_embedder: str | None = None) -> DocumentIndex:
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        if expected_embedder and meta["embedder"] != expected_embedder:
            raise EmbedderMismatchError(
                f"index at {directory} was built with {meta['embedder']}, not {expected_embedder}"
            )
        index = cls(meta["dim"], meta["embedder"])
        index.faiss = faiss.read_index(str(directory / "vectors.faiss"))
        with (directory / "chunks.jsonl").open(encoding="utf-8") as fh:
            index.chunks = [Chunk.model_validate_json(line) for line in fh if line.strip()]
        index.bm25.add([c.text for c in index.chunks])
        index.documents = {d["doc_id"]: DocumentInfo.model_validate(d) for d in meta["documents"]}
        return index

    @staticmethod
    def exists(directory: Path) -> bool:
        return (directory / "meta.json").exists()
