"""The RAG pipeline: ingest PDFs into the index, and answer questions with cited sources."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Iterator
from pathlib import Path

from docmind.config import Settings
from docmind.ingestion.chunker import chunk_pages
from docmind.ingestion.loader import document_id, load_pdf
from docmind.models import Answer, ChatTurn, DocumentInfo, RetrievedChunk
from docmind.providers.base import LLM, Embedder
from docmind.rag import prompts
from docmind.rag.citations import extract_citations, is_refusal
from docmind.retrieval import DocumentIndex, HybridRetriever, build_reranker
from docmind.storage import IndexStore

log = logging.getLogger(__name__)


class RAGPipeline:
    def __init__(
        self,
        settings: Settings,
        llm: LLM,
        embedder: Embedder,
        index: DocumentIndex | None = None,
        store: IndexStore | None = None,
    ) -> None:
        self.settings = settings
        self.llm = llm
        self.embedder = embedder
        self.store = store
        self.index = index or DocumentIndex(embedder.dim, embedder.name)
        self.retriever = HybridRetriever(
            self.index,
            embedder,
            build_reranker(settings.reranker, settings.cross_encoder_model),
            candidate_k=settings.candidate_k,
            rrf_k=settings.rrf_k,
        )
        self._lock = threading.Lock()

    @classmethod
    def open(
        cls, settings: Settings, llm: LLM, embedder: Embedder, store: IndexStore
    ) -> RAGPipeline:
        """Load the saved index if there is one built with the same embedder, else start empty."""
        index = store.load(embedder.name)
        return cls(settings, llm, embedder, index=index, store=store)

    # --- ingestion -------------------------------------------------------------------------

    def ingest_pdf(self, data: bytes, source: str) -> DocumentInfo:
        doc_id = document_id(data)
        if self.index.has_document(doc_id):
            return self.index.documents[doc_id]
        started = time.perf_counter()
        pages = load_pdf(data, source)
        chunks = chunk_pages(pages, self.settings.chunk_size, self.settings.chunk_overlap)
        vectors = self.embedder.embed_documents([c.text for c in chunks])
        info = DocumentInfo(
            doc_id=doc_id,
            source=source,
            pages=len(pages),
            chunks=len(chunks),
            words=sum(len(p.text.split()) for p in pages),
            empty_pages=sum(1 for p in pages if not p.text.strip()),
        )
        with self._lock:
            self.index.add(chunks, vectors, info)
            if self.store is not None:
                self.store.save(self.index)
        log.info(
            "ingested document",
            extra={
                "doc_id": doc_id,
                "source": source,
                "pages": info.pages,
                "chunks": info.chunks,
                "ms": int((time.perf_counter() - started) * 1000),
            },
        )
        return info

    def ingest_file(self, path: Path) -> DocumentInfo:
        return self.ingest_pdf(path.read_bytes(), path.name)

    # --- question answering ----------------------------------------------------------------

    def standalone_question(self, question: str, history: list[ChatTurn]) -> str:
        if not history or not self.settings.rewrite_followups:
            return question
        prompt = prompts.REWRITE_TEMPLATE.format(
            history=prompts.format_history(history), question=question
        )
        rewritten = self.llm.complete(prompt, system=prompts.REWRITE_SYSTEM).strip()
        return rewritten or question

    def retrieve(
        self, query: str, k: int | None = None, doc_ids: set[str] | None = None
    ) -> list[RetrievedChunk]:
        return self.retriever.retrieve(query, k or self.settings.top_k, doc_ids)

    def _prompt(self, question: str, retrieved: list[RetrievedChunk]) -> str:
        return prompts.ANSWER_TEMPLATE.format(
            sources=prompts.format_sources(retrieved), question=question
        )

    def ask(
        self,
        question: str,
        history: list[ChatTurn] | None = None,
        doc_ids: set[str] | None = None,
    ) -> Answer:
        started = time.perf_counter()
        history = history or []
        standalone = self.standalone_question(question, history)
        retrieved = self.retrieve(standalone, doc_ids=doc_ids)
        if not retrieved:
            text = "No documents are indexed yet. Upload a PDF first."
        else:
            text = self.llm.complete(
                self._prompt(standalone, retrieved), system=prompts.ANSWER_SYSTEM
            )
        citations = extract_citations(text, retrieved)
        return Answer(
            question=question,
            standalone_question=standalone,
            answer=text,
            citations=citations,
            retrieved=retrieved,
            grounded=bool(citations) and not is_refusal(text),
            latency_ms=int((time.perf_counter() - started) * 1000),
        )

    def ask_stream(
        self,
        question: str,
        history: list[ChatTurn] | None = None,
        doc_ids: set[str] | None = None,
    ) -> tuple[str, list[RetrievedChunk], Iterator[str]]:
        """Returns the standalone question, the retrieved chunks, and a token stream. The caller
        collects the stream and calls `extract_citations` on the full text."""
        standalone = self.standalone_question(question, history or [])
        retrieved = self.retrieve(standalone, doc_ids=doc_ids)
        if not retrieved:
            return standalone, [], iter(["No documents are indexed yet. Upload a PDF first."])
        stream = self.llm.stream(self._prompt(standalone, retrieved), system=prompts.ANSWER_SYSTEM)
        return standalone, retrieved, stream
