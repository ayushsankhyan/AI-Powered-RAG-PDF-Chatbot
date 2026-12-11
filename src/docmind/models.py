"""Domain types shared by ingestion, retrieval, the RAG pipeline, agents and the API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class Page(BaseModel):
    """One page of extracted text from a source document."""

    doc_id: str
    source: str
    page: int  # 1-based page number, as a reader would cite it
    text: str


class Chunk(BaseModel):
    """A retrievable span of text, always inside one page so citations stay exact."""

    chunk_id: str
    doc_id: str
    source: str
    page: int
    text: str
    position: int = 0  # order of the chunk within its document

    def citation_label(self) -> str:
        return f"{self.source} p.{self.page}"


class DocumentInfo(BaseModel):
    doc_id: str
    source: str
    pages: int
    chunks: int
    words: int
    empty_pages: int = 0


class RetrievedChunk(BaseModel):
    chunk: Chunk
    score: float
    dense_rank: int | None = None
    sparse_rank: int | None = None


class Citation(BaseModel):
    marker: int  # the [n] number used in the answer text
    chunk_id: str
    source: str
    page: int
    snippet: str


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class Answer(BaseModel):
    question: str
    standalone_question: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    retrieved: list[RetrievedChunk] = Field(default_factory=list)
    grounded: bool = True
    latency_ms: int = 0


class ToolCallRecord(BaseModel):
    step: int
    tool: str
    arguments: dict[str, Any]
    result_preview: str
    latency_ms: int


class AgentRun(BaseModel):
    task: str
    answer: str
    steps: list[ToolCallRecord] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    stopped_reason: Literal["final_answer", "max_steps", "error"] = "final_answer"
    latency_ms: int = 0
