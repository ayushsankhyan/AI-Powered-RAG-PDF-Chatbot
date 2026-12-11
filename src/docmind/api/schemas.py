from __future__ import annotations

from pydantic import BaseModel, Field

from docmind.models import ChatTurn, Citation


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    history: list[ChatTurn] = Field(default_factory=list, max_length=40)
    doc_ids: list[str] | None = None


class AgentRequest(BaseModel):
    task: str = Field(min_length=1, max_length=4000)
    max_steps: int | None = Field(default=None, ge=1, le=15)


class StreamDone(BaseModel):
    answer: str
    citations: list[Citation]
    grounded: bool


class HealthResponse(BaseModel):
    status: str
    version: str
    llm: str
    embedder: str
    documents: int
    chunks: int
