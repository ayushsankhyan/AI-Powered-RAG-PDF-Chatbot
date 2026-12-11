"""Provider interfaces. Everything above this layer depends only on these protocols, so a provider
can be swapped by config and every test can run on the in-process fakes."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]  # JSON schema of the arguments object


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMResult:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)


@runtime_checkable
class ToolSession(Protocol):
    """A multi-turn conversation in which the model may call tools. The session owns its history
    in the provider's native format (Gemini needs its own thought signatures passed back)."""

    def send_user(self, text: str) -> LLMResult: ...

    def send_tool_results(self, results: list[tuple[ToolCall, str]]) -> LLMResult: ...


@runtime_checkable
class LLM(Protocol):
    name: str

    def complete(self, prompt: str, system: str | None = None) -> str: ...

    def stream(self, prompt: str, system: str | None = None) -> Iterator[str]: ...

    def tool_session(self, system: str, tools: list[ToolSpec]) -> ToolSession: ...


@runtime_checkable
class Embedder(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim == 1:
        vectors = vectors[None, :]
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms
