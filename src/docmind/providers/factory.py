"""Build providers from settings. Clients are created lazily so importing docmind needs no keys."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from docmind.config import Settings
from docmind.providers.base import LLM, Embedder
from docmind.providers.embeddings import FastEmbedEmbedder, GeminiEmbedder, HashingEmbedder
from docmind.providers.llms import FakeLLM, GeminiLLM, GroqLLM


class ProviderConfigError(RuntimeError):
    """Raised when the selected provider has no credentials configured."""


def _gemini_client(settings: Settings, api_key: str | None = None) -> Any:
    from google import genai

    key = api_key or settings.google_api_key
    if key:
        return genai.Client(api_key=key)
    if settings.vertex_enabled:
        if not settings.gcp_project:
            raise ProviderConfigError("Vertex AI needs GOOGLE_CLOUD_PROJECT to be set.")
        return genai.Client(
            vertexai=True, project=settings.gcp_project, location=settings.gcp_location
        )
    raise ProviderConfigError(
        "Gemini needs GOOGLE_API_KEY (Google AI Studio) or GOOGLE_CLOUD_PROJECT (Vertex AI)."
    )


def build_llm(settings: Settings, api_key: str | None = None, provider: str | None = None) -> LLM:
    """`api_key` and `provider` override settings, for UIs where a visitor pastes their own key."""
    provider = provider or settings.llm_provider
    if provider == "fake":
        return FakeLLM()
    if provider == "groq":
        key = api_key or settings.groq_api_key
        if not key:
            raise ProviderConfigError("Groq needs GROQ_API_KEY.")
        from groq import Groq

        return GroqLLM(
            Groq(api_key=key), settings.groq_model, settings.temperature, settings.max_output_tokens
        )
    if provider == "gemini":
        return GeminiLLM(
            _gemini_client(settings, api_key),
            settings.gemini_model,
            settings.temperature,
            settings.max_output_tokens,
        )
    raise ProviderConfigError(f"Unknown LLM provider: {provider}")


def build_embedder(settings: Settings, api_key: str | None = None) -> Embedder:
    provider = settings.embedding_provider
    if provider == "hash":
        return HashingEmbedder()
    if provider == "fastembed":
        return _cached_fastembed(settings.fastembed_model)
    if provider == "gemini":
        return GeminiEmbedder(
            _gemini_client(settings, api_key),
            settings.gemini_embedding_model,
            settings.embedding_dim,
        )
    raise ProviderConfigError(f"Unknown embedding provider: {provider}")


@lru_cache(maxsize=2)
def _cached_fastembed(model: str) -> FastEmbedEmbedder:
    # Loading an ONNX model takes seconds; keep one per process.
    return FastEmbedEmbedder(model)
