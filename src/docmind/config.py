"""Typed application settings, read from environment variables and an optional `.env` file.

Every variable is prefixed with ``DOCMIND_`` except the provider keys, which keep the names
their SDKs already use (``GROQ_API_KEY``, ``GOOGLE_API_KEY``/``GEMINI_API_KEY``,
``GOOGLE_CLOUD_PROJECT``).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProviderName = Literal["gemini", "groq", "fake"]
EmbeddingProviderName = Literal["gemini", "fastembed", "hash"]
RerankerName = Literal["none", "lexical", "cross-encoder"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="DOCMIND_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    # --- Providers -------------------------------------------------------------------------
    llm_provider: LLMProviderName = "gemini"
    embedding_provider: EmbeddingProviderName = "gemini"

    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_embedding_model: str = "gemini-embedding-001"
    embedding_dim: int = 768
    groq_model: str = "llama-3.3-70b-versatile"
    fastembed_model: str = "BAAI/bge-small-en-v1.5"
    cross_encoder_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"

    groq_api_key: str | None = Field(
        default=None, validation_alias=AliasChoices("GROQ_API_KEY", "DOCMIND_GROQ_API_KEY")
    )
    google_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("GOOGLE_API_KEY", "GEMINI_API_KEY", "DOCMIND_GOOGLE_API_KEY"),
    )
    # Vertex AI is used when a project is set and no API key is given (Cloud Run default).
    use_vertexai: bool | None = Field(
        default=None,
        validation_alias=AliasChoices("GOOGLE_GENAI_USE_VERTEXAI", "DOCMIND_USE_VERTEXAI"),
    )
    gcp_project: str | None = Field(
        default=None, validation_alias=AliasChoices("GOOGLE_CLOUD_PROJECT", "DOCMIND_GCP_PROJECT")
    )
    gcp_location: str = Field(
        default="us-central1",
        validation_alias=AliasChoices("GOOGLE_CLOUD_LOCATION", "DOCMIND_GCP_LOCATION"),
    )

    temperature: float = 0.2
    max_output_tokens: int = 1024

    # --- Ingestion -------------------------------------------------------------------------
    chunk_size: int = 900
    chunk_overlap: int = 150
    max_upload_mb: int = 25

    # --- Retrieval -------------------------------------------------------------------------
    top_k: int = 6
    candidate_k: int = 24
    rrf_k: int = 60
    reranker: RerankerName = "lexical"
    rewrite_followups: bool = True

    # --- Agent -----------------------------------------------------------------------------
    agent_max_steps: int = 8

    # --- Storage ---------------------------------------------------------------------------
    data_dir: Path = Path("data")
    gcs_bucket: str | None = None
    index_name: str = "default"

    # --- Service ---------------------------------------------------------------------------
    log_level: str = "INFO"
    log_json: bool = False
    api_url: str = "http://localhost:8080"
    cors_origins: list[str] = ["*"]
    # When set, every /v1 request must send `Authorization: Bearer <token>`.
    api_token: str | None = None

    @property
    def vertex_enabled(self) -> bool:
        if self.use_vertexai is not None:
            return self.use_vertexai
        return self.gcp_project is not None and not self.google_api_key

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "indexes" / self.index_name

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"


@lru_cache
def get_settings() -> Settings:
    return Settings()
