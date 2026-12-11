"""Wire settings into a ready pipeline. One place builds the object graph for the API, the CLI,
the UI and the eval runner."""

from __future__ import annotations

from docmind.config import Settings
from docmind.providers import build_embedder, build_llm
from docmind.rag.pipeline import RAGPipeline
from docmind.storage import IndexStore


def build_pipeline(
    settings: Settings,
    llm_api_key: str | None = None,
    llm_provider: str | None = None,
    persist: bool = True,
) -> RAGPipeline:
    embedder = build_embedder(settings)
    llm = build_llm(settings, api_key=llm_api_key, provider=llm_provider)
    if not persist:
        return RAGPipeline(settings, llm, embedder)
    store = IndexStore(
        settings.index_dir, settings.gcs_bucket, prefix=f"indexes/{settings.index_name}"
    )
    return RAGPipeline.open(settings, llm, embedder, store)
