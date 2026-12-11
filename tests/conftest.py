from __future__ import annotations

from pathlib import Path

import pytest

from docmind.config import Settings
from docmind.rag.pipeline import RAGPipeline
from docmind.service import build_pipeline

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "evals" / "data"


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    # Keep the developer's real keys and .env out of tests.
    for var in (
        "GOOGLE_API_KEY",
        "GEMINI_API_KEY",
        "GROQ_API_KEY",
        "GOOGLE_CLOUD_PROJECT",
        "GOOGLE_GENAI_USE_VERTEXAI",
    ):
        monkeypatch.delenv(var, raising=False)
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        llm_provider="fake",
        embedding_provider="hash",
        data_dir=tmp_path / "data",
    )


@pytest.fixture
def pipeline(settings: Settings) -> RAGPipeline:
    p = build_pipeline(settings, persist=False)
    for path in sorted(SAMPLES.glob("*.pdf")):
        p.ingest_file(path)
    return p


@pytest.fixture
def sample_pdf_bytes() -> bytes:
    return (SAMPLES / "northwind_r7_product_spec.pdf").read_bytes()
