"""Gemini retrieval embeddings. Secrets stay on the API process."""

import os

DEFAULT_GEMINI_EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIMENSIONS = 768
EMBEDDING_BATCH_SIZE = 16


def _client(api_key: str):
    from google import genai
    from google.genai import types

    return genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=30000))


def embed_documents(texts: list[str], api_key: str, model: str | None = None) -> list[list[float]]:
    """Embed passages in bounded batches using the retrieval-document task type."""
    if not texts:
        return []
    from google.genai import types

    result: list[list[float]] = []
    with _client(api_key) as client:
        for start in range(0, len(texts), EMBEDDING_BATCH_SIZE):
            batch = texts[start : start + EMBEDDING_BATCH_SIZE]
            response = client.models.embed_content(
                model=model or os.getenv("GEMINI_EMBEDDING_MODEL", DEFAULT_GEMINI_EMBEDDING_MODEL),
                contents=batch,
                config=types.EmbedContentConfig(
                    task_type="RETRIEVAL_DOCUMENT",
                    output_dimensionality=EMBEDDING_DIMENSIONS,
                ),
            )
            embeddings = getattr(response, "embeddings", None) or []
            values = [list(item.values or []) for item in embeddings]
            if len(values) != len(batch) or any(not vector for vector in values):
                raise RuntimeError("Gemini returned an incomplete document embedding batch.")
            result.extend(values)
    return result


def embed_query(question: str, api_key: str, model: str | None = None) -> list[float]:
    """Embed a question in the retrieval-query space used by the index."""
    from google.genai import types

    with _client(api_key) as client:
        response = client.models.embed_content(
            model=model or os.getenv("GEMINI_EMBEDDING_MODEL", DEFAULT_GEMINI_EMBEDDING_MODEL),
            contents=question,
            config=types.EmbedContentConfig(
                task_type="RETRIEVAL_QUERY",
                output_dimensionality=EMBEDDING_DIMENSIONS,
            ),
        )
    embeddings = getattr(response, "embeddings", None) or []
    if not embeddings or not embeddings[0].values:
        raise RuntimeError("Gemini returned an empty query embedding.")
    return list(embeddings[0].values)
