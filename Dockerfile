# syntax=docker/dockerfile:1.7
# One image, two entry points: the FastAPI service (default) and the Streamlit UI.
# No torch: embeddings come from Gemini, so the image is a few hundred MB instead of several GB
# and cold starts stay short.

FROM python:3.12-slim AS build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /src
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip wheel --wheel-dir /wheels ".[api,ui,gcp]"

FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    PORT=8080 DOCMIND_LOG_JSON=true DOCMIND_DATA_DIR=/tmp/docmind
RUN useradd --create-home --uid 10001 app
COPY --from=build /wheels /wheels
RUN pip install --no-index --find-links=/wheels docmind[api,ui,gcp] && rm -rf /wheels
WORKDIR /app
COPY --chown=app:app app.py ./
COPY --chown=app:app evals ./evals
USER app
EXPOSE 8080
# Cloud Run sets $PORT. Shell form so the variable expands.
CMD exec uvicorn docmind.api.main:app --host 0.0.0.0 --port ${PORT} --proxy-headers
