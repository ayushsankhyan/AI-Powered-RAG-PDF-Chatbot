"""FastAPI service. Run locally with `uvicorn docmind.api.main:app --reload --port 8080`.

No `from __future__ import annotations` here: FastAPI must resolve the locally defined
`Pipeline` dependency alias at runtime."""

import json
import logging
from collections.abc import Iterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from docmind import __version__
from docmind.agents import ResearchAgent
from docmind.api.schemas import AgentRequest, ChatRequest, HealthResponse, StreamDone
from docmind.config import Settings, get_settings
from docmind.ingestion.loader import safe_filename
from docmind.logging_config import configure_logging
from docmind.models import AgentRun, Answer, DocumentInfo
from docmind.providers.factory import ProviderConfigError
from docmind.rag.citations import extract_citations, is_refusal
from docmind.rag.pipeline import RAGPipeline
from docmind.service import build_pipeline

log = logging.getLogger(__name__)
_bearer = HTTPBearer(auto_error=False)


def create_app(settings: Settings | None = None, pipeline: RAGPipeline | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        configure_logging(settings.log_level, settings.log_json)
        if app.state.pipeline is None:
            app.state.pipeline = build_pipeline(settings)
        log.info(
            "docmind api ready",
            extra={
                "llm": app.state.pipeline.llm.name,
                "embedder": app.state.pipeline.embedder.name,
            },
        )
        yield

    app = FastAPI(
        title="docmind",
        version=__version__,
        description="Agentic RAG over PDFs: cited answers and a tool-using research agent.",
        lifespan=lifespan,
    )
    app.state.pipeline = pipeline
    app.state.settings = settings
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def get_pipeline(request: Request) -> RAGPipeline:
        return request.app.state.pipeline

    def authorize(
        credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
    ) -> None:
        if settings.api_token and (
            credentials is None or credentials.credentials != settings.api_token
        ):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid or missing bearer token")

    Pipeline = Annotated[RAGPipeline, Depends(get_pipeline)]
    secured = [Depends(authorize)]

    @app.exception_handler(ProviderConfigError)
    async def provider_error(_: Request, exc: ProviderConfigError):
        from fastapi.responses import JSONResponse

        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.get("/health", response_model=HealthResponse)
    def health(pipeline: Pipeline) -> HealthResponse:
        return HealthResponse(
            status="ok",
            version=__version__,
            llm=pipeline.llm.name,
            embedder=pipeline.embedder.name,
            documents=len(pipeline.index.documents),
            chunks=len(pipeline.index),
        )

    @app.get("/v1/documents", response_model=list[DocumentInfo], dependencies=secured)
    def list_documents(pipeline: Pipeline) -> list[DocumentInfo]:
        return list(pipeline.index.documents.values())

    @app.post("/v1/documents", response_model=list[DocumentInfo], dependencies=secured)
    async def upload_documents(
        pipeline: Pipeline, files: Annotated[list[UploadFile], File(...)]
    ) -> list[DocumentInfo]:
        limit = settings.max_upload_mb * 1024 * 1024
        results = []
        for upload in files:
            name = safe_filename(upload.filename or "document.pdf")
            data = await upload.read(limit + 1)
            if len(data) > limit:
                raise HTTPException(413, f"{name} is larger than {settings.max_upload_mb} MB")
            if not data.startswith(b"%PDF"):
                raise HTTPException(415, f"{name} is not a PDF")
            results.append(pipeline.ingest_pdf(data, name))
        return results

    @app.post("/v1/chat", response_model=Answer, dependencies=secured)
    def chat(request: ChatRequest, pipeline: Pipeline) -> Answer:
        doc_ids = set(request.doc_ids) if request.doc_ids else None
        return pipeline.ask(request.question, request.history, doc_ids)

    @app.post("/v1/chat/stream", dependencies=secured)
    def chat_stream(request: ChatRequest, pipeline: Pipeline) -> StreamingResponse:
        """Server-sent events: one `sources` event, many `token` events, then `done`."""
        doc_ids = set(request.doc_ids) if request.doc_ids else None
        standalone, retrieved, tokens = pipeline.ask_stream(
            request.question, request.history, doc_ids
        )

        def events() -> Iterator[str]:
            sources = [
                {"n": n, "source": r.chunk.source, "page": r.chunk.page}
                for n, r in enumerate(retrieved, start=1)
            ]
            yield _sse("sources", {"standalone_question": standalone, "sources": sources})
            parts = []
            for token in tokens:
                parts.append(token)
                yield _sse("token", {"text": token})
            text = "".join(parts)
            citations = extract_citations(text, retrieved)
            done = StreamDone(
                answer=text, citations=citations, grounded=bool(citations) and not is_refusal(text)
            )
            yield _sse("done", done.model_dump())

        return StreamingResponse(events(), media_type="text/event-stream")

    @app.post("/v1/agent/run", response_model=AgentRun, dependencies=secured)
    def agent_run(request: AgentRequest, pipeline: Pipeline) -> AgentRun:
        agent = ResearchAgent(pipeline, max_steps=request.max_steps or settings.agent_max_steps)
        return agent.run(request.task)

    @app.delete("/v1/documents", status_code=204, dependencies=secured)
    def clear_documents(request: Request) -> None:
        pipeline: RAGPipeline = request.app.state.pipeline
        if pipeline.store is not None:
            pipeline.store.clear()
        request.app.state.pipeline = RAGPipeline(
            settings, pipeline.llm, pipeline.embedder, store=pipeline.store
        )

    return app


def _sse(event: str, data: object) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


app = create_app()
