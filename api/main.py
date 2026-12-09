from dataclasses import dataclass
import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
from threading import RLock
from uuid import UUID, uuid4

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")
from utils.chatbot import DEFAULT_GEMINI_MODEL, NO_EVIDENCE_ANSWER, ask_question, retrieve_evidence
from utils.pdf_loader import MAX_FILE_BYTES, MAX_PAGES_PER_FILE, MAX_TOTAL_BYTES, Document, PDFValidationError, load_pdf
from utils.vector_store import create_vector_store

MAX_FILES = 10
SESSION_TTL = timedelta(hours=2)
MAX_QUESTIONS_PER_SESSION = 60


@dataclass
class ChatSession:
    documents: list[Document]
    index: object
    files: list[dict]
    expires_at: datetime
    question_count: int = 0


sessions: dict[UUID, ChatSession] = {}
sessions_lock = RLock()


async def _expire_idle_sessions():
    while True:
        await asyncio.sleep(60)
        with sessions_lock:
            _cleanup_expired_sessions()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    cleanup_task = asyncio.create_task(_expire_idle_sessions())
    try:
        yield
    finally:
        cleanup_task.cancel()
        try:
            await cleanup_task
        except asyncio.CancelledError:
            pass


app = FastAPI(title="PDF Evidence Chat API", version="1.0.0", lifespan=lifespan)
allowed_origins = [
    item.strip()
    for item in os.getenv("FRONTEND_ORIGINS", "http://localhost:5173").split(",")
    if item.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type"],
)


class ChatRequest(BaseModel):
    question: str = Field(min_length=2, max_length=1000)


def _cleanup_expired_sessions() -> None:
    now = datetime.now(timezone.utc)
    for session_id in [key for key, value in sessions.items() if value.expires_at <= now]:
        sessions.pop(session_id, None)


@app.get("/health/live", tags=["health"])
def live_health():
    return {"status": "ok"}


@app.get("/health/ready", tags=["health"])
def ready_health():
    return {
        "status": "ok",
        "generation_mode": "gemini" if os.getenv("GOOGLE_API_KEY") else "local",
        "model": os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
    }


@app.post("/api/sessions", status_code=201)
async def create_session(files: list[UploadFile] = File(...)):
    if len(files) > MAX_FILES:
        raise HTTPException(413, f"Upload up to {MAX_FILES} PDFs at a time.")

    documents: list[Document] = []
    file_results = []
    total_bytes = 0
    for upload in files:
        name = (upload.filename or "document.pdf").replace("\\", "/").split("/")[-1][:160]
        content = await upload.read(MAX_FILE_BYTES + 1)
        total_bytes += len(content)
        if total_bytes > MAX_TOTAL_BYTES:
            raise HTTPException(413, "These files exceed the 50 MB total upload limit.")
        if len(content) > MAX_FILE_BYTES:
            file_results.append({"filename": name, "status": "rejected", "message": "Exceeds the 20 MB per-file limit."})
            continue
        try:
            pages = load_pdf(content, name)
            if len(pages) > MAX_PAGES_PER_FILE:
                raise PDFValidationError(f"{name}: exceeds the 300-page limit.")
            documents.extend(pages)
            file_results.append({"filename": name, "status": "indexed", "pages": len(pages)})
        except PDFValidationError as exc:
            file_results.append({"filename": name, "status": "rejected", "message": str(exc)})
        finally:
            await upload.close()

    if not documents:
        raise HTTPException(422, detail={"message": "No readable text was found in the uploaded PDFs.", "files": file_results})

    session_id = uuid4()
    session = ChatSession(
        documents=documents,
        index=create_vector_store(documents),
        files=file_results,
        expires_at=datetime.now(timezone.utc) + SESSION_TTL,
    )
    with sessions_lock:
        _cleanup_expired_sessions()
        sessions[session_id] = session
    return {
        "session_id": str(session_id),
        "files": file_results,
        "indexed_pages": len(documents),
        "expires_in_seconds": int(SESSION_TTL.total_seconds()),
    }


@app.post("/api/sessions/{session_id}/chat")
def chat(session_id: UUID, request: ChatRequest):
    with sessions_lock:
        _cleanup_expired_sessions()
        session = sessions.get(session_id)
        if session is None:
            raise HTTPException(404, "This session has expired or was reset. Upload the PDFs again.")
        if session.question_count >= MAX_QUESTIONS_PER_SESSION:
            raise HTTPException(429, "This session has reached its question limit. Reset and upload again.")
        session.question_count += 1
        session.expires_at = datetime.now(timezone.utc) + SESSION_TTL

    evidence = retrieve_evidence(session.index, request.question)
    model_name = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
    if not evidence:
        answer = NO_EVIDENCE_ANSWER
        sources = []
    else:
        try:
            answer = ask_question(
                os.getenv("GOOGLE_API_KEY"), evidence, request.question, model_name
            )
        except Exception:
            raise HTTPException(503, "Gemini is temporarily unavailable. Try again later.") from None
        sources = [
            {
                "filename": doc.metadata["source"],
                "page": doc.metadata["page"],
                "excerpt": doc.page_content[:1200],
            }
            for doc, _score in evidence
        ]
    return {"answer": answer, "citations": sources, "model": model_name if os.getenv("GOOGLE_API_KEY") else "local-evidence"}


@app.delete("/api/sessions/{session_id}", status_code=204)
def reset_session(session_id: UUID):
    with sessions_lock:
        sessions.pop(session_id, None)
    return None
