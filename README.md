# AI-Powered RAG PDF Chatbot

A responsive React workspace backed by FastAPI for multi-PDF evidence search. It returns page-level citations and excerpts, supports follow-up questions and transcript export, and runs local evidence search when Gemini is not configured.

## Features

- Multi-PDF upload with validation and indexing status.
- Clickable source citations with filename, page, and supporting excerpt.
- Local lexical evidence retrieval with no API key; optional Gemini Flash-Lite answers.
- Suggested questions, follow-up chat, transcript export, and session reset.
- Clear validation for empty, invalid, encrypted, scanned, unreadable, and oversized PDFs.
- Files stay in server memory for up to two hours, then expire. Reset deletes the session immediately.

## Run locally

Requires Python 3.11+, Node.js 20+, and npm.

Create a virtual environment, install the API requirements, copy api/.env.example to api/.env, then run:

    python -m venv .venv
    .venv\Scripts\Activate.ps1
    python -m pip install -r requirements.txt
    uvicorn api.main:app --reload --port 8000

In another terminal:

    cd frontend
    npm ci
    Copy-Item .env.example .env
    npm run dev

Open the Vite URL. Without GOOGLE_API_KEY, the API returns matching local evidence. For synthesized answers, set GOOGLE_API_KEY in api/.env or the API process environment. GEMINI_MODEL defaults to gemini-2.5-flash-lite, which Google currently lists on the Gemini API free tier; quotas can change by model and project. See Google's current [pricing and data-use terms](https://ai.google.dev/gemini-api/docs/pricing). Retrieval runs locally, keeping no-key search independent of the network.

## Deploy

The React app is a static Vite site and can be deployed to Vercel from the frontend project root. Set VITE_API_BASE_URL to the API service URL.

The FastAPI service is containerized for Render. Create a Render Blueprint from render.yaml, then set FRONTEND_ORIGINS to the exact Vercel production URL (comma-separated preview origins if needed) and optionally set GOOGLE_API_KEY. Health checks use /health/live. Uploaded documents and session state remain in process memory; an API restart clears sessions. Before running multiple API instances, replace the in-memory session store with Redis or object storage.

## Try the bundled synthetic PDFs

Upload samples/water_quality_sample.pdf and samples/energy_audit_sample.pdf. Ask “What was the recorded pH?”, “How much electricity did the building use?”, or “What was the lead measurement?” Then ask “Does the water report say anything about bacteria?” to confirm abstention where the documents lack evidence. These files contain fictional data.

Limits: 20 MB per PDF, 50 MB total, 300 pages per file, and 10 PDFs per upload. Scanned PDFs need OCR before upload. Password-protected PDFs are unsupported.

## Layout

    frontend/             Vite, React, accessible responsive UI, Vercel config
    api/main.py           FastAPI upload, chat, reset, and health endpoints
    utils/pdf_loader.py   PDF safety checks and page-preserving extraction
    utils/vector_store.py Local session-scoped TF-IDF evidence retrieval
    utils/chatbot.py      Evidence-grounded Gemini generation and abstention
    tests/                API, citation, retrieval, and upload validation
    samples/              Synthetic PDFs and reproducible generator
    Dockerfile            Render API image
    render.yaml           Render API service configuration

## Tests

    python -m pip install -r requirements-test.txt
    python -m pytest

Gemini calls are mocked in tests. To build the frontend, run npm ci then npm run build in frontend.

## Privacy and limits

The in-memory session ID is a temporary bearer token. Do not expose this unauthenticated API to private documents without adding user authentication, abuse controls, and a persistent isolated session store. Gemini API free-tier use may allow Google to use submitted content to improve its products; use synthetic or non-sensitive documents with free-tier credentials. Read the current Gemini API pricing and data-use terms before enabling a key. This app is document search, not professional or clinical advice.

Built by [Ayush Sankhyan](https://github.com/ayushsankhyan).
