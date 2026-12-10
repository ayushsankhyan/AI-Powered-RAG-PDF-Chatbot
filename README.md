# AI-Powered RAG PDF Chatbot

A responsive React workspace backed by FastAPI for multi-PDF evidence search. It returns page-level citations and excerpts, supports follow-up questions and transcript export, and runs local evidence search when Gemini is not configured.

See [the RAG architecture and evaluation notes](docs/ARCHITECTURE.md) for the retrieval design, trade-offs, and portfolio benchmark.

## Features

- Multi-PDF upload with validation and indexing status.
- Clickable source citations with filename, page, and supporting excerpt.
- Local BM25 search with no API key; optional Gemini retrieval embeddings plus BM25 hybrid search and Gemini Flash-Lite synthesis.
- Reciprocal-rank fusion combines lexical and semantic rankings; Maximal Marginal Relevance reduces redundant evidence chunks.
- Overlapping page-aware chunks preserve filename/page citations, and the interface reports the active retrieval path.
- One-click sample workspace, suggested questions, contextual question rewriting, transcript export, and session reset.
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

Open the Vite URL. Without `GOOGLE_API_KEY`, the API returns matching local BM25 evidence and never needs a network call for retrieval. With a key, it embeds bounded passage batches using `gemini-embedding-001` (`RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY` tasks), fuses dense and BM25 rankings with Reciprocal Rank Fusion, then applies MMR to select less repetitive evidence. If embedding requests fail or reach a quota, the session falls back to BM25. Set `GOOGLE_API_KEY` in `api/.env` to enable both semantic retrieval and answer synthesis. The generation default is `gemini-3.5-flash-lite`; set `GEMINI_MODEL` and `GEMINI_EMBEDDING_MODEL` to change models. Google currently lists both on the Gemini API free tier; limits vary by model and project. Review Google's [pricing](https://ai.google.dev/gemini-api/docs/pricing) and [data-use terms](https://ai.google.dev/gemini-api/docs/terms) before enabling an API key.

## Deploy

The React app is a static Vite site and can be deployed to Vercel from the frontend project root. Set VITE_API_BASE_URL to the API service URL.

Create the FastAPI service from the [Render Blueprint](https://render.com/docs/blueprints) in `render.yaml`. Set `FRONTEND_ORIGINS` to the exact Vercel origin and optionally set `GOOGLE_API_KEY` in Render. Set `VITE_API_BASE_URL` in Vercel to the Render API URL. Check `/health/ready`, then run the sample workflow. Uploaded text and session state stay in process memory and expire on reset or restart. Keep the demo on one API instance until session storage is shared.

## Try the bundled synthetic PDFs

Choose **Try the sample reports** or upload both PDFs under `samples/`. Ask “What was the measured pH?” and open the citation. Ask “What does the energy audit recommend?” and follow up with “And what does it say about savings?” Ask “What is the secret launch code?” to see the no-evidence state. Export the conversation, then reset the session.

Limits include 20 MB per PDF, 50 MB total, 300 pages per file, 10 PDFs per upload, 800 indexed passages and 60 questions per session, and 8 active sessions per instance. Scanned PDFs need OCR before upload. Password-protected PDFs are unsupported.

## Layout

    frontend/             Vite, React, accessible responsive UI, Vercel config
    api/main.py           FastAPI upload, chat, reset, and health endpoints
    utils/pdf_loader.py   PDF safety checks and page-preserving extraction
    utils/chunking.py     Overlapping chunks with page/source metadata
    utils/embeddings.py   Gemini task-aware document/query embeddings
    utils/vector_store.py BM25 + dense search, RRF, and MMR
    utils/chatbot.py      Evidence-grounded Gemini generation and abstention
    utils/conversation.py   Standalone question rewriting with local fallback
    utils/pipeline.py     Retrieval, synthesis, citation output, and trace
    evals/                Retrieval recall, MRR, and abstention baseline
    tests/                API, citation, retrieval, and upload validation
    samples/              Synthetic PDFs and reproducible generator
    Dockerfile            Render API image
    render.yaml           Render API service configuration

## Tests

    python -m pip install -r requirements-test.txt
    python -m pytest

Gemini calls are mocked in tests. To build the frontend, run npm ci then npm run build in frontend.
Run `python -m evals.retrieval_benchmark` to measure the deterministic local baseline over the bundled synthetic PDFs. It reports Recall@5, MRR, and unsupported-query abstention accuracy; this small fixture is a regression check, not a general benchmark claim.

With the API environment activated, run `npx playwright install chromium` and `npm run test:e2e` from `frontend/`. The browser suite starts a local API with Gemini disabled and covers desktop and mobile. See the [desktop evidence workspace](docs/screenshots/desktop-evidence.png) and [mobile evidence workspace](docs/screenshots/mobile-evidence.png).

## Privacy and limits

The in-memory session ID is a temporary bearer token. Do not expose this unauthenticated API to private documents without adding user authentication, abuse controls, and a persistent isolated session store. Gemini API free-tier use may allow Google to use submitted content to improve its products; use synthetic or non-sensitive documents with free-tier credentials. Read the current Gemini API pricing and data-use terms before enabling a key. This app is document search, not professional or clinical advice.

Built by [Ayush Sankhyan](https://github.com/ayushsankhyan).
