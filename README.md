# AI-Powered RAG PDF Chatbot

A responsive Streamlit app for searching and asking questions across multiple PDFs. It extracts selectable text in memory, indexes page-aware chunks in FAISS, and shows clickable source excerpts. Local evidence search works without a model API key; optional Groq generation is configurable.

## Features

- Multi-PDF upload with extraction/indexing progress and clear validation feedback.
- Page-aware citations with expandable supporting excerpts.
- Local evidence-search mode without an API key, plus optional Groq-backed answers.
- Sample questions, follow-up questions, transcript export, and a reset-session action.
- Clear feedback for empty, invalid, encrypted, scanned, oversized, and unreadable PDFs.
- Uploads are processed in memory and are not saved to the server filesystem.

## Run from a fresh clone

Python 3.11 or newer is recommended. Create a virtual environment and install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

On macOS/Linux, activate with `source .venv/bin/activate` instead. The first index downloads the Sentence Transformers model (`sentence-transformers/all-MiniLM-L6-v2`) from Hugging Face. A network connection is needed for that initial download.

Open the local Streamlit URL printed in the terminal. Without a Groq key, the app searches locally and displays matching passages. To enable generated answers, enter a Groq API key in the sidebar. Alternatively, set `GROQ_API_KEY` in the environment before starting Streamlit. Set `GROQ_MODEL` to choose a model; the default is `openai/gpt-oss-120b`.

## Try the bundled synthetic PDFs

Upload both files from `samples/`:

- `water_quality_sample.pdf`
- `energy_audit_sample.pdf`

Try **“What was the recorded pH?”**, **“How much electricity did the building use?”**, or **“What was the lead measurement?”** Follow with a question such as **“Does the water report say anything about bacteria?”** to see the evidence-based abstention behavior. The files contain fictional examples and no real personal data.

Scanned PDFs need OCR before upload. Limits are 20 MB per PDF, 50 MB total, and 300 pages per file. Password-protected PDFs are not supported.

## Project layout

```text
app.py                 Streamlit UI, per-session state, and progress feedback
utils/pdf_loader.py    In-memory validation and page text extraction
utils/vector_store.py Chunking and FAISS index construction
utils/chatbot.py       Relevance filtering, local evidence mode, Groq answers
tests/                 Retrieval, citations, and upload validation tests
samples/               Bundled fictional PDFs and their generator
```

## Tests

Install the lightweight test dependencies and run the deterministic tests:

```powershell
python -m pip install -r requirements-test.txt
python -m pytest
```

Tests do not require Groq credentials or download the embedding model. For the full app, install `requirements.txt` as described above.

## Privacy and limitations

PDF text and embeddings remain in the Streamlit session's memory and are discarded when the session resets or ends. If Groq is enabled, retrieved excerpts are sent to that provider for answer generation. The app is a document search tool, not professional or clinical advice. Scanned PDFs are rejected with an OCR message; this app does not run OCR.

Built by [Ayush Sankhyan](https://github.com/ayushsankhyan).
