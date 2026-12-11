"""Streamlit UI for docmind: cited chat over PDFs, a research agent with a visible trace, and the
latest evaluation report.

Runs the pipeline in-process, so it deploys unchanged to Streamlit Community Cloud. The same
pipeline is served as a REST API by `docmind.api.main` for Cloud Run.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))  # lets `streamlit run app.py` work without `pip install -e .`

import streamlit as st  # noqa: E402

from docmind.agents import ResearchAgent  # noqa: E402
from docmind.config import Settings  # noqa: E402
from docmind.ingestion.loader import safe_filename  # noqa: E402
from docmind.models import ChatTurn  # noqa: E402
from docmind.providers.factory import ProviderConfigError  # noqa: E402
from docmind.service import build_pipeline  # noqa: E402

st.set_page_config(page_title="docmind · Agentic RAG over PDFs", page_icon="📄", layout="wide")


def _secret(name: str) -> str | None:
    """Read a key from the environment or Streamlit secrets, without failing if neither exists."""
    if os.environ.get(name):
        return os.environ[name]
    try:
        return st.secrets.get(name)  # type: ignore[no-any-return]
    except Exception:
        return None


# ---------------------------------------------------------------------------------------------
# Sidebar: provider and key
# ---------------------------------------------------------------------------------------------
st.sidebar.title("📄 docmind")
st.sidebar.caption("Agentic RAG over your PDFs")

provider = st.sidebar.radio(
    "LLM provider",
    ["gemini", "groq", "fake"],
    format_func={
        "gemini": "Gemini",
        "groq": "Groq (Llama 3.3)",
        "fake": "Offline demo (no key)",
    }.get,
    help="Offline demo answers extractively with no API calls, for trying the UI.",
)
base_settings = Settings()
env_key = {"gemini": _secret("GOOGLE_API_KEY"), "groq": _secret("GROQ_API_KEY")}.get(provider)
# On Cloud Run, Gemini is reached through Vertex AI with the service account: no key needed.
server_creds = bool(env_key) or (provider == "gemini" and base_settings.vertex_enabled)
api_key = None
if provider != "fake":
    api_key = (
        st.sidebar.text_input(
            f"{'Gemini' if provider == 'gemini' else 'Groq'} API key",
            type="password",
            placeholder="Using the server credentials" if server_creds else "Paste your key",
            help="Gemini keys: aistudio.google.com · Groq keys: console.groq.com. "
            "Keys stay in this session's memory and are never stored.",
        )
        or env_key
    )

gemini_key = api_key if provider == "gemini" else _secret("GOOGLE_API_KEY")
if gemini_key or base_settings.vertex_enabled:
    embedding = "gemini"
else:
    embedding = "hash" if provider == "fake" else "fastembed"
st.sidebar.caption(f"Embeddings: **{embedding}**")
mode = st.sidebar.toggle("Research agent mode", help="Plans, calls tools and cites its evidence.")

if st.sidebar.button("Clear chat and documents"):
    for key in ("pipeline", "pipeline_key", "messages"):
        st.session_state.pop(key, None)
    st.rerun()


def get_pipeline():  # type: ignore[no-untyped-def]
    config_key = (provider, api_key, embedding)
    if st.session_state.get("pipeline_key") != config_key:
        settings = Settings(
            llm_provider=provider,
            embedding_provider=embedding,
            google_api_key=gemini_key,
            groq_api_key=api_key if provider == "groq" else None,
        )
        st.session_state.pipeline = build_pipeline(settings, persist=False)
        st.session_state.pipeline_key = config_key
        st.session_state.messages = []
    return st.session_state.pipeline


st.session_state.setdefault("messages", [])

# ---------------------------------------------------------------------------------------------
# Main area
# ---------------------------------------------------------------------------------------------
st.title("Chat with your PDFs, or hand them to a research agent")
st.caption(
    "Hybrid retrieval (dense + BM25 with rank fusion), reranking, page-level citations, "
    "and a tool-using agent. Built with Gemini, FAISS, FastAPI and Streamlit."
)

if provider != "fake" and not api_key and not server_creds:
    st.info("Add an API key in the sidebar, or pick **Offline demo** to try it without one.")
    st.stop()

try:
    pipeline = get_pipeline()
except ProviderConfigError as exc:
    st.error(str(exc))
    st.stop()

chat_tab, docs_tab, eval_tab = st.tabs(["💬 Chat", "📚 Documents", "📊 Evaluation"])

with docs_tab:
    uploads = st.file_uploader("Upload PDFs", type=["pdf"], accept_multiple_files=True)
    sample_dir = ROOT / "evals" / "data"
    if st.button("Load the sample Northwind documents") and sample_dir.exists():
        with st.spinner("Indexing samples..."):
            for path in sorted(sample_dir.glob("*.pdf")):
                pipeline.ingest_file(path)
    if uploads:
        with st.spinner("Indexing..."):
            for upload in uploads:
                pipeline.ingest_pdf(upload.getvalue(), safe_filename(upload.name))
    docs = list(pipeline.index.documents.values())
    c1, c2, c3 = st.columns(3)
    c1.metric("Documents", len(docs))
    c2.metric("Pages", sum(d.pages for d in docs))
    c3.metric("Chunks", len(pipeline.index))
    for d in docs:
        note = f" · {d.empty_pages} pages without text (scanned?)" if d.empty_pages else ""
        st.write(f"• **{d.source}**: {d.pages} pages, {d.words:,} words{note}")

with eval_tab:
    report = ROOT / "evals" / "reports" / "latest.md"
    if report.exists():
        st.markdown(report.read_text(encoding="utf-8"))
    else:
        st.write("Run `docmind eval` to generate a report.")

with chat_tab:
    if not pipeline.index.documents:
        st.info("Upload PDFs or load the samples in the **Documents** tab to start.")
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                with st.expander("Sources"):
                    st.markdown(message["sources"])
            if message.get("trace"):
                with st.expander("Agent trace"):
                    st.markdown(message["trace"])

    placeholder = "Give the agent a multi-step task..." if mode else "Ask about your documents..."
    question = st.chat_input(placeholder, disabled=not pipeline.index.documents)
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            if mode:
                with st.spinner("Researching..."):
                    run = ResearchAgent(pipeline, max_steps=pipeline.settings.agent_max_steps).run(
                        question
                    )
                st.markdown(run.answer)
                citations, text = run.citations, run.answer
                trace = (
                    "\n".join(
                        f"{s.step}. `{s.tool}` {s.arguments} ({s.latency_ms} ms)" for s in run.steps
                    )
                    or "No tool calls."
                )
                with st.expander("Agent trace"):
                    st.markdown(trace)
            else:
                history = [
                    ChatTurn(role=m["role"], content=m["content"])
                    for m in st.session_state.messages[:-1]
                ]
                with st.spinner("Searching..."):
                    answer = pipeline.ask(question, history)
                st.markdown(answer.answer)
                citations, text, trace = answer.citations, answer.answer, None
            sources = "\n".join(
                f"**[{c.marker}]** {c.source}, page {c.page}: _{c.snippet[:200]}..._"
                for c in citations
            )
            if sources:
                with st.expander("Sources"):
                    st.markdown(sources)
        st.session_state.messages.append(
            {"role": "assistant", "content": text, "sources": sources, "trace": trace}
        )

    if st.session_state.messages:
        transcript = "\n\n".join(
            f"{m['role'].upper()}\n{m['content']}" for m in st.session_state.messages
        )
        st.download_button("Download chat", transcript, file_name="chat_history.txt")
