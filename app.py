from hashlib import sha256
import os

import streamlit as st
from langchain_huggingface import HuggingFaceEmbeddings

from utils.chatbot import ask_question, retrieve_evidence
from utils.pdf_loader import (
    MAX_FILE_BYTES,
    MAX_TOTAL_BYTES,
    PDFValidationError,
    load_pdf,
)
from utils.vector_store import create_vector_store

st.set_page_config(
    page_title="PDF Evidence Chat",
    page_icon="📚",
    layout="wide",
)
st.markdown("""
<style>
  .block-container { padding-top: 2rem; max-width: 1180px; }
  [data-testid="stChatMessage"] { border: 1px solid rgba(120,130,145,.18); border-radius: 12px; }
  @media (max-width: 700px) { .block-container { padding: 1rem .75rem; } }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        encode_kwargs={"normalize_embeddings": True},
    )


def reset_session():
    next_upload_key = st.session_state.get("upload_key", 0) + 1
    for key in (
        "messages", "document_signature", "vector_store", "documents",
        "pending_question", "upload_errors",
    ):
        st.session_state.pop(key, None)
    st.session_state.upload_key = next_upload_key


st.session_state.setdefault("messages", [])
st.session_state.setdefault("upload_key", 0)

with st.sidebar:
    st.title("📚 PDF Evidence Chat")
    st.caption("Ask questions about your documents, with page-level evidence.")
    api_key = st.text_input(
        "Groq API key (optional)",
        type="password",
        value=os.getenv("GROQ_API_KEY", ""),
        help="Without a key, local evidence search remains available.",
    )
    model = st.text_input(
        "Groq model",
        value=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
        disabled=not bool(api_key),
    )
    st.caption("Uploads stay in this Streamlit session. With Groq enabled, retrieved excerpts are sent to Groq for answer generation.")
    st.button("Reset session", on_click=reset_session, use_container_width=True)

st.title("Chat with your PDFs")
st.write("Upload one or more text PDFs. Answers cite the filenames and pages they use.")

uploads = st.file_uploader(
    "Choose PDF documents",
    type=["pdf"],
    accept_multiple_files=True,
    key=f"pdf_upload_{st.session_state.upload_key}",
    help="20 MB per file, 50 MB total, and up to 300 pages per PDF. Scanned PDFs need OCR first.",
)

if not uploads:
    for key in ("document_signature", "vector_store", "documents", "upload_errors"):
        st.session_state.pop(key, None)
    if st.session_state.messages:
        st.session_state.messages = []
    st.info("No documents yet. Upload text PDFs to start a new session.")
    st.markdown("**Try asking:** Which document mentions a timeline? · What are the key findings? · What do the PDFs say about next steps?")
    st.stop()

upload_data = [(item.name, item.getvalue()) for item in uploads]
total_bytes = sum(len(content) for _name, content in upload_data)
signature = tuple((name, sha256(content).digest()) for name, content in upload_data)

if total_bytes > MAX_TOTAL_BYTES:
    st.error("These files exceed the 50 MB total upload limit. Remove some PDFs and try again.")
    st.stop()

if signature != st.session_state.get("document_signature"):
    documents = []
    errors = []
    progress = st.progress(0, text="Checking uploaded files…")
    for index, (filename, content) in enumerate(upload_data, start=1):
        if len(content) > MAX_FILE_BYTES:
            errors.append(f"{filename}: exceeds the 20 MB per-file limit.")
        else:
            try:
                docs = load_pdf(content, filename)
                documents.extend(docs)
            except PDFValidationError as exc:
                errors.append(str(exc))
        progress.progress(int(index / len(upload_data) * 55), text=f"Reading PDF {index} of {len(upload_data)}…")

    for error in errors:
        st.warning(error)
    if not documents:
        progress.empty()
        st.error("No usable PDF text was found. Upload a readable, text-based PDF to continue.")
        st.stop()

    try:
        progress.progress(70, text="Loading the local embedding model…")
        embeddings = get_embeddings()
        progress.progress(85, text="Indexing document passages…")
        vector_store = create_vector_store(documents, embeddings)
    except Exception:
        progress.empty()
        st.error("Could not build the local search index. Check your connection for the first model download, then retry.")
        st.stop()

    progress.progress(100, text="Documents are ready")
    progress.empty()
    st.session_state.vector_store = vector_store
    st.session_state.documents = documents
    st.session_state.document_signature = signature
    st.session_state.messages = []
    st.session_state.upload_errors = errors
elif st.session_state.get("upload_errors"):
    for error in st.session_state.upload_errors:
        st.warning(error)

documents = st.session_state.documents
vector_store = st.session_state.vector_store

document_names = list(dict.fromkeys(doc.metadata["source"] for doc in documents))
columns = st.columns(3)
columns[0].metric("Documents", len(document_names))
columns[1].metric("Pages with text", len(documents))
columns[2].metric("Messages", len(st.session_state.messages))

with st.expander("Uploaded documents", expanded=False):
    for name in document_names:
        page_count = sum(doc.metadata["source"] == name for doc in documents)
        st.write(f"**{name}** · {page_count} pages with selectable text")

st.markdown("#### Suggested questions")
suggestions = st.columns(3)
sample_questions = [
    "What are the key findings?",
    "Which pages mention dates or deadlines?",
    "What information is missing from these documents?",
]
for column, sample in zip(suggestions, sample_questions):
    if column.button(sample, use_container_width=True):
        st.session_state.pending_question = sample

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        for source in message.get("sources", []):
            with st.expander(f"📎 {source['label']}"):
                st.write(source["excerpt"])

question = st.chat_input("Ask a question about the uploaded PDFs")
if not question:
    question = st.session_state.pop("pending_question", None)

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching for supporting passages…"):
                evidence = retrieve_evidence(vector_store, question)
            if evidence:
                answer = ask_question(api_key or None, evidence, question, model)
                sources = [
                    {
                        "label": f"{doc.metadata['source']} · page {doc.metadata['page']}",
                        "excerpt": doc.page_content,
                    }
                    for doc, _score in evidence
                ]
            else:
                answer = ask_question(api_key or None, [], question)
                sources = []
            st.markdown(answer)
            for source in sources:
                with st.expander(f"📎 {source['label']}"):
                    st.write(source["excerpt"])
            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": sources}
            )
        except Exception:
            st.error("The answer service is unavailable. Your uploaded PDFs remain indexed; try again or use local mode without an API key.")
            st.session_state.messages.pop()

if st.session_state.messages:
    chat_export = "\n\n".join(
        f"{message['role'].upper()}\n{message['content']}"
        + ("\nSources: " + "; ".join(source["label"] for source in message.get("sources", [])) if message.get("sources") else "")
        for message in st.session_state.messages
    )
    st.download_button(
        "Download chat transcript",
        data=chat_export,
        file_name="pdf_chat_transcript.txt",
        mime="text/plain",
    )
