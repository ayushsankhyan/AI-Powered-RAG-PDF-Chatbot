# AI-Powered RAG PDF Chatbot

Ask questions across multiple text-based PDFs. The app splits extracted pages into chunks, embeds them with Sentence Transformers, and retrieves related passages using FAISS. Groq generates an answer from the retrieved context, and the app displays source filenames and page numbers.

[Streamlit deployment](https://ai-powered-rag-pdf-chatbot-fesbska7gdduc2ebns6dlk.streamlit.app/)

## Run locally

From the repository root, create and activate a virtual environment. On macOS or Linux, use `source .venv/bin/activate`.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Try it

Upload one or more text PDFs, enter a Groq API key in the sidebar, and ask a question with a verifiable answer in the documents. Compare the answer against the displayed page references. The chat can be downloaded as a text file. Try a question that the uploaded pages cannot answer to check how the model handles missing information.

The first indexing run downloads the embedding model from Hugging Face. The app reuses the index for an unchanged set of documents and clears the chat when that set changes.

## Repository layout

```text
app.py                 Streamlit interface and per-session index
utils/pdf_loader.py    In-memory PDF text extraction and page metadata
utils/vector_store.py  Chunking and FAISS index
utils/chatbot.py       Context prompt and Groq request
requirements.txt       Runtime dependencies
```

## Scope and limitations

Scanned PDFs require OCR before upload. Retrieved pages are provided as references for review. Document chunks included in the prompt are sent to Groq. Set `GROQ_MODEL` to override the default `openai/gpt-oss-120b`.

Built by [Ayush Sankhyan](https://github.com/ayushsankhyan).
