"""Compose query resolution, retrieval, synthesis, and inspectable evidence."""

import logging
from time import perf_counter

from utils.chatbot import NO_EVIDENCE_ANSWER, ask_question, retrieve_evidence
from utils.conversation import resolve_question


def run_query(index, question: str, history: list[dict], api_key: str | None, model: str) -> dict:
    started = perf_counter()
    search_question, rewrite_method = resolve_question(question, history, api_key, model)
    evidence, trace = retrieve_evidence(index, search_question, api_key=api_key, with_trace=True)
    answer_model = "local-evidence"
    warning = None
    if not evidence:
        answer = NO_EVIDENCE_ANSWER
    else:
        try:
            answer = ask_question(api_key, evidence, search_question, model)
            answer_model = model if api_key else "local-evidence"
        except Exception as exc:
            logging.getLogger(__name__).warning("Synthesis unavailable (%s); returning source passages.", type(exc).__name__)
            answer = ask_question(None, evidence, search_question)
            warning = "Generated answers are unavailable right now. The retrieved source passages are still available."

    # Keep distinct passages, even when they share a page: each may support a different claim.
    sources = [] if answer == NO_EVIDENCE_ANSWER else [
        {"filename": doc.metadata["source"], "page": doc.metadata["page"],
         "excerpt": doc.page_content, "chunk": doc.metadata.get("chunk")}
        for doc, _score in evidence
    ]
    trace.update({"query_method": rewrite_method, "search_question": search_question,
                  "elapsed_ms": round((perf_counter() - started) * 1000)})
    return {"answer": answer, "citations": sources, "model": answer_model,
            "retrieval": trace, "warning": warning}
