"""Deterministic retrieval benchmark over the bundled fictional PDFs."""

from pathlib import Path

from utils.chatbot import retrieve_evidence
from utils.pdf_loader import load_pdf
from utils.vector_store import build_evidence_index

ROOT = Path(__file__).resolve().parents[1]
CASES = [
    {"query": "What was the recorded pH measurement?", "relevant": {("water_quality_sample.pdf", 1)}},
    {"query": "What was the lead reporting limit?", "relevant": {("water_quality_sample.pdf", 1)}},
    {"query": "How much electricity did the building use?", "relevant": {("energy_audit_sample.pdf", 1)}},
    {"query": "Which HVAC and lighting follow-up actions were recommended?", "relevant": {("energy_audit_sample.pdf", 2)}},
    {"query": "What is the secret launch code?", "relevant": set()},
]


def evaluate() -> dict[str, float]:
    pages = []
    for path in sorted((ROOT / "samples").glob("*.pdf")):
        pages.extend(load_pdf(path.read_bytes(), path.name))
    index, _mode = build_evidence_index(pages)
    reciprocal_ranks = []
    recalls = []
    abstention_correct = []
    for case in CASES:
        actual = retrieve_evidence(index, case["query"], limit=5)
        found = [(doc.metadata["source"], doc.metadata["page"]) for doc, _score in actual]
        relevant = case["relevant"]
        if relevant:
            recalls.append(len(relevant.intersection(found)) / len(relevant))
            reciprocal_ranks.append(next((1 / rank for rank, item in enumerate(found, 1) if item in relevant), 0.0))
        else:
            abstention_correct.append(not found)
    return {
        "recall_at_5": sum(recalls) / len(recalls) if recalls else 0.0,
        "mean_reciprocal_rank": sum(reciprocal_ranks) / len(reciprocal_ranks) if reciprocal_ranks else 0.0,
        "unsupported_query_abstention_accuracy": sum(abstention_correct) / len(abstention_correct) if abstention_correct else 0.0,
        "cases": float(len(CASES)),
    }


if __name__ == "__main__":
    import json

    print(json.dumps(evaluate(), indent=2))
