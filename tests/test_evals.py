import json
from pathlib import Path

from docmind.evals import metrics
from docmind.evals.dataset import ExpectedPage, GoldenItem, load_jsonl
from docmind.evals.runner import check_thresholds, run_evals, write_report
from docmind.models import Chunk, RetrievedChunk

ROOT = Path(__file__).resolve().parent.parent


def rc(source, page):
    return RetrievedChunk(
        chunk=Chunk(chunk_id=f"{source}{page}", doc_id="d", source=source, page=page, text=""),
        score=1.0,
    )


def test_retrieval_metrics():
    expected = [ExpectedPage(source="a", page=2), ExpectedPage(source="b", page=1)]
    hits = [rc("a", 1), rc("a", 2), rc("c", 9)]
    assert metrics.hit_rate(hits, expected) == 1.0
    assert metrics.recall(hits, expected) == 0.5
    assert metrics.mrr(hits, expected) == 0.5
    assert 0 < metrics.ndcg(hits, expected) < 1
    assert metrics.ndcg([rc("a", 2), rc("b", 1)], expected) == 1.0


def test_answer_metrics():
    assert (
        metrics.fact_recall("Payload is 600 KG and 2  years", ["600 kg", "2 years", "x"]) == 2 / 3
    )


def test_golden_set_is_valid():
    items = load_jsonl(ROOT / "evals" / "golden.jsonl", GoldenItem)
    assert len(items) >= 20
    assert len({i.id for i in items}) == len(items)
    assert any(not i.answerable for i in items)


def test_offline_eval_passes_the_ci_thresholds(settings, tmp_path):
    report = run_evals(settings, ROOT / "evals", answers=True, agent=True)
    thresholds = json.loads((ROOT / "evals" / "thresholds.json").read_text())
    assert check_thresholds(report, thresholds) == []
    assert report.answers is not None and report.agent is not None
    path = write_report(report, tmp_path)
    assert "| hybrid + lexical rerank |" in path.read_text()


def test_threshold_gate_reports_regressions(settings):
    report = run_evals(settings, ROOT / "evals")
    problems = check_thresholds(report, {"retrieval": {"hybrid": {"mrr": 1.01}}})
    assert problems and "hybrid" in problems[0]
