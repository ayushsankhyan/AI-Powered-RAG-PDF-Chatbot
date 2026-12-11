"""Evaluation runner.

Three suites:
* retrieval: page-level hit rate, recall, MRR and nDCG for each retrieval configuration. Runs
  offline with the hashing embedder, so CI can gate on it with no API key.
* answers: fact recall, citation precision, refusal accuracy on unanswerable questions, and
  optionally LLM-judged faithfulness. Needs a real LLM.
* agent: task success (expected facts present) and tool use on multi-step tasks.
"""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from docmind.agents import ResearchAgent
from docmind.config import Settings
from docmind.evals import metrics
from docmind.evals.dataset import AgentTask, GoldenItem, load_jsonl
from docmind.evals.judge import faithfulness
from docmind.rag.citations import is_refusal
from docmind.rag.pipeline import RAGPipeline
from docmind.retrieval import HybridRetriever, build_reranker
from docmind.service import build_pipeline

RETRIEVAL_CONFIGS: list[tuple[str, str, str]] = [
    # (label, mode, reranker)
    ("dense", "dense", "none"),
    ("bm25", "sparse", "none"),
    ("hybrid", "hybrid", "none"),
    ("hybrid + lexical rerank", "hybrid", "lexical"),
]


@dataclass
class EvalReport:
    settings: dict[str, Any]
    retrieval: dict[str, dict[str, float]] = field(default_factory=dict)
    answers: dict[str, float] | None = None
    agent: dict[str, float] | None = None
    failures: list[dict[str, Any]] = field(default_factory=list)

    def to_markdown(self) -> str:
        lines = ["# Evaluation report", ""]
        lines.append(
            f"LLM `{self.settings['llm']}` · embedder `{self.settings['embedder']}` · "
            f"top_k {self.settings['top_k']} · chunk size {self.settings['chunk_size']}"
        )
        if self.settings["embedder"].startswith("hash"):
            lines += [
                "",
                "> Offline run: hashing embedder, no learned model. It checks the pipeline and "
                "gates regressions in CI; run `make eval-live` for real Gemini numbers.",
            ]
        lines += ["", "## Retrieval (page level)", ""]
        lines.append("| Configuration | Hit rate | Recall | MRR | nDCG |")
        lines.append("| --- | --- | --- | --- | --- |")
        for label, m in self.retrieval.items():
            cells = " | ".join(f"{m[key]:.3f}" for key in ("hit_rate", "recall", "mrr", "ndcg"))
            lines.append(f"| {label} | {cells} |")
        if self.answers is not None:
            lines += ["", "## Answers", "", "| Metric | Value |", "| --- | --- |"]
            for key, value in self.answers.items():
                lines.append(f"| {key} | {value:.3f} |")
        if self.agent is not None:
            lines += ["", "## Agent", "", "| Metric | Value |", "| --- | --- |"]
            for key, value in self.agent.items():
                lines.append(f"| {key} | {value:.3f} |")
        if self.failures:
            lines += ["", "## Failures", ""]
            for f in self.failures[:20]:
                lines.append(f"- `{f['id']}` ({f['suite']}): {f['reason']}")
        return "\n".join(lines) + "\n"


def _mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def build_eval_pipeline(settings: Settings, data_dir: Path) -> RAGPipeline:
    pipeline = build_pipeline(settings, persist=False)
    for path in sorted(data_dir.glob("*.pdf")):
        pipeline.ingest_file(path)
    return pipeline


def eval_retrieval(
    pipeline: RAGPipeline, items: list[GoldenItem], k: int, report: EvalReport
) -> None:
    answerable = [i for i in items if i.answerable]
    for label, mode, reranker in RETRIEVAL_CONFIGS:
        retriever = HybridRetriever(
            pipeline.index,
            pipeline.embedder,
            build_reranker(reranker, pipeline.settings.cross_encoder_model),
            candidate_k=pipeline.settings.candidate_k,
            rrf_k=pipeline.settings.rrf_k,
            mode=mode,
        )
        scores: dict[str, list[float]] = {"hit_rate": [], "recall": [], "mrr": [], "ndcg": []}
        for item in answerable:
            hits = retriever.retrieve(item.question, k)
            scores["hit_rate"].append(metrics.hit_rate(hits, item.expected))
            scores["recall"].append(metrics.recall(hits, item.expected))
            scores["mrr"].append(metrics.mrr(hits, item.expected))
            scores["ndcg"].append(metrics.ndcg(hits, item.expected))
            if label == RETRIEVAL_CONFIGS[-1][0] and not metrics.hit_rate(hits, item.expected):
                report.failures.append(
                    {"id": item.id, "suite": "retrieval", "reason": "no expected page in top k"}
                )
        report.retrieval[label] = {key: _mean(v) for key, v in scores.items()}


def eval_answers(
    pipeline: RAGPipeline, items: list[GoldenItem], judge: bool, report: EvalReport
) -> None:
    fact, cite, refusal_ok, faithful, latency = [], [], [], [], []
    for item in items:
        answer = pipeline.ask(item.question)
        latency.append(answer.latency_ms)
        if item.answerable:
            fact.append(metrics.fact_recall(answer.answer, item.facts))
            if answer.citations:
                cite.append(metrics.citation_precision(answer.citations, item.expected))
            if fact[-1] < 1.0:
                report.failures.append(
                    {"id": item.id, "suite": "answers", "reason": f"fact recall {fact[-1]:.2f}"}
                )
            if judge:
                score = faithfulness(pipeline.llm, answer.answer, answer.retrieved)
                if score is not None:
                    faithful.append(score)
        else:
            refusal_ok.append(float(is_refusal(answer.answer)))
            if not refusal_ok[-1]:
                report.failures.append(
                    {
                        "id": item.id,
                        "suite": "answers",
                        "reason": "answered an unanswerable question",
                    }
                )
    report.answers = {
        "fact_recall": _mean(fact),
        "citation_precision": _mean(cite),
        "refusal_accuracy": _mean(refusal_ok),
        "p50_latency_ms": statistics.median(latency) if latency else 0.0,
    }
    if judge:
        report.answers["faithfulness"] = _mean(faithful)


def eval_agent(
    pipeline: RAGPipeline, tasks: list[AgentTask], max_steps: int, report: EvalReport
) -> None:
    success, tool_ok, steps, latency = [], [], [], []
    agent = ResearchAgent(pipeline, max_steps=max_steps)
    for task in tasks:
        run = agent.run(task.task)
        if task.facts_mode == "any":
            ok = metrics.fact_recall(run.answer, task.facts) > 0
        else:
            ok = metrics.fact_recall(run.answer, task.facts) == 1.0
        success.append(float(ok))
        used = {s.tool for s in run.steps}
        tool_ok.append(float(set(task.expect_tools) <= used))
        steps.append(float(len(run.steps)))
        latency.append(float(run.latency_ms))
        if not ok:
            report.failures.append(
                {"id": task.id, "suite": "agent", "reason": f"missing facts; {run.stopped_reason}"}
            )
    report.agent = {
        "task_success": _mean(success),
        "expected_tools_used": _mean(tool_ok),
        "mean_steps": _mean(steps),
        "p50_latency_ms": statistics.median(latency) if latency else 0.0,
    }


def run_evals(
    settings: Settings,
    eval_dir: Path,
    answers: bool = False,
    judge: bool = False,
    agent: bool = False,
) -> EvalReport:
    pipeline = build_eval_pipeline(settings, eval_dir / "data")
    items = load_jsonl(eval_dir / "golden.jsonl", GoldenItem)
    report = EvalReport(
        settings={
            "llm": pipeline.llm.name,
            "embedder": pipeline.embedder.name,
            "top_k": settings.top_k,
            "chunk_size": settings.chunk_size,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
    )
    eval_retrieval(pipeline, items, settings.top_k, report)
    if answers:
        eval_answers(pipeline, items, judge, report)
    if agent:
        tasks = load_jsonl(eval_dir / "agent_tasks.jsonl", AgentTask)
        eval_agent(pipeline, tasks, settings.agent_max_steps, report)
    return report


def check_thresholds(report: EvalReport, thresholds: dict[str, Any]) -> list[str]:
    """Return a list of human-readable regressions; empty means the gate passes."""
    problems = []
    for config, minimums in thresholds.get("retrieval", {}).items():
        got = report.retrieval.get(config, {})
        for metric, minimum in minimums.items():
            value = got.get(metric, 0.0)
            if value < minimum:
                problems.append(f"retrieval[{config}].{metric} = {value:.3f} < {minimum}")
    return problems


def write_report(report: EvalReport, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "latest.json").write_text(
        json.dumps(report.__dict__, indent=2, default=str), encoding="utf-8"
    )
    path = out_dir / "latest.md"
    path.write_text(report.to_markdown(), encoding="utf-8")
    return path
