"""Command line interface: `docmind ingest|ask|agent|eval|serve`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from docmind.config import Settings
from docmind.logging_config import configure_logging


def _cmd_ingest(settings: Settings, args: argparse.Namespace) -> int:
    from docmind.service import build_pipeline

    pipeline = build_pipeline(settings)
    for raw in args.paths:
        path = Path(raw)
        files = sorted(path.glob("*.pdf")) if path.is_dir() else [path]
        for file in files:
            info = pipeline.ingest_file(file)
            print(f"{info.source}: {info.pages} pages, {info.chunks} chunks")
    return 0


def _cmd_ask(settings: Settings, args: argparse.Namespace) -> int:
    from docmind.service import build_pipeline

    answer = build_pipeline(settings).ask(args.question)
    print(answer.answer)
    for c in answer.citations:
        print(f"  [{c.marker}] {c.source} p.{c.page}")
    return 0


def _cmd_agent(settings: Settings, args: argparse.Namespace) -> int:
    from docmind.agents import ResearchAgent
    from docmind.service import build_pipeline

    run = ResearchAgent(build_pipeline(settings), max_steps=settings.agent_max_steps).run(args.task)
    for step in run.steps:
        print(f"step {step.step}: {step.tool}({json.dumps(step.arguments)})")
    print()
    print(run.answer)
    for c in run.citations:
        print(f"  [{c.marker}] {c.source} p.{c.page}")
    return 0


def _cmd_eval(settings: Settings, args: argparse.Namespace) -> int:
    from docmind.evals.runner import check_thresholds, run_evals, write_report

    report = run_evals(
        settings, Path(args.eval_dir), answers=args.answers, judge=args.judge, agent=args.agent
    )
    path = write_report(report, Path(args.out))
    print(report.to_markdown())
    print(f"report written to {path}")
    if args.thresholds:
        problems = check_thresholds(report, json.loads(Path(args.thresholds).read_text()))
        if problems:
            print("EVAL GATE FAILED:\n  " + "\n  ".join(problems), file=sys.stderr)
            return 1
        print("eval gate passed")
    return 0


def _cmd_serve(settings: Settings, args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("docmind.api.main:app", host=args.host, port=args.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="docmind", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ingest", help="index PDFs or folders of PDFs")
    p.add_argument("paths", nargs="+")
    p.set_defaults(func=_cmd_ingest)

    p = sub.add_parser("ask", help="ask a question over the index")
    p.add_argument("question")
    p.set_defaults(func=_cmd_ask)

    p = sub.add_parser("agent", help="run the research agent on a task")
    p.add_argument("task")
    p.set_defaults(func=_cmd_agent)

    p = sub.add_parser("eval", help="run the evaluation suites")
    p.add_argument("--eval-dir", default="evals")
    p.add_argument("--out", default="evals/reports")
    p.add_argument("--answers", action="store_true", help="also grade answers (needs an LLM)")
    p.add_argument("--judge", action="store_true", help="add LLM-judged faithfulness")
    p.add_argument("--agent", action="store_true", help="also run agent tasks (needs an LLM)")
    p.add_argument("--thresholds", help="JSON file of minimum scores; non-zero exit on regression")
    p.set_defaults(func=_cmd_eval)

    p = sub.add_parser("serve", help="run the API server")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8080)
    p.set_defaults(func=_cmd_serve)

    args = parser.parse_args(argv)
    settings = Settings()
    configure_logging(settings.log_level, settings.log_json)
    return int(args.func(settings, args))


if __name__ == "__main__":
    raise SystemExit(main())
