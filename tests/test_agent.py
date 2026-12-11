import pytest

from docmind.agents import ResearchAgent
from docmind.agents.calculator import evaluate
from docmind.agents.tools import DocumentToolkit
from docmind.providers.base import LLMResult, ToolCall
from docmind.providers.llms import FakeLLM


def call(name, **args):
    return LLMResult(tool_calls=[ToolCall(id=f"c-{name}", name=name, arguments=args)])


def test_agent_runs_tools_in_order_and_maps_citations(pipeline):
    script = [
        call("search_documents", query="revenue FY2026 FY2025"),
        call("calculator", expression="(412 - 298) / 298 * 100"),
        LLMResult(text="Revenue grew 38.3% from 298 to 412 crore [1]."),
    ]
    run = ResearchAgent(pipeline, llm=FakeLLM(script=script)).run("How fast did revenue grow?")
    assert [s.tool for s in run.steps] == ["search_documents", "calculator"]
    assert run.steps[1].result_preview == "38.255"
    assert run.stopped_reason == "final_answer"
    assert run.citations and run.citations[0].source == "northwind_annual_report_fy2026.pdf"


def test_agent_stops_at_max_steps(pipeline):
    def always_search(history):
        return call("search_documents", query="robot")

    run = ResearchAgent(pipeline, llm=FakeLLM(script=always_search), max_steps=3).run("loop")
    assert run.stopped_reason == "max_steps"
    assert len(run.steps) == 3


def test_agent_reports_provider_errors_without_raising(pipeline):
    def boom(history):
        raise RuntimeError("quota exceeded")

    run = ResearchAgent(pipeline, llm=FakeLLM(script=boom)).run("anything")
    assert run.stopped_reason == "error" and "quota exceeded" in run.answer


def test_unknown_tool_and_bad_arguments_come_back_as_text(pipeline):
    toolkit = DocumentToolkit(pipeline)
    assert toolkit.call("rm_rf", {}).startswith("Error: unknown tool")
    assert toolkit.call("calculator", {"nope": 1}).startswith("Error: bad arguments")


def test_document_tools(pipeline):
    toolkit = DocumentToolkit(pipeline)
    assert "northwind_r7_product_spec.pdf" in toolkit.list_documents()
    scoped = toolkit.search_documents("warranty", document="r7_product")
    assert scoped.startswith("[1] northwind_r7_product_spec.pdf")
    assert "No document matches" in toolkit.search_documents("x", document="missing.pdf")
    pages = toolkit.read_pages("northwind_annual_report_fy2026.pdf", 2, 9)
    assert "page 2" in pages and "page 4" in pages and "page 5" not in pages
    both = toolkit.compare_documents("offices", "handbook", "annual_report")
    assert "## handbook" in both and "## annual_report" in both


@pytest.mark.parametrize(
    "expr,expected",
    [
        ("1+2*3", 7),
        ("(412-298)/298*100", 38.255),
        ("2^10", 1024),
        ("sqrt(16)", 4),
        ("1,250 + 750", 2000),
    ],
)
def test_calculator(expr, expected):
    assert evaluate(expr) == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize("expr", ["__import__('os')", "open('x')", "2**1000", "a+1"])
def test_calculator_rejects_unsafe_input(expr):
    with pytest.raises(ValueError):
        evaluate(expr)
