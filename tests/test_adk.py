import pytest

pytest.importorskip("google.adk")

from docmind.agents.adk_agent import build_adk_agent
from docmind.agents.tools import DocumentToolkit


def test_adk_agent_exposes_the_document_tools(pipeline):
    from google.adk.tools.function_tool import FunctionTool

    agent = build_adk_agent(DocumentToolkit(pipeline), model="gemini-test")
    names = [t.__name__ for t in agent.tools]
    assert names == [
        "list_documents",
        "search_documents",
        "read_pages",
        "compare_documents",
        "calculator",
    ]
    declaration = FunctionTool(agent.tools[1])._get_declaration()
    assert declaration.name == "search_documents"
