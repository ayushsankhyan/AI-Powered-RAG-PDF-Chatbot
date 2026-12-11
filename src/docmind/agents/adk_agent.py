"""The research agent as a Google ADK agent (`pip install 'docmind[adk]'`).

ADK reads each tool's signature and docstring to build its function declarations, so the toolkit
methods are passed in directly. Run locally with `adk web adk_apps` or deploy with
`adk deploy cloud_run` / Vertex AI Agent Engine; see docs/agents.md."""

from __future__ import annotations

from typing import Any

from docmind.agents.research import AGENT_SYSTEM
from docmind.agents.tools import DocumentToolkit


def build_adk_agent(
    toolkit: DocumentToolkit, model: str, name: str = "docmind_research_agent"
) -> Any:
    from google.adk.agents import Agent

    return Agent(
        name=name,
        model=model,
        description="Answers multi-step questions over the indexed PDF library with citations.",
        instruction=AGENT_SYSTEM,
        tools=[
            toolkit.list_documents,
            toolkit.search_documents,
            toolkit.read_pages,
            toolkit.compare_documents,
            toolkit.calculator,
        ],
    )
