"""ADK entry point for the docmind research agent.

`adk web adk_apps` serves a dev UI with the full event trace; `adk deploy cloud_run` or
`adk deploy agent_engine` deploys it (see docs/agents.md). The agent reads the same saved index as
the API, so ingest documents first with `docmind ingest <folder>` or through the API, and point both
at the same DOCMIND_DATA_DIR or DOCMIND_GCS_BUCKET.
"""

from docmind.agents.adk_agent import build_adk_agent
from docmind.agents.tools import DocumentToolkit
from docmind.config import get_settings
from docmind.service import build_pipeline

_settings = get_settings()
root_agent = build_adk_agent(
    DocumentToolkit(build_pipeline(_settings)), model=_settings.gemini_model
)
