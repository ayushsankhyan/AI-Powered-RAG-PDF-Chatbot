"""LLM-as-judge for faithfulness: is every claim in the answer supported by the cited sources?"""

from __future__ import annotations

import json
import re

from docmind.models import RetrievedChunk
from docmind.providers.base import LLM
from docmind.rag.prompts import format_sources

JUDGE_SYSTEM = """You grade answers produced by a retrieval system. Judge only whether the answer \
is supported by the sources; ignore style. Reply with JSON only."""

JUDGE_TEMPLATE = """<sources>
{sources}
</sources>

<answer>
{answer}
</answer>

List each factual claim in the answer and whether the sources support it. Then reply with one \
JSON object: {{"supported": <int>, "unsupported": <int>, "notes": "<one sentence>"}}"""


def faithfulness(llm: LLM, answer: str, retrieved: list[RetrievedChunk]) -> float | None:
    raw = llm.complete(
        JUDGE_TEMPLATE.format(sources=format_sources(retrieved), answer=answer), system=JUDGE_SYSTEM
    )
    match = re.search(r"\{[^{}]*\"supported\"[^{}]*\}", raw, re.S)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
        supported, unsupported = int(data["supported"]), int(data["unsupported"])
    except (ValueError, KeyError, TypeError):
        return None
    total = supported + unsupported
    return supported / total if total else 1.0
