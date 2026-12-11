from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class ExpectedPage(BaseModel):
    source: str
    page: int


class GoldenItem(BaseModel):
    id: str
    type: Literal["single-hop", "multi-hop", "comparison", "unanswerable"]
    question: str
    expected: list[ExpectedPage] = Field(default_factory=list)
    facts: list[str] = Field(default_factory=list)

    @property
    def answerable(self) -> bool:
        return self.type != "unanswerable"


class AgentTask(BaseModel):
    id: str
    task: str
    facts: list[str]
    facts_mode: Literal["all", "any"] = "all"
    expect_tools: list[str] = Field(default_factory=list)


def load_jsonl(path: Path, model: type[BaseModel]) -> list:
    with path.open(encoding="utf-8") as fh:
        return [model.model_validate(json.loads(line)) for line in fh if line.strip()]
