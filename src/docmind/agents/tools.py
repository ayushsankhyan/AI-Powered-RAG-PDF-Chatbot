"""Document tools the research agent can call. The same functions back both the built-in agent
loop and the Google ADK agent, so behaviour and tests are shared.

Every search result gets a run-wide citation number, so the agent's final answer can cite [n] and
the API can map each number back to a page."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from docmind.agents.calculator import evaluate
from docmind.models import Chunk, Citation
from docmind.providers.base import ToolSpec
from docmind.rag.pipeline import RAGPipeline

MAX_TOOL_OUTPUT = 6000


class CitationRegistry:
    def __init__(self) -> None:
        self._by_chunk: dict[str, int] = {}
        self._chunks: dict[int, Chunk] = {}

    def number(self, chunk: Chunk) -> int:
        if chunk.chunk_id not in self._by_chunk:
            n = len(self._by_chunk) + 1
            self._by_chunk[chunk.chunk_id] = n
            self._chunks[n] = chunk
        return self._by_chunk[chunk.chunk_id]

    def citation(self, n: int) -> Citation | None:
        chunk = self._chunks.get(n)
        if chunk is None:
            return None
        return Citation(
            marker=n,
            chunk_id=chunk.chunk_id,
            source=chunk.source,
            page=chunk.page,
            snippet=chunk.text[:280],
        )


class DocumentToolkit:
    def __init__(self, pipeline: RAGPipeline, registry: CitationRegistry | None = None) -> None:
        self.pipeline = pipeline
        self.registry = registry or CitationRegistry()

    # Each public tool returns plain text, which is what the model reads.

    def list_documents(self) -> str:
        """List the indexed documents with their page counts."""
        docs = list(self.pipeline.index.documents.values())
        if not docs:
            return "No documents are indexed."
        return "\n".join(f"- {d.source} ({d.pages} pages, id {d.doc_id})" for d in docs)

    def search_documents(self, query: str, document: str = "", k: int = 5) -> str:
        """Search the indexed documents for passages relevant to the query.

        Args:
            query: What to look for, phrased as a search query.
            document: Optional document file name to restrict the search to.
            k: Number of passages to return, 1 to 10.
        """
        doc_ids = None
        if document:
            info = self.pipeline.index.find_document(document)
            if info is None:
                return f"No document matches '{document}'. Call list_documents to see names."
            doc_ids = {info.doc_id}
        hits = self.pipeline.retrieve(query, k=max(1, min(int(k), 10)), doc_ids=doc_ids)
        if not hits:
            return "No matching passages."
        return self._format([h.chunk for h in hits])

    def read_pages(self, document: str, start_page: int, end_page: int = 0) -> str:
        """Read the full text of a page range of one document (at most 3 pages per call).

        Args:
            document: Document file name.
            start_page: First page to read, 1-based.
            end_page: Last page to read; defaults to start_page.
        """
        info = self.pipeline.index.find_document(document)
        if info is None:
            return f"No document matches '{document}'. Call list_documents to see names."
        start = max(1, int(start_page))
        end = min(max(start, int(end_page or start)), start + 2, info.pages)
        chunks = [c for c in self.pipeline.index.chunks_for(info.doc_id) if start <= c.page <= end]
        if not chunks:
            return f"No extractable text on pages {start}-{end} of {info.source}."
        return self._format(chunks)

    def compare_documents(self, topic: str, document_a: str, document_b: str) -> str:
        """Retrieve what two documents each say about one topic, side by side.

        Args:
            topic: The aspect to compare, for example "refund policy".
            document_a: First document file name.
            document_b: Second document file name.
        """
        sections = []
        for name in (document_a, document_b):
            sections.append(f"## {name}\n{self.search_documents(topic, document=name, k=3)}")
        return "\n\n".join(sections)

    def calculator(self, expression: str) -> str:
        """Evaluate an arithmetic expression, for example "(1250 - 980) / 980 * 100".

        Args:
            expression: The arithmetic expression to evaluate.
        """
        try:
            value = evaluate(expression)
        except (ValueError, SyntaxError, ZeroDivisionError, TypeError, OverflowError) as exc:
            return f"Error: {exc}"
        return f"{value:.6g}"

    def _format(self, chunks: list[Chunk]) -> str:
        blocks = []
        for c in chunks:
            n = self.registry.number(c)
            blocks.append(f"[{n}] {c.source}, page {c.page}\n{c.text}")
        return "\n\n".join(blocks)[:MAX_TOOL_OUTPUT]

    # --- tool registry ---------------------------------------------------------------------

    def functions(self) -> dict[str, Callable[..., str]]:
        return {
            "list_documents": self.list_documents,
            "search_documents": self.search_documents,
            "read_pages": self.read_pages,
            "compare_documents": self.compare_documents,
            "calculator": self.calculator,
        }

    def specs(self) -> list[ToolSpec]:
        return TOOL_SPECS

    def call(self, name: str, arguments: dict[str, Any]) -> str:
        fn = self.functions().get(name)
        if fn is None:
            return f"Error: unknown tool '{name}'."
        try:
            return fn(**arguments)
        except TypeError as exc:
            return f"Error: bad arguments for {name}: {exc}"


def _obj(properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": required}


TOOL_SPECS = [
    ToolSpec("list_documents", "List the indexed documents with their page counts.", _obj({}, [])),
    ToolSpec(
        "search_documents",
        "Search the indexed documents for passages relevant to a query. Returns numbered "
        "passages you can cite as [n].",
        _obj(
            {
                "query": {"type": "string", "description": "What to look for."},
                "document": {
                    "type": "string",
                    "description": "Optional document file name to restrict the search to.",
                },
                "k": {"type": "integer", "description": "Passages to return, 1 to 10."},
            },
            ["query"],
        ),
    ),
    ToolSpec(
        "read_pages",
        "Read the full text of up to 3 consecutive pages of one document.",
        _obj(
            {
                "document": {"type": "string", "description": "Document file name."},
                "start_page": {"type": "integer", "description": "First page, 1-based."},
                "end_page": {"type": "integer", "description": "Last page (optional)."},
            },
            ["document", "start_page"],
        ),
    ),
    ToolSpec(
        "compare_documents",
        "Retrieve what two documents each say about one topic, side by side.",
        _obj(
            {
                "topic": {"type": "string"},
                "document_a": {"type": "string"},
                "document_b": {"type": "string"},
            },
            ["topic", "document_a", "document_b"],
        ),
    ),
    ToolSpec(
        "calculator",
        "Evaluate an arithmetic expression. Use it for any computation instead of mental math.",
        _obj({"expression": {"type": "string"}}, ["expression"]),
    ),
]
