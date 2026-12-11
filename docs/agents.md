# The research agent

The agent answers tasks that need more than one retrieval: comparisons across documents,
calculations over retrieved figures, and questions that need several facts.

## Tools

| Tool | Purpose |
| --- | --- |
| `list_documents()` | What is in the library |
| `search_documents(query, document?, k?)` | Hybrid retrieval, optionally scoped to one document |
| `read_pages(document, start_page, end_page?)` | Full text of up to 3 consecutive pages |
| `compare_documents(topic, document_a, document_b)` | Side-by-side retrieval from two documents |
| `calculator(expression)` | Safe arithmetic (AST-based, no `eval`) |

Every passage a tool returns gets a run-wide number like `[3]`. The final answer cites those
numbers, and the run maps them back to document and page, exactly like the chat endpoint.

## Loop

1. The model receives the task and the tool declarations through native function calling
   (Gemini `FunctionDeclaration`s, or OpenAI-style tools on Groq).
2. While the model returns tool calls, each is executed, recorded in the trace (tool, arguments,
   result preview, latency) and returned as a function response.
3. When the model replies without a tool call, that text is the answer.
4. After `DOCMIND_AGENT_MAX_STEPS` tool calls (default 8) the model is told to answer from the
   evidence gathered; the run is marked `max_steps`.

Provider errors end the run with `stopped_reason: "error"` instead of a server error. Gemini
function-calling turns are echoed back as the model's own `Content` objects, which preserves the
thought signatures Gemini 3 models require between turns.

## Google ADK

`docmind.agents.adk_agent.build_adk_agent` wraps the same toolkit methods as an ADK `Agent`; ADK
derives the function declarations from their signatures and docstrings.

```bash
pip install -e ".[adk]"
docmind ingest evals/data          # the ADK agent reads the same saved index
adk web adk_apps                   # dev UI with the event trace at http://localhost:8000
```

To deploy the ADK agent on its own, use `adk deploy cloud_run --project $PROJECT_ID --region
$REGION adk_apps/docmind_agent`, or `adk deploy agent_engine` for Vertex AI Agent Engine. Set
`DOCMIND_GCS_BUCKET` so it loads the index the API built. Check the current flags with
`adk deploy --help`, since ADK is evolving quickly.

## Evaluating the agent

`evals/agent_tasks.jsonl` holds tasks with expected facts and the tools a good run should use.
`docmind eval --agent` reports task success, whether the expected tools were used, mean steps and
median latency. The unit tests drive the loop with a scripted fake model to check ordering, step
limits, error handling and citation mapping.
