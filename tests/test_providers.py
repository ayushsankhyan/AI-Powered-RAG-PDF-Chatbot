"""Provider adapters tested against stub clients: checks the request shapes we send and how
responses are parsed, without network access."""

from types import SimpleNamespace as NS

import numpy as np
import pytest

from docmind.config import Settings
from docmind.providers.base import ToolCall, ToolSpec
from docmind.providers.embeddings import GeminiEmbedder
from docmind.providers.factory import ProviderConfigError, build_embedder, build_llm
from docmind.providers.llms import GeminiLLM, GroqLLM

SPEC = ToolSpec(
    "calculator", "math", {"type": "object", "properties": {"expression": {"type": "string"}}}
)


class StubGeminiModels:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def generate_content(self, **kwargs):
        kwargs["contents"] = list(kwargs["contents"])  # snapshot: the session keeps appending
        self.calls.append(kwargs)
        return self.responses.pop(0)

    def embed_content(self, **kwargs):
        self.calls.append(kwargs)
        n = len(kwargs["contents"])
        return NS(embeddings=[NS(values=[3.0, 4.0]) for _ in range(n)])


def gemini_response(text=None, calls=None):
    content = NS(role="model", parts=[])
    return NS(
        text=text,
        function_calls=calls,
        candidates=[NS(content=content)],
        usage_metadata=NS(prompt_token_count=10, candidates_token_count=5),
    )


def test_gemini_tool_session_round_trip():
    models = StubGeminiModels(
        [
            gemini_response(calls=[NS(id="a1", name="calculator", args={"expression": "1+1"})]),
            gemini_response(text="It is 2."),
        ]
    )
    llm = GeminiLLM(NS(models=models), "gemini-test")
    session = llm.tool_session("system", [SPEC])
    first = session.send_user("what is 1+1")
    assert first.tool_calls == [
        ToolCall(id="a1", name="calculator", arguments={"expression": "1+1"})
    ]
    assert first.text == ""
    second = session.send_tool_results([(first.tool_calls[0], "2")])
    assert second.text == "It is 2." and second.usage["input_tokens"] == 10
    config = models.calls[0]["config"]
    assert config.automatic_function_calling.disable is True
    assert config.tools[0].function_declarations[0].name == "calculator"
    # user, model, function response: the model turn is echoed back verbatim
    sent = models.calls[1]["contents"]
    assert [c.role for c in sent] == ["user", "model", "user"]
    assert sent[2].parts[0].function_response.id == "a1"


def test_gemini_embedder_batches_normalises_and_sets_task_type():
    models = StubGeminiModels([])
    embedder = GeminiEmbedder(NS(models=models), "gemini-embedding-001", dim=2)
    embedder.batch_size = 2
    vectors = embedder.embed_documents(["a", "b", "c"])
    assert vectors.shape == (3, 2) and np.allclose(vectors[0], [0.6, 0.8])
    assert len(models.calls) == 2
    assert models.calls[0]["config"].task_type == "RETRIEVAL_DOCUMENT"
    embedder.embed_query("q")
    assert models.calls[-1]["config"].task_type == "RETRIEVAL_QUERY"


class StubGroqCompletions:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def create(self, **kwargs):
        kwargs["messages"] = list(kwargs["messages"])  # snapshot: the session keeps appending
        self.calls.append(kwargs)
        return self.responses.pop(0)


def groq_message(content=None, tool_calls=None):
    return NS(
        choices=[NS(message=NS(content=content, tool_calls=tool_calls))],
        usage=NS(prompt_tokens=7, completion_tokens=3),
    )


def test_groq_tool_session_round_trip():
    raw_call = NS(id="t1", function=NS(name="calculator", arguments='{"expression": "2*3"}'))
    completions = StubGroqCompletions([groq_message(tool_calls=[raw_call]), groq_message("6")])
    llm = GroqLLM(NS(chat=NS(completions=completions)), "llama")
    session = llm.tool_session("sys", [SPEC])
    first = session.send_user("2*3?")
    assert first.tool_calls[0].arguments == {"expression": "2*3"}
    second = session.send_tool_results([(first.tool_calls[0], "6")])
    assert second.text == "6"
    messages = completions.calls[1]["messages"]
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "tool"]
    assert messages[3]["tool_call_id"] == "t1"
    assert completions.calls[0]["tools"][0]["function"]["name"] == "calculator"


@pytest.fixture
def clean_env(monkeypatch):
    # CI exports DOCMIND_LLM_PROVIDER=fake; these tests need the real provider defaults.
    for var in (
        "GOOGLE_API_KEY",
        "GEMINI_API_KEY",
        "GROQ_API_KEY",
        "GOOGLE_CLOUD_PROJECT",
        "GOOGLE_GENAI_USE_VERTEXAI",
        "DOCMIND_LLM_PROVIDER",
        "DOCMIND_EMBEDDING_PROVIDER",
    ):
        monkeypatch.delenv(var, raising=False)


def test_factory_errors_are_clear(clean_env):
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    with pytest.raises(ProviderConfigError, match="GOOGLE_API_KEY"):
        build_llm(settings)
    with pytest.raises(ProviderConfigError, match="GROQ_API_KEY"):
        build_llm(settings, provider="groq")
    with pytest.raises(ProviderConfigError):
        build_embedder(settings)


def test_vertex_is_selected_when_a_project_is_set(clean_env):
    settings = Settings(_env_file=None, gcp_project="demo-project")  # type: ignore[call-arg]
    assert settings.vertex_enabled
    llm = build_llm(settings)
    assert llm.client._api_client.vertexai is True  # type: ignore[attr-defined]
