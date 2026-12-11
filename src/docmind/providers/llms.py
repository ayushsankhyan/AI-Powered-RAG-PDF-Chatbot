"""LLM providers: Gemini (Gemini API key or Vertex AI), Groq, and a deterministic fake."""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Callable, Iterator
from typing import Any

from docmind.providers.base import LLMResult, ToolCall, ToolSpec

# --------------------------------------------------------------------------------------------
# Gemini
# --------------------------------------------------------------------------------------------


class GeminiLLM:
    def __init__(
        self, client: Any, model: str, temperature: float = 0.2, max_output_tokens: int = 1024
    ) -> None:
        self.client = client
        self.model = model
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.name = f"gemini:{model}"

    def _config(self, system: str | None, tools: list[ToolSpec] | None = None) -> Any:
        from google.genai import types

        kwargs: dict[str, Any] = {
            "system_instruction": system,
            "temperature": self.temperature,
            "max_output_tokens": self.max_output_tokens,
        }
        if tools:
            kwargs["tools"] = [
                types.Tool(
                    function_declarations=[
                        types.FunctionDeclaration(
                            name=t.name,
                            description=t.description,
                            parameters_json_schema=t.parameters,
                        )
                        for t in tools
                    ]
                )
            ]
            # We run the tool loop ourselves so every call is traced and bounded.
            kwargs["automatic_function_calling"] = types.AutomaticFunctionCallingConfig(
                disable=True
            )
        return types.GenerateContentConfig(**kwargs)

    def complete(self, prompt: str, system: str | None = None) -> str:
        response = self.client.models.generate_content(
            model=self.model, contents=prompt, config=self._config(system)
        )
        return response.text or ""

    def stream(self, prompt: str, system: str | None = None) -> Iterator[str]:
        for chunk in self.client.models.generate_content_stream(
            model=self.model, contents=prompt, config=self._config(system)
        ):
            if chunk.text:
                yield chunk.text

    def tool_session(self, system: str, tools: list[ToolSpec]) -> _GeminiToolSession:
        return _GeminiToolSession(self, self._config(system, tools))


class _GeminiToolSession:
    def __init__(self, llm: GeminiLLM, config: Any) -> None:
        self.llm = llm
        self.config = config
        self.contents: list[Any] = []

    def _generate(self) -> LLMResult:
        response = self.llm.client.models.generate_content(
            model=self.llm.model, contents=self.contents, config=self.config
        )
        candidate = response.candidates[0] if response.candidates else None
        if candidate is not None and candidate.content is not None:
            # Append the model's own content object: it carries thought signatures that Gemini
            # requires to be sent back on the next turn of a function-calling conversation.
            self.contents.append(candidate.content)
        calls = [
            ToolCall(
                id=fc.id or uuid.uuid4().hex[:8], name=fc.name or "", arguments=dict(fc.args or {})
            )
            for fc in (response.function_calls or [])
        ]
        text = "" if calls else (response.text or "")
        usage = {}
        if response.usage_metadata is not None:
            usage = {
                "input_tokens": response.usage_metadata.prompt_token_count or 0,
                "output_tokens": response.usage_metadata.candidates_token_count or 0,
            }
        return LLMResult(text=text, tool_calls=calls, usage=usage)

    def send_user(self, text: str) -> LLMResult:
        from google.genai import types

        self.contents.append(types.Content(role="user", parts=[types.Part.from_text(text=text)]))
        return self._generate()

    def send_tool_results(self, results: list[tuple[ToolCall, str]]) -> LLMResult:
        from google.genai import types

        parts = [
            types.Part.from_function_response(
                name=call.name, response={"result": output}, id=call.id
            )
            for call, output in results
        ]
        self.contents.append(types.Content(role="user", parts=parts))
        return self._generate()


# --------------------------------------------------------------------------------------------
# Groq (OpenAI-compatible chat completions)
# --------------------------------------------------------------------------------------------


class GroqLLM:
    def __init__(
        self, client: Any, model: str, temperature: float = 0.2, max_output_tokens: int = 1024
    ) -> None:
        self.client = client
        self.model = model
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.name = f"groq:{model}"

    def _messages(self, prompt: str, system: str | None) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return messages

    def complete(self, prompt: str, system: str | None = None) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=self._messages(prompt, system),
            temperature=self.temperature,
            max_tokens=self.max_output_tokens,
        )
        return response.choices[0].message.content or ""

    def stream(self, prompt: str, system: str | None = None) -> Iterator[str]:
        for chunk in self.client.chat.completions.create(
            model=self.model,
            messages=self._messages(prompt, system),
            temperature=self.temperature,
            max_tokens=self.max_output_tokens,
            stream=True,
        ):
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                yield delta

    def tool_session(self, system: str, tools: list[ToolSpec]) -> _GroqToolSession:
        return _GroqToolSession(self, system, tools)


class _GroqToolSession:
    def __init__(self, llm: GroqLLM, system: str, tools: list[ToolSpec]) -> None:
        self.llm = llm
        self.messages: list[dict[str, Any]] = [{"role": "system", "content": system}]
        self.tools = [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                },
            }
            for t in tools
        ]

    def _generate(self) -> LLMResult:
        response = self.llm.client.chat.completions.create(
            model=self.llm.model,
            messages=self.messages,
            tools=self.tools,
            tool_choice="auto",
            temperature=self.llm.temperature,
            max_tokens=self.llm.max_output_tokens,
        )
        message = response.choices[0].message
        raw_calls = message.tool_calls or []
        assistant: dict[str, Any] = {"role": "assistant", "content": message.content or ""}
        if raw_calls:
            assistant["tool_calls"] = [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.function.name, "arguments": c.function.arguments},
                }
                for c in raw_calls
            ]
        self.messages.append(assistant)
        calls = []
        for c in raw_calls:
            try:
                args = json.loads(c.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            calls.append(ToolCall(id=c.id, name=c.function.name, arguments=args))
        usage = {}
        if getattr(response, "usage", None) is not None:
            usage = {
                "input_tokens": response.usage.prompt_tokens,
                "output_tokens": response.usage.completion_tokens,
            }
        return LLMResult(
            text="" if calls else (message.content or ""), tool_calls=calls, usage=usage
        )

    def send_user(self, text: str) -> LLMResult:
        self.messages.append({"role": "user", "content": text})
        return self._generate()

    def send_tool_results(self, results: list[tuple[ToolCall, str]]) -> LLMResult:
        for call, output in results:
            self.messages.append({"role": "tool", "tool_call_id": call.id, "content": output})
        return self._generate()


# --------------------------------------------------------------------------------------------
# Fake (offline, deterministic)
# --------------------------------------------------------------------------------------------

_SOURCE_BLOCK = re.compile(r"\[(\d+)\][^\n]*\n(.+?)(?=\n\[\d+\]|\n*</sources>|\Z)", re.S)
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def _overlap(a: str, b: str) -> int:
    from docmind.retrieval.bm25 import tokenize

    return len(set(tokenize(a)) & set(tokenize(b)))


class FakeLLM:
    """A deterministic stand-in for tests, CI and keyless demos.

    * `complete` answers RAG prompts extractively: it picks the sentence in the numbered sources
      that best overlaps the question and cites it. Prompts it does not recognise get `default`.
    * `tool_session` follows `script` (a list of `LLMResult`s, or a callable) if given; otherwise
      it searches once with the task text and answers from the search output.
    """

    name = "fake"

    def __init__(
        self,
        default: str = "I don't know.",
        script: list[LLMResult] | Callable[[list[Any]], LLMResult] | None = None,
        responses: dict[str, str] | None = None,
    ) -> None:
        self.default = default
        self.script = script
        self.responses = responses or {}
        self.prompts: list[str] = []

    def complete(self, prompt: str, system: str | None = None) -> str:
        self.prompts.append(prompt)
        for key, value in self.responses.items():
            if key in prompt:
                return value
        if "<sources>" in prompt and "<question>" in prompt:
            return self._extractive_answer(prompt)
        if "<history>" in prompt and "<followup>" in prompt:
            match = re.search(r"<followup>\s*(.+?)\s*</followup>", prompt, re.S)
            return match.group(1) if match else self.default
        return self.default

    def _extractive_answer(self, prompt: str) -> str:
        question = re.search(r"<question>\s*(.+?)\s*</question>", prompt, re.S)
        sources = re.search(r"<sources>\s*(.+?)\s*</sources>", prompt, re.S)
        if not question or not sources:
            return self.default
        best: tuple[int, int, str] | None = None
        for number, body in _SOURCE_BLOCK.findall(sources.group(0)):
            for sentence in _SENTENCE.split(body.strip()):
                score = _overlap(sentence, question.group(1))
                if score and (best is None or score > best[0]):
                    best = (score, int(number), sentence.strip())
        if best is None:
            return "The provided documents do not contain this information."
        return f"{best[2]} [{best[1]}]"

    def stream(self, prompt: str, system: str | None = None) -> Iterator[str]:
        for word in self.complete(prompt, system).split(" "):
            yield word + " "

    def tool_session(self, system: str, tools: list[ToolSpec]) -> _FakeToolSession:
        return _FakeToolSession(self, tools)


class _FakeToolSession:
    def __init__(self, llm: FakeLLM, tools: list[ToolSpec]) -> None:
        self.llm = llm
        self.tools = tools
        self.history: list[Any] = []
        self.turn = 0

    def _next(self) -> LLMResult:
        script = self.llm.script
        self.turn += 1
        if callable(script):
            return script(self.history)
        if isinstance(script, list):
            if self.turn <= len(script):
                return script[self.turn - 1]
            return LLMResult(text=self.llm.default)
        # Default policy: search once, then answer from the observation.
        if self.turn == 1 and any(t.name == "search_documents" for t in self.tools):
            task = self.history[0][1]
            return LLMResult(
                tool_calls=[
                    ToolCall(id="call-1", name="search_documents", arguments={"query": task})
                ]
            )
        observation = self.history[-1][1] if self.history else ""
        first = re.search(r"\[(\d+)\][^\n]*\n(.+?)(?:\n|$)", observation)
        if first:
            return LLMResult(text=f"{first.group(2).strip()} [{first.group(1)}]")
        return LLMResult(text=self.llm.default)

    def send_user(self, text: str) -> LLMResult:
        self.history.append(("user", text))
        return self._next()

    def send_tool_results(self, results: list[tuple[ToolCall, str]]) -> LLMResult:
        for _call, output in results:
            self.history.append(("tool", output))
        return self._next()
