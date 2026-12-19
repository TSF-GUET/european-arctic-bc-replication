"""Chat-model clients for the agent.

``LLMClient`` calls an OpenAI-compatible chat endpoint (DeepSeek by default, or
Doubao/OpenAI) and maps the response, including any tool calls, back into
:class:`AgentMessage`. The client performs no numerical computation; it only
produces reasoning and tool-call requests.

``ScriptedLLM`` is a deterministic offline double used in unit tests. It returns
a pre-scripted sequence of responses, so the agent loop can be exercised
without an API key or a network call.
"""

from __future__ import annotations

from typing import Protocol

from openai import OpenAI

from .config import LLMConfig
from .models import AgentMessage, Role, ToolCall


class LLMLike(Protocol):
    def complete(
        self, messages: list[AgentMessage], tools: list[dict]
    ) -> AgentMessage: ...


class LLMClient:
    """Online OpenAI-compatible chat client."""

    def __init__(self, config: LLMConfig):
        if not config.api_key:
            raise ValueError(
                "An LLM API key is required. Set LLM_API_KEY (or "
                "DEEPSEEK_API_KEY), or use ScriptedLLM for offline testing."
            )
        self._config = config
        self._client = OpenAI(
            base_url=config.base_url, api_key=config.api_key
        )

    def complete(
        self, messages: list[AgentMessage], tools: list[dict]
    ) -> AgentMessage:
        create_kwargs = dict(
            model=self._config.model,
            messages=[message.to_openai() for message in messages],
            tools=tools,
            temperature=self._config.temperature,
            max_tokens=self._config.max_tokens,
        )
        # DeepSeek-specific: turn off thinking so the output budget goes to
        # the visible decision and no reasoning_content is produced.
        if getattr(self._config, "disable_thinking", False):
            create_kwargs["extra_body"] = {
                "thinking": {"type": "disabled"}
            }
        response = self._client.chat.completions.create(**create_kwargs)
        choice = response.choices[0].message
        tool_calls = [
            ToolCall(
                call_id=raw.id,
                name=raw.function.name,
                arguments=raw.function.arguments,
            )
            for raw in (choice.tool_calls or [])
        ]
        return AgentMessage(
            role=Role.ASSISTANT,
            content=choice.content,
            tool_calls=tool_calls,
        )


class ScriptedLLM:
    """Deterministic offline client returning a fixed response sequence."""

    def __init__(self, responses: list[AgentMessage]):
        self._responses = list(responses)
        self._index = 0
        self.calls: list[list[AgentMessage]] = []

    def complete(
        self, messages: list[AgentMessage], tools: list[dict]
    ) -> AgentMessage:
        self.calls.append(list(messages))
        if self._index >= len(self._responses):
            raise RuntimeError("ScriptedLLM ran out of scripted responses.")
        response = self._responses[self._index]
        self._index += 1
        return response
