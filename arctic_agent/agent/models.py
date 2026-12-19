"""Message, tool-call and run-record data structures for the agent.

The full message history and every tool execution are retained so that a run is
auditable and reproducible: a reviewer can reconstruct exactly which policy
context the model saw, which deterministic tools it called, and what each tool
returned before the final decision was made.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Role(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


@dataclass
class ToolCall:
    """One tool invocation requested by the model."""

    call_id: str
    name: str
    arguments: str  # JSON-encoded argument object.


@dataclass
class AgentMessage:
    """A single chat message in the agent's history."""

    role: Role
    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None

    def to_openai(self) -> dict:
        """Map to the OpenAI/DeepSeek chat-completions wire format."""
        message: dict = {"role": self.role.value}
        if self.content is not None:
            message["content"] = self.content
        if self.tool_calls:
            message["tool_calls"] = [
                {
                    "id": call.call_id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": call.arguments,
                    },
                }
                for call in self.tool_calls
            ]
        if self.tool_call_id is not None:
            message["tool_call_id"] = self.tool_call_id
        if self.name is not None:
            message["name"] = self.name
        return message


@dataclass
class ToolExecution:
    """Record of one executed tool call and its validated result."""

    call_id: str
    name: str
    arguments: dict
    result: dict | None = None
    error: str | None = None

    @property
    def succeeded(self) -> bool:
        return self.error is None


@dataclass
class AgentRunResult:
    """Final decision plus the complete execution trace."""

    event_key: str
    cutoff_year: int
    final_answer: str
    messages: list[AgentMessage] = field(default_factory=list)
    executions: list[ToolExecution] = field(default_factory=list)
    iterations: int = 0

    @property
    def tool_names(self) -> list[str]:
        return [execution.name for execution in self.executions]

    @property
    def all_tools_succeeded(self) -> bool:
        return all(execution.succeeded for execution in self.executions)
