"""Function-calling decision agent and its reasoning loop.

The agent follows a bounded tool-calling loop: it sends the current message
history and tool schemas to the chat model, executes any requested tool calls
through the deterministic runtime, and feeds the validated results back as tool
messages. The loop ends when the model returns a plain message with no tool
calls; that message is the final decision.

The design enforces the project's core discipline: the model may reason and
choose, but every number it uses comes from a tool, and the RAG cutoff is
imposed by the runtime rather than trusted to the prompt.
"""

from __future__ import annotations

import json

from .config import AgentConfig
from .llm import LLMLike
from .models import AgentMessage, AgentRunResult, Role, ToolExecution
from .tools_runtime import ToolRuntime


def build_system_prompt(config: AgentConfig) -> str:
    """Return the fixed operating instructions for the agent."""
    return (
        "You are a shipping decision agent advising a vessel operator on "
        "compliance and economics under maritime environmental policy.\n"
        f"Your hard information cutoff is the end of year {config.cutoff_year}. "
        "You may only use policy facts that were publicly knowable by then.\n"
        "Operating rules:\n"
        "1. Ground every compliance rule and exemption with policy_search before "
        "choosing a fuel or speed.\n"
        "2. Never compute TCE, optimal speed, fuel use or fuel cost yourself. "
        "You must call the deterministic tools for any numerical value.\n"
        "3. Non-compliant options are never acceptable regardless of price.\n"
        "4. When you have enough evidence, state a single decision: the chosen "
        "compliant fuel, the sailing speed, and the supporting reasoning with "
        "the tool-derived figures. Do not call any more tools after deciding."
    )


class DecisionAgent:
    """Bounded tool-calling agent producing an auditable decision."""

    def __init__(
        self,
        config: AgentConfig,
        llm: LLMLike,
        runtime: ToolRuntime,
        system_prompt: str | None = None,
    ):
        self._config = config
        self._llm = llm
        self._runtime = runtime
        self._system_prompt = system_prompt or build_system_prompt(config)

    def run(self, task: str) -> AgentRunResult:
        messages: list[AgentMessage] = [
            AgentMessage(role=Role.SYSTEM, content=self._system_prompt),
            AgentMessage(role=Role.USER, content=task),
        ]
        executions: list[ToolExecution] = []

        for iteration in range(1, self._config.max_iterations + 1):
            assistant = self._llm.complete(messages, self._runtime.schemas())
            messages.append(assistant)

            if not assistant.tool_calls:
                return AgentRunResult(
                    event_key=self._config.event_key,
                    cutoff_year=self._config.cutoff_year,
                    final_answer=assistant.content or "",
                    messages=messages,
                    executions=executions,
                    iterations=iteration,
                )

            for call in assistant.tool_calls:
                tool_message = self._execute_call(call, executions)
                messages.append(tool_message)

        raise RuntimeError(
            f"Agent did not converge within {self._config.max_iterations} "
            "iterations; raise max_iterations or simplify the task."
        )

    def _execute_call(self, call, executions: list[ToolExecution]) -> AgentMessage:
        try:
            arguments = json.loads(call.arguments or "{}")
        except json.JSONDecodeError as exc:
            arguments = {}
            error = f"Invalid tool arguments (not valid JSON): {exc}"
            executions.append(
                ToolExecution(
                    call.call_id, call.name, arguments, error=error
                )
            )
            return AgentMessage(
                role=Role.TOOL,
                content=json.dumps({"error": error}),
                tool_call_id=call.call_id,
                name=call.name,
            )

        try:
            result = self._runtime.execute(call.name, arguments)
        except Exception as exc:  # validation or execution failure
            executions.append(
                ToolExecution(
                    call.call_id, call.name, arguments, error=str(exc)
                )
            )
            return AgentMessage(
                role=Role.TOOL,
                content=json.dumps({"error": str(exc)}),
                tool_call_id=call.call_id,
                name=call.name,
            )

        executions.append(
            ToolExecution(call.call_id, call.name, arguments, result=result)
        )
        return AgentMessage(
            role=Role.TOOL,
            content=json.dumps(result, default=str),
            tool_call_id=call.call_id,
            name=call.name,
        )
