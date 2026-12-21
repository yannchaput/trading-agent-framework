"""Pure result types for the agent framework, and the LangChain message-list parser.

Deliberately duck-typed instead of importing `langchain_core.messages`: an assistant message is
anything whose `type` is `"ai"` (its `tool_calls`, if any, are collected separately), a tool-result
message is anything with a `tool_call_id` attribute. This distinguishes `AIMessage` / `ToolMessage` /
everything else without this module depending on `langchain_core` at all.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from trading_agent_framework.agents.telemetry import usage_from_message


@dataclass(frozen=True, slots=True)
class ToolCallRecord:
    """One tool call made during an agent run.

    Attributes:
        name: Tool name.
        args: Arguments the model passed.
        result: The tool's return value as text.
    """

    name: str
    args: dict[str, Any]
    result: str


@dataclass(frozen=True, slots=True)
class AgentRunResult:
    """What an agent run produced.

    Attributes:
        output: The model's final answer.
        tool_calls: Every tool call made, in order.
        finish_reason: How the run's last model call ended (langchain's `normalized_finish_reason`: `stop`, `tool_call`, `length`, ...); None where the
            provider reports nothing. `length` means the output cap or context window was hit, so a reasoning model may have spent
            everything on thinking.
        input_tokens: Prompt tokens of that last call.
        output_tokens: Completion tokens of that call, which the output cap bounds.
        reasoning_tokens: The reasoning share of the completion tokens.
        total_tokens: Prompt plus completion tokens.
    """

    output: str
    tool_calls: list[ToolCallRecord]
    # How the run's last model call ended, `None` where the provider reports nothing: `finish_reason` is "stop",
    # "tool_call" or "length" (the output cap or context window was hit, so a reasoning model may have spent
    # everything on thinking); the token counts are that call's: prompt (`input_tokens`), completion (`output_tokens`,
    # which the output cap bounds), its reasoning share, and prompt + completion (`total_tokens`).
    finish_reason: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_tokens: int | None = None
    total_tokens: int | None = None


def parse_agent_messages(messages: Sequence[Any]) -> AgentRunResult:
    """Turn a `create_agent(...).invoke(...)["messages"]` list into a lean `AgentRunResult`.

    `output` is every non-empty `AIMessage` text, in order, separated by `---`.
    """
    # First pass: index each tool's result by the id of the call that produced it.
    tool_results: dict[str, str] = {}
    for message in messages:
        tool_call_id = getattr(message, "tool_call_id", None)
        if tool_call_id is not None:
            tool_results[tool_call_id] = _as_text(message.content)

    # Second pass: pair each requested tool call with its result, and gather the AI texts.
    tool_calls: list[ToolCallRecord] = []
    ai_texts: list[str] = []
    last_ai: Any = None
    for message in messages:
        for call in getattr(message, "tool_calls", None) or []:
            tool_calls.append(
                ToolCallRecord(
                    name=call["name"],
                    args=dict(call["args"]),
                    result=tool_results.get(call["id"], ""),
                )
            )
        if getattr(message, "type", None) == "ai":
            last_ai = message
            text = getattr(message, "text", None)
            text = (text if isinstance(text, str) else _as_text(message.content)).strip()
            if text:
                ai_texts.append(text)

    output = "\n\n---\n\n".join(ai_texts)
    if last_ai is None:
        return AgentRunResult(output=output, tool_calls=tool_calls)
    usage = usage_from_message(last_ai)
    finish_reason = (getattr(last_ai, "response_metadata", None) or {}).get("normalized_finish_reason")
    return AgentRunResult(
        output=output,
        tool_calls=tool_calls,
        finish_reason=finish_reason,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        reasoning_tokens=usage.reasoning_tokens,
        total_tokens=usage.total_tokens,
    )


def _as_text(content: object) -> str:
    return content if isinstance(content, str) else str(content)
