"""AgentManager / AgentHandle: build and run LangChain agents (`create_agent`) for a strategy.

The only module in this package that imports `langchain` / `langchain_openai`, and only inside
method bodies -- importing this module (or `trading_agent_framework.core.strategy`, which imports
it) does not pull LangChain into a strategy that never calls `strategy.agents.create(...)`.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any

from trading_agent_framework.agents.compaction import compaction_middleware
from trading_agent_framework.agents.config import LLMCredentials, ReasoningEffort
from trading_agent_framework.agents.output_cap import output_cap_middleware
from trading_agent_framework.agents.results import AgentRunResult, parse_agent_messages
from trading_agent_framework.agents.telemetry import CallRecord, summarize, usage_from_message
from trading_agent_framework.memory.tools import agent_call_context, current_forced_tool
from trading_agent_framework.utils.errors import AgentError, AgentLoopError, ConfigurationError, LLMStatsError
from trading_agent_framework.utils.log import ColorLogger

if TYPE_CHECKING:
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.tools import BaseTool

    from trading_agent_framework.agents.stats_store import LLMStatsStore

logger = ColorLogger(logging.getLogger(__name__), "AgentRunResult")


def _parse_pseudo_tool_call(content: Any, valid_names: set[str]) -> tuple[str, dict[str, Any]] | None:
    """Recover a `{"name": ..., "arguments": {...}}` call a model wrote as plain text instead of a real one.

    Observed with local models under long contexts (many tool round trips, large tool results): instead
    of using the API's structured tool-calling channel for its next step, the model writes out what
    should have been the call as JSON in the message content, sometimes with trailing junk -- a stray
    `</tool_call>` tag, an extra `}`. `raw_decode` reads just the first complete JSON object at `start`
    and ignores anything after it, so that junk doesn't stop the parse. Only a `name` naming a tool this
    agent actually has is accepted, so ordinary prose that happens to contain a `{` (or JSON naming
    something else entirely) is left alone.
    """
    if not isinstance(content, str):
        return None
    start = content.find("{")
    if start == -1:
        return None
    try:
        parsed, _ = json.JSONDecoder().raw_decode(content, start)
    except json.JSONDecodeError, ValueError:
        return None
    if not isinstance(parsed, dict):
        return None
    name, arguments = parsed.get("name"), parsed.get("arguments")
    if not isinstance(name, str) or name not in valid_names or not isinstance(arguments, dict):
        return None
    return name, arguments


_GLM_ARG_KEY = "<arg_key>"
_GLM_TOOL_NAME = re.compile(r"(?<![A-Za-z0-9_])([A-Za-z_][A-Za-z0-9_]*)\s*$")
_GLM_ARGUMENT = re.compile(r"\s*<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>", re.DOTALL)


def _is_glm_model(model_name: str | None) -> bool:
    """Whether the model name belongs to the GLM family."""
    return bool(model_name) and "glm" in model_name.lower()  # ty: ignore[unresolved-attribute]


def _parse_glm_tool_call(content: Any, valid_names: set[str]) -> tuple[str, dict[str, Any]] | None:
    """Recover a call a GLM model wrote in its own template instead of a real one.

    glm-4.7-flash was observed writing `name<arg_key>k</arg_key><arg_value>v</arg_value>...</tool_call>`
    into the content, often glued straight onto prose (the opening `<tool_call>` usually missing). The
    tool name must sit right before the first `<arg_key>` and name a tool this agent has, and at least
    one complete key/value pair must follow; anything else (e.g. a call cut off before its name) is left
    alone. Values stay strings: the tool's own argument schema coerces them (`"44"` to a float quantity).
    """
    if not isinstance(content, str):
        return None
    first = content.find(_GLM_ARG_KEY)
    if first == -1:
        return None
    name_match = _GLM_TOOL_NAME.search(content[:first])
    if name_match is None or name_match.group(1) not in valid_names:
        return None
    arguments: dict[str, Any] = {}
    position = first
    while (pair := _GLM_ARGUMENT.match(content, position)) is not None:
        arguments[pair.group(1).strip()] = pair.group(2).strip()
        position = pair.end()
    if not arguments:
        return None
    return name_match.group(1), arguments


def _tool_succeeded(message: Any) -> bool:
    """A tool result that is not a failed call and not the `{"error": ...}` shape tools use to refuse."""
    if getattr(message, "status", "success") == "error":
        return False
    try:
        content = json.loads(message.content) if isinstance(message.content, str) else message.content
    except ValueError:
        return True
    return not (isinstance(content, dict) and "error" in content)


def _tool_name(tool: Any) -> str:
    """The name a tool is registered under: a `BaseTool`'s `name`, a plain function's `__name__`."""
    return getattr(tool, "name", None) or tool.__name__


def _last_ai_message(response: Any) -> Any:
    """The last AI message of a model call's response (a `ModelResponse`'s `result`, or the message itself), or `None`."""
    messages = getattr(response, "result", None) or [response]
    return next((m for m in reversed(messages) if getattr(m, "type", None) == "ai"), None)


def _warn_if_budget_reached(agent_name: str, budget: int, response: Any) -> None:
    """Log a WARNING when the call's reported reasoning is within `max(64, 1%)` of the thinking budget, or above it.

    A cut turn reports slightly FEWER reasoning tokens than the budget (vLLM counts from the prompt's open
    `<think>`, the parser counts generated tokens only), hence the margin. A count ABOVE the budget therefore means
    the server did not honour it (the output cap is then the backstop), and gets its own wording. No reported count,
    no line. Never raises: the check is observational.
    """
    try:
        reasoning = usage_from_message(_last_ai_message(response)).reasoning_tokens
        if reasoning is None:
            return
        if reasoning > budget:
            logger.log_warning(f"[{agent_name}] thinking budget of {budget} tokens exceeded ({reasoning} reasoning tokens): the server did not end the thinking")
        elif reasoning >= budget - max(64, budget // 100):
            logger.log_warning(f"[{agent_name}] thinking budget of {budget} tokens reached ({reasoning} reasoning tokens): the server ended the thinking")
    except Exception:  # noqa: BLE001 - observational: a malformed usage block must not break the run
        pass


@dataclass(frozen=True)
class ToolBudget:
    """How an agent's per-run tool budget (`AgentHandle.run(tool_budget=N)`) treats its tools.

    Attributes:
        exempt: Tools the budget never counts or refuses, typically the one the agent must end with. Without a
            per-run budget this changes nothing.
        label_calls: Whether each counted call's answer says which call it was, as `"<tool> call k of N"`.
    """

    exempt: tuple[str, ...] = ()
    label_calls: bool = False


def _tool_budget_message(budget: int, blocked_tool: str, exempt_tools: Sequence[str]) -> str:
    """The error a call past the budget gets instead of running; names only the caller's own tools."""
    spent = f"tool budget of {budget} calls spent; {blocked_tool} was not run."
    if exempt_tools:
        return f"{spent} Finish now: call {' or '.join(exempt_tools)}."
    return f"{spent} Answer now without calling another tool."


class AgentHandle:
    """A single named agent, built once by `AgentManager.create` and run repeatedly."""

    def __init__(self, name: str, agent: Any, limiter: Any | None = None) -> None:
        """`limiter` is the agent's `ToolCallLimitMiddleware` (see `AgentManager._tool_budget_middleware`): `run` sets its `run_limit`."""
        self.name = name
        self._agent = agent
        self._limiter = limiter

    def run(
        self,
        task_prompt: str,
        *,
        context: Mapping[str, Any] | None = None,
        run_id: str | None = None,
        force_tool: str | None = None,
        tool_budget: int | None = None,
        max_steps: int | None = None,
    ) -> AgentRunResult:
        """`run_id` defaults to a fresh id (one per run: memory tools dedupe repeats inside it).

        A caller that needs to re-prompt the *same* logical run -- e.g. a corrective follow-up turn
        after the model skipped a mandatory tool call -- passes back the id from the first call, so a
        per-run gate (like `news_builtin`'s search-before-decide grounding) doesn't ask it to re-ground
        itself, and per-run dedupe still treats them as one run.

        `force_tool`, when given, forces this run's first model turn to call that tool via the LLM
        API's `tool_choice` (see `AgentManager._forced_tool_choice_middleware`), instead of relying on
        the model to follow a text instruction -- for a corrective retry after the model narrated a
        decision without ever calling the tool that should have recorded it. Later turns in the same
        run are left unforced.

        `tool_budget`, when given, caps this run's tool calls: past it, every tool but the agent's
        the exempt tools (`ToolBudget`, see `AgentManager.create`) returns an `{"error": ...}` without running, so the
        model finishes with what it has instead of overflowing its context. Each run starts a fresh count.

        `max_steps`, when given, is LangGraph's `recursion_limit` for this run, which counts supersteps (rounds in which
        the graph runs): a run that reaches it raises `AgentLoopError` instead of going on to LangGraph's own limit
        (9,999), e.g. a model resubmitting a rejected call for ever. A tool call is a round trip of 3 supersteps (`model`,
        the `ToolBudgetLimit.after_model` hook, `tools`), so a run whose model makes one call per turn takes 3 x calls + 5
        steps (the submit round trip and the closing turn included) and passes with a limit of that + 1; calls requested
        together in one turn run in one superstep. Measured on this stack, without compaction.
        """
        if tool_budget is not None and tool_budget < 0:
            raise ValueError(f"tool_budget must be at least 0, got {tool_budget}")
        if max_steps is not None and max_steps < 1:
            raise ValueError(f"max_steps must be at least 1, got {max_steps}")
        message = task_prompt if context is None else f"{task_prompt}\n\nContext:\n{context}"
        run_id = run_id or uuid.uuid4().hex
        if self._limiter is not None:
            self._limiter.run_limit = tool_budget
        try:
            with agent_call_context(run_id=run_id, force_tool=force_tool):
                config = {"recursion_limit": max_steps} if max_steps is not None else {}
                raw_result = self._agent.invoke({"messages": [{"role": "user", "content": message}]}, config=config)
            logger.log_debug(f"Model returned this raw messages: {str(raw_result)}")
            return parse_agent_messages(raw_result["messages"])
        except Exception as exc:
            from langgraph.errors import GraphRecursionError

            if isinstance(exc, GraphRecursionError) and max_steps is not None:
                raise AgentLoopError(f"agent {self.name!r} looped: stopped after {max_steps} steps") from exc
            raise AgentError(f"agent {self.name!r} failed: {exc}") from exc
        finally:
            if self._limiter is not None:
                self._limiter.run_limit = None


class AgentManager:
    """`strategy.agents`: a named registry of LangChain agents built from this framework's tools."""

    def __init__(self, credentials_source: Callable[[], LLMCredentials]) -> None:
        """Create the manager; credentials are read lazily through `credentials_source`."""
        self._credentials_source = credentials_source
        self._agents: dict[str, AgentHandle] = {}
        self._telemetry_now: Callable[[], datetime] | None = None
        self._telemetry_store: LLMStatsStore | None = None
        self._calls: list[CallRecord] = []
        self._temperatures: dict[str, float | None] = {}
        self._reasoning_efforts: dict[str, ReasoningEffort | None] = {}
        self._reasoning_effort_refused = False
        self._thinking_budgets: dict[str, int | None] = {}
        self._thinking_budget_refused = False

    def enable_telemetry(self, *, now: Callable[[], datetime], store: LLMStatsStore | None = None) -> None:
        """Record every model call of the agents created from now on (tokens, latency, requested tool calls).

        `now` stamps each call (the strategy clock, so a backtest logs simulated time); `store` also
        persists each call. Must run before `create()`: an agent built earlier has no recording hook.
        """
        if self._agents:
            raise ValueError("enable_telemetry() must be called before any agent is created.")
        self._telemetry_now = now
        self._telemetry_store = store

    def telemetry_summary(self) -> dict[str, dict[str, Any]]:
        """Per-agent totals of the calls recorded so far, each with the agent's sampling `temperature`, `reasoning_effort` and `thinking_token_budget` (empty when telemetry is off or nothing ran).

        `reasoning_effort` is the effort's value, or `None` when none was configured, the agent's model was pre-built, or the server refused it during the run.
        `thinking_token_budget` is the agent's budget, or `None` when none was set or the server refused it during the run.
        """
        summary = summarize(self._calls)
        for agent, totals in summary.items():
            totals["temperature"] = self._temperatures.get(agent)
            effort = None if self._reasoning_effort_refused else self._reasoning_efforts.get(agent)
            totals["reasoning_effort"] = effort.value if effort is not None else None
            totals["thinking_token_budget"] = None if self._thinking_budget_refused else self._thinking_budgets.get(agent)
        return summary

    def _tool_call_repair_middleware(self, *, glm_format: bool = False) -> Any:
        """Middleware for every agent: repairs a pseudo tool call caught by `_parse_pseudo_tool_call`.

        `glm_format` also tries `_parse_glm_tool_call`, only for a GLM model (other models, e.g. Qwen,
        never emit that template, so they don't pay for a parser that could only misfire on them).

        Registered first (outermost) in `create()`'s middleware list, so it sees the model's raw response
        last, after any inner middleware (telemetry) has already recorded it -- telemetry keeps reporting
        what the model actually produced, while this repairs the message the graph acts on. Runs on every
        agent unconditionally: this is a local-model reliability issue (see `_parse_pseudo_tool_call`),
        not something specific to one strategy's tools.
        """
        from langchain.agents.middleware import ModelResponse, wrap_model_call
        from langchain_core.messages import AIMessage
        from langchain_core.messages.tool import tool_call as make_tool_call

        @wrap_model_call
        def repair_pseudo_tool_call(request: Any, handler: Callable[[Any], Any]) -> Any:
            """Turn tool calls the model wrote as plain text into real tool calls."""
            response = handler(request)
            ai_message = next((m for m in reversed(response.result) if isinstance(m, AIMessage)), None)
            if ai_message is None or ai_message.tool_calls:
                return response
            valid_names = {tool.name for tool in request.tools if hasattr(tool, "name")}
            parsed = _parse_pseudo_tool_call(ai_message.text, valid_names)
            if parsed is None and glm_format:
                parsed = _parse_glm_tool_call(ai_message.text, valid_names)
            if parsed is None:
                return response
            name, arguments = parsed
            logger.log_warning(f"model wrote a {name!r} call as plain text instead of a real tool call; repairing it so it actually runs: {arguments}")
            # Responses mode: keep the turn's reasoning block, or it would not be sent back to the server.
            reasoning: str | list[str | dict[Any, Any]] = ""
            if isinstance(ai_message.content, list):
                reasoning = [block for block in ai_message.content if isinstance(block, dict) and block.get("type") == "reasoning"]
            repaired = AIMessage(content=reasoning, tool_calls=[make_tool_call(name=name, args=arguments, id=uuid.uuid4().hex)])
            return ModelResponse(result=[repaired], structured_response=response.structured_response)

        return repair_pseudo_tool_call

    def _forced_tool_choice_middleware(self) -> Any:
        """Middleware for every agent: forces `current_forced_tool()`'s tool as this run's first model turn.

        Registered unconditionally, like `_tool_call_repair_middleware`; a no-op whenever
        `AgentHandle.run` was called without `force_tool` (the common case). `request.messages`
        accumulates every message of the current `.invoke()`, so "no `AIMessage` yet" identifies the
        run's first model turn -- the only one forced. Once the model has answered once (whether with
        a tool call or plain text), later turns in the same run get the model's normal free choice, so
        a forced `remember_decision` call can still be followed by an ordinary closing summary.
        """
        from langchain.agents.middleware import wrap_model_call
        from langchain_core.messages import AIMessage

        @wrap_model_call
        def force_tool_choice(request: Any, handler: Callable[[Any], Any]) -> Any:
            """Force the model to call the tool currently required, if any."""
            tool_name = current_forced_tool()
            if tool_name is not None and not any(isinstance(m, AIMessage) for m in request.messages):
                request = request.override(tool_choice=tool_name)
            return handler(request)

        return force_tool_choice

    def _tool_budget_middleware(self, tool_names: Sequence[str], budget: ToolBudget, final_tools: Sequence[str] = ()) -> Any:
        """LangChain's `ToolCallLimitMiddleware`, for every agent: past `AgentHandle.run(tool_budget=N)` calls in a run, refuse every tool but `budget.exempt`.

        `AgentHandle.run` sets `run_limit` for the run (`None` between runs: nothing is refused). The base class
        counts in `after_model`, on the one graph thread, and injects an error `ToolMessage` for each call past
        the limit, so a refused call never runs. Two things differ from stock: only the agent's own non-exempt
        tools are counted (an unknown name is rejected by ToolNode, uncounted; an exempt call is neither counted
        nor refused), and the refusal reads `{"error": "tool budget of N calls spent; ..."}`, the shape a tool's
        own refusal has and the one the callers look for, naming the tools the model must finish with: the agent's
        `final_tools` when it has any (an exempt tool that does not end the run, a statement reader say, is not
        one to finish with), else its exempt tools.
        """
        from langchain.agents.middleware.tool_call_limit import ToolCallLimitMiddleware
        from langchain_core.messages import AIMessage, ToolMessage

        exempt = budget.exempt
        finish = tuple(final_tools) or exempt
        counted = frozenset(tool_names) - frozenset(exempt)

        class ToolBudgetLimit(ToolCallLimitMiddleware):
            """Tool-call limit that counts only the budgeted tools."""

            def __init__(self) -> None:
                """Start with a zero limit; `AgentHandle.run` sets the real limit for each run."""
                super().__init__(run_limit=0)  # the base class wants a limit; `AgentHandle.run` sets the real one per run
                self.run_limit = None
                self._labels: dict[str, str] = {}  # tool call id -> its "<tool> call k of N", set in `after_model`, used when the call has run

            def _matches_tool_filter(self, tool_call: Any) -> bool:
                """Whether the tool call counts against the budget."""
                return tool_call["name"] in counted

            def _number_calls(self, state: Any) -> None:
                """Give each counted call of the model's turn that the budget allows its number, in request order.

                Runs in `after_model`, on the one graph thread and before any of the turn's tools starts, so parallel
                calls get consecutive numbers whichever finishes first. Counts like the base class: the run's earlier
                counted calls (refused ones included) come first, and a call past the limit gets no number.
                """
                last = next((message for message in reversed(state["messages"]) if isinstance(message, AIMessage)), None)
                count = state.get("run_tool_call_count", {}).get("__all__", 0)
                for call in last.tool_calls if last else ():
                    if not self._matches_tool_filter(call):
                        continue
                    count += 1
                    if count > self.run_limit:
                        break
                    if call["id"] is not None:  # a call without an id still counts, but its answer cannot be matched to a label
                        self._labels[call["id"]] = f"{call['name']} call {count} of {self.run_limit}"

            def wrap_tool_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
                """Run the tool call; a numbered call's answer, when it is a JSON object, gets `instructions.tool_call` first."""
                result = handler(request)
                label = self._labels.pop(request.tool_call["id"], None)
                if label is None or not isinstance(result, ToolMessage) or not isinstance(result.content, str):
                    return result
                try:
                    answer = json.loads(result.content)
                except ValueError:
                    return result
                instructions = answer.get("instructions", {}) if isinstance(answer, dict) else None
                if not isinstance(instructions, dict):
                    return result
                labelled = {"instructions": {"tool_call": label, **instructions}, **{key: value for key, value in answer.items() if key != "instructions"}}
                return result.model_copy(update={"content": json.dumps(labelled, ensure_ascii=False)})

            def after_model(self, state: Any, runtime: Any) -> Any:
                """Apply the budget after each model turn."""
                if budget.label_calls and self.run_limit is not None:
                    self._number_calls(state)
                update = super().after_model(state, runtime)
                # 'update' is None when the model didn't call any tool, or when the run limit is None (between runs).
                # If it did call a tool, but the run limit was reached, the code below replace the base's generic refusal with one that names the agent's own tools and the ones it must finish with.
                # "messages" is a list of ToolMessage objects : or each blocked call, a generic ToolMessage with status="error". If none, messages is empty.
                if not update or not update.get("messages") or self.run_limit is None:
                    return update
                refusals = []
                for message in update["messages"]:
                    logger.log_warning(f"tool budget of {self.run_limit} calls spent: {message.name} was refused")
                    error = {"error": _tool_budget_message(self.run_limit, message.name, finish)}
                    refusals.append(ToolMessage(content=json.dumps(error), tool_call_id=message.tool_call_id, name=message.name, status="error"))
                # The spread keeps the base's counter keys; the explicit "messages" replaces the base's generic refusals with ours.
                return {**update, "messages": refusals}

        return ToolBudgetLimit()

    def _serialized_tools_middleware(self) -> Any:
        """Middleware for an agent that can trade: its tool calls run one at a time, in every trading mode.

        LangGraph runs the tool calls of one model turn on worker threads at once. Broker state is not built for that
        (the backtest broker's account read raised `dictionary changed size during iteration` while a submit added an
        order) and neither is a tool's check-then-act state (an order-readiness check). One lock per agent makes the
        calls take turns; the strategy thread is blocked in the agent run meanwhile. Read-only agents do not get it,
        so their news and data calls stay parallel.
        """
        from langchain.agents.middleware import wrap_tool_call

        lock = threading.RLock()

        @wrap_tool_call
        def one_tool_call_at_a_time(request: Any, handler: Callable[[Any], Any]) -> Any:
            """Run the tool call while holding this agent's lock."""
            with lock:
                return handler(request)

        return one_tool_call_at_a_time

    def _final_tools_middleware(self, final_tools: Sequence[str]) -> Any:
        """Middleware for an agent with `final_tools`: once one of them succeeded this run, end it without another model call.

        A reasoning model asked for a closing turn after its submit tool answered sometimes thinks until the
        context window is full (no text, no tool call): tens of thousands of tokens and minutes of generation
        for nothing. The run ends instead with an empty assistant message. A final tool whose result is an
        `{"error": ...}` (or a failed tool call) does not end the run: the model still gets its turn to correct it.
        Registered ahead of the telemetry middleware, so the skipped turn is not recorded as a model call.
        """
        from langchain.agents.middleware import ModelResponse, wrap_model_call
        from langchain_core.messages import AIMessage

        final = frozenset(final_tools)

        @wrap_model_call
        def end_after_final_tool(request: Any, handler: Callable[[Any], Any]) -> Any:
            """End the run once a final tool has returned."""
            for message in reversed(request.messages):  # the tool results since the model's last turn
                if getattr(message, "type", None) != "tool":
                    break
                if getattr(message, "name", None) in final and _tool_succeeded(message):
                    return ModelResponse(result=[AIMessage(content="")])
            return handler(request)

        return end_after_final_tool

    def _reasoning_effort_middleware(self, effort: ReasoningEffort) -> Any:
        """A `wrap_model_call` that sends `reasoning_effort` with every agent turn, until the server refuses it.

        A server that does not accept the value answers 400 with a message naming the field (vLLM: `reasoning.effort` on /v1/responses, "Input
        should be 'low', 'medium' or 'high'"); the call is then sent again without it and the manager drops the effort
        for every later call of every agent, so the refusal costs one extra request and one WARNING. Any other error
        propagates, and so does a refusal of the resend.
        """
        from langchain.agents.middleware import wrap_model_call

        @wrap_model_call
        def send_reasoning_effort(request: Any, handler: Callable[[Any], Any]) -> Any:
            """Send the reasoning effort to the server, dropping it for good if the server refuses it."""
            if self._reasoning_effort_refused:
                return handler(request)
            try:
                return handler(request.override(model_settings={**request.model_settings, "reasoning_effort": effort.value}))
            except Exception as exc:
                if "effort" not in str(exc):
                    raise
                self._reasoning_effort_refused = True
                logger.log_warning(f"the server refused reasoning_effort={effort.value}: sent without it for the rest of the run ({exc})")
                return handler(request)

        return send_reasoning_effort

    def _thinking_budget_middleware(self, agent_name: str, budget: int) -> Any:
        """A `wrap_model_call` that sends the thinking budget with every agent turn, until the server refuses it.

        The budget goes under two keys: vLLM's `thinking_token_budget` and llama-server's `reasoning_budget_tokens` (each
        server silently ignores the other's). Neither is an OpenAI field, so they go in the request body through `extra_body`. langchain_openai would let a
        call-level `extra_body` replace the model's, so this merges the model's, the call's and the budget. A server that does not
        accept it answers 400 with a message naming either key; the call is then sent again without both and
        the manager drops the budget for every later call of every agent, so the refusal costs one extra request and one
        WARNING. Any other error propagates, and so does a refusal of the resend.
        """
        from langchain.agents.middleware import wrap_model_call

        @wrap_model_call
        def send_thinking_budget(request: Any, handler: Callable[[Any], Any]) -> Any:
            """Send the thinking budget to the server, dropping it for good if the server refuses it."""
            if self._thinking_budget_refused:
                return handler(request)
            # vLLM reads thinking_token_budget, llama-server reads reasoning_budget_tokens; each ignores the other's key.
            budget_fields = {"thinking_token_budget": budget, "reasoning_budget_tokens": budget}
            extra_body = {**(getattr(request.model, "extra_body", None) or {}), **(request.model_settings.get("extra_body") or {}), **budget_fields}
            try:
                response = handler(request.override(model_settings={**request.model_settings, "extra_body": extra_body}))
            except Exception as exc:
                if not any(key in str(exc) for key in budget_fields):
                    raise
                self._thinking_budget_refused = True
                logger.log_warning(f"[{agent_name}] the server refused thinking_token_budget={budget}: sent without it for the rest of the run ({exc})")
                return handler(request)
            _warn_if_budget_reached(agent_name, budget, response)
            return response

        return send_thinking_budget

    def _telemetry_middleware(self, agent_name: str) -> Any:
        """Middleware that records every model call for `agent_name`."""
        from langchain.agents.middleware import wrap_model_call

        @wrap_model_call
        def record_call(request: Any, handler: Callable[[Any], Any]) -> Any:
            """Time the model call and record it."""
            started = time.perf_counter()
            response = handler(request)
            self._record_call(agent_name, request.model, response, (time.perf_counter() - started) * 1000)
            return response

        return record_call

    def _record_call(self, agent_name: str, chat_model: Any, response: Any, latency_ms: float) -> None:
        """Record one model call's usage and latency in the telemetry store."""
        assert self._telemetry_now is not None
        ai_message = _last_ai_message(response)
        usage = usage_from_message(ai_message)
        call = CallRecord(
            ts=self._telemetry_now(),
            agent=agent_name,
            model=getattr(chat_model, "model_name", None),
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            reasoning_tokens=usage.reasoning_tokens,
            total_tokens=usage.total_tokens,
            latency_ms=latency_ms,
            tool_calls=len(getattr(ai_message, "tool_calls", None) or []),
        )
        self._calls.append(call)
        if self._telemetry_store is not None:
            try:
                self._telemetry_store.record(call)
            except LLMStatsError as exc:
                logger.log_warning(f"agent telemetry not persisted: {exc}")  # observational: never break the agent run

    def create(
        self,
        *,
        name: str,
        system_prompt: str,
        model: str | BaseChatModel | None = None,
        tools: Sequence[Callable[..., Any] | BaseTool] | None = None,
        timeout_seconds: float | None = None,
        temperature: float | None = None,
        budget: ToolBudget | None = None,
        final_tools: Sequence[str] | None = None,
        compact_history: bool = False,
        max_output_tokens: int | None = None,
        thinking_token_budget: int | None = None,
        middleware: Sequence[Any] | None = None,
    ) -> AgentHandle:
        """Build and register a named agent; raises `ValueError` if `name` is already taken.

        `timeout_seconds` defaults to `None` -- no request timeout at all, deliberately, since a
        reasoning-capable local model can legitimately take minutes per call and a
        framework-imposed default would silently break that use case. It only applies when
        `model` is a string resolved through `LLMCredentials`; a pre-built `BaseChatModel`
        instance passed as `model` configures its own timeout and ignores this parameter.

        `temperature` defaults to `None` -- nothing is sent, so the server's own default applies (vLLM: the
        model's `generation_config.json`). Like `timeout_seconds`, it only applies when `model` is a string;
        a pre-built `BaseChatModel` keeps its own sampling settings. The telemetry summary records the
        temperature the chat model actually has.

        `budget` (default: every tool counted, no labels) says how a per-run `tool_budget` (see `AgentHandle.run`)
        treats the agent's tools: which ones it never counts or refuses (see `ToolBudget`).

        `final_tools` names the tools whose successful call ends the run: the model is not asked for another
        turn (see `_final_tools_middleware`). For an agent whose job is to hand one result over, not for a
        tool the agent may call several times. Default: none, the model always gets its closing turn.

        `compact_history` summarizes the run's older messages once its history reaches 80% of the model's
        input window (`agents/compaction.py`); the window is `LLM_MAX_INPUT_TOKENS` for a model built here,
        the model's own profile otherwise, and a `ConfigurationError` when neither gives one.

        `max_output_tokens` caps every agent turn's output, reasoning included (`agents/output_cap.py`), so a
        turn that would think until the window is full stops at `finish_reason="length"`; compaction's summary call
        is not capped. Default: no cap.

        `thinking_token_budget` (opt-in, default: nothing is sent) is vLLM's field: when a turn's reasoning reaches that many
        tokens the server ends the thinking and the turn goes on to its answer or tool call. It is sent in the request body
        (`extra_body`, merged with the model's own) with every agent turn, also to a pre-built model (the caller sets it, the
        environment does not). A server that refuses it is sent the call again without it and the manager drops it for all later
        calls (`_thinking_budget_middleware`). A budget not below `max_output_tokens` is allowed but warned about, since the cap
        then stops the turn first. Compaction's summary call never gets it.

        `LLM_REASONING_EFFORT` (`LLMCredentials.reasoning_effort`), when set, is sent as `reasoning_effort` with every agent
        turn of a model built here; a pre-built model gets none. A server that refuses it is sent the call again without it,
        and the manager drops it for all later calls (`_reasoning_effort_middleware`). Compaction's summary call never gets it.

        `middleware` adds the caller's own LangChain middleware, inside every framework middleware but the output
        cap, thinking budget, reasoning effort, compaction and telemetry: a model call it makes (a retry, say) is capped and recorded like any other.
        """
        if name in self._agents:
            raise ValueError(f"Agent with name {name!r} already exists.")
        if max_output_tokens is not None and max_output_tokens < 1:
            raise ValueError(f"max_output_tokens must be at least 1, got {max_output_tokens}")
        if thinking_token_budget is not None and thinking_token_budget < 1:
            raise ValueError(f"thinking_token_budget must be at least 1, got {thinking_token_budget}")
        if thinking_token_budget is not None and max_output_tokens is not None and thinking_token_budget >= max_output_tokens:
            logger.log_warning(
                f"[{name}] thinking budget of {thinking_token_budget} tokens is not below the output cap of {max_output_tokens}: the cap stops the turn first and the budget never fires"
            )

        chat_model = self._resolve_model(model, timeout_seconds, temperature)
        effort = None if model is not None and not isinstance(model, str) else self._credentials_source().reasoning_effort
        try:
            from langchain.agents import create_agent

            glm_format = _is_glm_model(getattr(chat_model, "model_name", None))
            tool_list = list(tools or [])
            limiter = self._tool_budget_middleware([_tool_name(tool) for tool in tool_list], budget or ToolBudget(), final_tools or ())
            stack = [
                self._tool_call_repair_middleware(glm_format=glm_format),
                self._forced_tool_choice_middleware(),
                limiter,
            ]
            if any(getattr(tool, "mutates_trading", False) for tool in tool_list):
                stack.append(self._serialized_tools_middleware())
            if final_tools:
                stack.append(self._final_tools_middleware(final_tools))
            stack.extend(middleware or ())
            if max_output_tokens is not None:
                stack.append(output_cap_middleware(max_output_tokens))
            if thinking_token_budget is not None:
                stack.append(self._thinking_budget_middleware(name, thinking_token_budget))
            if effort is not None:
                stack.append(self._reasoning_effort_middleware(effort))
            if compact_history:
                stack.append(compaction_middleware(chat_model))
            if self._telemetry_now is not None:
                stack.append(self._telemetry_middleware(name))
            agent = create_agent(model=chat_model, tools=tool_list, system_prompt=system_prompt, middleware=stack)
        except ConfigurationError:
            raise  # a missing setting, not a broken agent: the caller refuses to start on it
        except Exception as exc:
            raise AgentError(f"failed to create agent {name!r}: {exc}") from exc

        handle = AgentHandle(name, agent, limiter)
        self._agents[name] = handle
        self._temperatures[name] = getattr(chat_model, "temperature", None)
        self._reasoning_efforts[name] = effort
        self._thinking_budgets[name] = thinking_token_budget
        return handle

    def _resolve_model(self, model: str | BaseChatModel | None, timeout_seconds: float | None, temperature: float | None = None) -> Any:
        """Resolve a model name (or ready chat model) to a chat model with the run's timeout and temperature."""
        if model is not None and not isinstance(model, str):
            return model  # already a chat-model instance -- used as-is, LLMCredentials and timeout_seconds untouched

        try:
            from langchain_core.language_models import ModelProfile
            from langchain_openai import ChatOpenAI
            from pydantic import SecretStr
        except Exception as exc:
            raise AgentError(f"could not import langchain_openai: {exc}") from exc

        credentials = self._credentials_source()
        model_id = model if model is not None else credentials.default_model
        if not model_id:
            raise ConfigurationError("No model id given and LLM_MODEL is not set; pass model=... explicitly or set LLM_MODEL in the strategy's env file")
        profile: ModelProfile | None = None
        if credentials.max_input_tokens is not None:
            profile = {"max_input_tokens": credentials.max_input_tokens}
        try:
            return ChatOpenAI(
                model=model_id,
                base_url=credentials.base_url,
                api_key=SecretStr(credentials.api_key),
                timeout=timeout_seconds,
                temperature=temperature,
                profile=profile,
                use_responses_api=True,  # /v1/responses: langchain sends each turn's reasoning item back
            )
        except Exception as exc:
            raise AgentError(f"could not build chat model {model_id!r}: {exc}") from exc

    def __getitem__(self, name: str) -> AgentHandle:
        """The agent registered under `name`."""
        return self._agents[name]

    def __contains__(self, name: str) -> bool:
        """Whether an agent is registered under `name`."""
        return name in self._agents
