# Responses API Migration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Every agent model call goes to `/v1/responses` through stock `ChatOpenAI(use_responses_api=True)`, with each
turn's reasoning sent back, and every other agent behaviour unchanged.

**Architecture:** One flag where `AgentManager._resolve_model` builds the model; langchain renames `max_tokens` and
`reasoning_effort` and round-trips reasoning items. The framework only adapts the code that reads a reply
(`results.py` finish reason, the tool-call repair middleware) and one refusal match.

**Tech Stack:** Python 3.14, uv, `langchain-openai` 1.8.7, `langchain` `create_agent` middleware, pytest.

**Spec:** `docs/superpowers/specs/2026-12-21-responses-api-design.md`

## Global Constraints

- `langchain-openai>=1.8.7` in `pyproject.toml` (was `>=1.0`); lock stays 1.8.7.
- No subclass or override of langchain/openai classes; LangChain imports stay inside method bodies (`agents/CLAUDE.md`).
- Tests never touch the network; quality gate of the root `CLAUDE.md` (ruff, format, pyright 0, pytest, cov >= 80%,
  interrogate >= 80%); no `noqa` / `type: ignore` additions.
- Stateless only: never `previous_response_id`, never `store`.

## Facts established offline (2026-12-21, langchain-openai 1.8.7, probe in the session scratchpad)

A Responses body with a `reasoning` item (`reasoning_text` content), a `message` item and a `function_call` item,
`status: incomplete`, `incomplete_details.reason: max_output_tokens`, built with
`_construct_lc_result_from_responses_api(Response.model_validate(body), output_version=chat.output_version)`, gives an
`AIMessage` whose:

- `content` is a list of blocks: `{"type": "reasoning", "id": "rs_1", "summary": [], "content": [{"type": "reasoning_text", "text": ...}]}`, `{"type": "text", "text": "hello", ...}`, `{"type": "function_call", ...}`;
- `.text == "hello"` (reasoning excluded); `tool_calls` parsed;
- `response_metadata["finish_reason"] == "incomplete"`, `["normalized_finish_reason"] == "length"`
  (`completed` gives `stop`, or `tool_call` when the reply has tool calls);
- `usage_metadata["output_token_details"]["reasoning"] == 15` from `output_tokens_details.reasoning_tokens`.

`chat._get_request_payload([HumanMessage, that AIMessage, ToolMessage], max_tokens=5, reasoning_effort="high")` gives
`max_output_tokens: 5`, `reasoning: {"effort": "high"}`, and `input` holding the reasoning item unchanged, then the
assistant message, the `function_call` and its `function_call_output`.

`openai`'s `Response.model_validate` needs `usage.input_tokens_details.cache_write_tokens` (set it to 0 in fixtures).

vLLM's `/responses` (`get_max_tokens`) clamps `max_output_tokens` to what is left of the window instead of refusing,
so `output_cap.py`'s retry-without-cap simply stops firing there; same outcome as today. Keep it (llama.cpp may still
refuse).

## Review Focus

- A text-only tool call repaired by the middleware keeps the turn's reasoning block, so it is still sent back (Task 2).
- A reply that is reasoning only (no text block) gives `output == ""`, not the reasoning text (Task 2).
- A cap stop on a tool-calling turn still reads `"length"` (incomplete wins over tool calls in langchain's mapping) (Task 2).
- A pasted URL ending in `/v1/responses/` (trailing slash, double slashes) normalises to `.../v1` (Task 1).
- A `/responses` refusal of the effort (`reasoning.effort` in the error, no `reasoning_effort` substring) is still
  dropped for the rest of the run instead of killing it (Task 3).

---

### Task 1: Build the model on `/responses`

**Files:**
- Modify: `src/trading_agent_framework/agents/manager.py` (`_resolve_model`, ~line 695)
- Modify: `src/trading_agent_framework/agents/config.py` (`normalize_base_url`, `_CHAT_COMPLETIONS_SUFFIX`)
- Modify: `pyproject.toml` (`langchain-openai>=1.8.7`), `uv.lock` via `uv lock`
- Test: `tests/agents/test_agent_config.py`, `tests/agents/test_agent_compaction.py` (or wherever `_resolve_model` is
  tested), `tests/agents/test_agent_manager_reasoning_effort.py`, `tests/agents/test_agent_manager_thinking_budget.py`

**Interfaces:**
- Produces: `_resolve_model(None, ...)` returns a `ChatOpenAI` with `use_responses_api is True`;
  `normalize_base_url(url) -> str` strips either suffix.

- [ ] **Step 1: Write the failing tests**
  - `test_agent_config.py`: extend the `normalize_base_url` parametrize with
    `("http://localhost:18020/v1/responses", "http://localhost:18020/v1")`,
    `("http://localhost:18020//v1/responses/", "http://localhost:18020/v1")`.
  - `test_resolve_model_uses_the_responses_api`: `_manager()._resolve_model(None, None).use_responses_api is True`.
  - Replace `test_a_real_chat_openai_puts_reasoning_effort_at_the_top_level_of_the_chat_completions_payload` with
    `test_a_real_chat_openai_sends_reasoning_effort_as_reasoning_effort_object`: on a
    `ChatOpenAI(..., use_responses_api=True)`, `payload["reasoning"] == {"effort": "xhigh"}` and
    `"reasoning_effort" not in payload`.
  - In the thinking-budget wire test, build the model with `use_responses_api=True`; assertions unchanged
    (`payload["extra_body"]` merged, no top-level `thinking_token_budget`).
  - `test_a_real_chat_openai_renames_the_output_cap` (in the output-cap tests, or the reasoning-effort file):
    `bind(max_tokens=5)` gives `payload["max_output_tokens"] == 5` and no `max_tokens` / `max_completion_tokens`.
  - `test_a_real_chat_openai_sends_the_reasoning_back`: build an `AIMessage` from a Responses body (fixture of the
    "Facts" section) and assert the next payload's `input` contains
    `{"type": "reasoning", ..., "content": [{"type": "reasoning_text", "text": "think hard"}]}`.
    Put the body builder in `tests/fakes.py` as `responses_reply(...) -> AIMessage` (params: `text`, `reasoning`,
    `tool_calls`, `status`, `incomplete_reason`, `reasoning_tokens`) so Task 2 reuses it.

- [ ] **Step 2: Run them, expect FAIL** — `uv run pytest tests/agents -q`: the new suffix, the flag and the
  effort-object tests fail.

- [ ] **Step 3: Implement** — add `use_responses_api=True` to the `ChatOpenAI(...)` call; make `normalize_base_url`
  strip `/chat/completions` or `/responses` (a tuple of suffixes); update its docstring and `_resolve_model`'s; raise
  the floor in `pyproject.toml`, run `uv lock`.

- [ ] **Step 4: Run** `uv run pytest tests/agents -q` — PASS.

- [ ] **Step 5: Commit** — `feat(agents): call the LLM through /v1/responses with the stock ChatOpenAI`.

### Task 2: Read Responses replies (finish reason, repair)

**Files:**
- Modify: `src/trading_agent_framework/agents/results.py` (`parse_agent_messages`, the `finish_reason` docstrings and
  comment at lines ~40 and ~51)
- Modify: `src/trading_agent_framework/agents/manager.py` (`_tool_call_repair_middleware`, ~line 296-306)
- Test: `tests/agents/test_agent_results.py`, the repair middleware tests (`grep -l repair tests/agents`)

**Interfaces:**
- Consumes: `tests.fakes.responses_reply` (Task 1).
- Produces: `AgentRunResult.finish_reason` is langchain's `normalized_finish_reason`: `"stop"`, `"tool_call"`,
  `"length"`, `"content_filter"`, `"refusal"`, `"error"`, `"other"` or `None`.

- [ ] **Step 1: Write the failing tests**
  - `test_agent_results.py`: change the fixtures' `response_metadata={"finish_reason": ...}` to the Responses form
    (`{"finish_reason": "incomplete", "normalized_finish_reason": "length"}`, tool-call turn
    `{"finish_reason": "completed", "normalized_finish_reason": "tool_call"}`); expected values unchanged except
    `tool_calls` -> `tool_call`.
  - `test_a_cap_stop_from_a_responses_reply_reads_length`: `parse_agent_messages([HumanMessage, responses_reply(status="incomplete", incomplete_reason="max_output_tokens", reasoning_tokens=15)])` gives `finish_reason == "length"`, `reasoning_tokens == 15`.
  - `test_a_cap_stop_on_a_tool_calling_turn_reads_length`: same with a tool call in the reply.
  - `test_reasoning_never_reaches_the_output`: a reply with `reasoning="secret"` and no text gives `output == ""`;
    with `text="hi"` gives `output == "hi"`.
  - Repair: `test_repair_parses_a_tool_call_written_in_a_text_block`: the model returns
    `responses_reply(text='{"name": "lookup", "arguments": {...}}', reasoning="r")`; the run calls the tool.
  - Repair: `test_repair_keeps_the_reasoning_block`: the repaired `AIMessage.content` still holds the reasoning block
    (same `id` and text) and no text block; `tool_calls` holds the repaired call.

- [ ] **Step 2: Run, expect FAIL** — `uv run pytest tests/agents -q`.

- [ ] **Step 3: Implement**
  - `results.py`: `finish_reason = metadata.get("normalized_finish_reason")`; docstring lists the values above.
  - Repair middleware: parse `ai_message.text` instead of `ai_message.content`; build the repaired message with
    `content=[block for block in ai_message.content if isinstance(block, dict) and block.get("type") == "reasoning"]`
    when `content` is a list, `""` otherwise.

- [ ] **Step 4: Run** `uv run pytest tests/agents tests/strategies/bull_bear -q` — PASS.

- [ ] **Step 5: Commit** — `feat(agents): read finish reason and repair text from Responses replies`.

### Task 3: Refusal matches, docs and env files

**Files:**
- Modify: `src/trading_agent_framework/agents/manager.py` (`_reasoning_effort_middleware` match, ~line 487; docstrings
  at ~446, ~498, ~606 that say Chat Completions / `max_completion_tokens`)
- Modify: `src/trading_agent_framework/agents/output_cap.py` (module docstring: `max_output_tokens`; vLLM clamps on
  `/responses`, the retry stays for servers that refuse)
- Modify: `packages/strategies/src/trading_agent_strategies/bull_bear/parameters.py:95` comment if it names Chat
  Completions fields
- Modify: `src/trading_agent_framework/agents/CLAUDE.md`
- Test: `tests/agents/test_agent_manager_reasoning_effort.py`

- [ ] **Step 1: Write the failing test** — `test_a_responses_refusal_of_the_effort_is_dropped`: same as the existing
  refusal test but the error text is
  `"1 validation error for ResponsesRequest\nreasoning.effort\n  Input should be 'none', 'minimal', 'low', 'medium', 'high' or 'xhigh'"`;
  the run finishes and `telemetry_summary()["a"]["reasoning_effort"] is None`.

- [ ] **Step 2: Run, expect FAIL.**

- [ ] **Step 3: Implement** — the match becomes `"effort" not in str(exc)` (covers `reasoning_effort` and
  `reasoning.effort`); docstrings updated. `agents/CLAUDE.md`: one bullet under Decisions:
  "**LLM calls go through `/v1/responses`, stateless.** Stock `ChatOpenAI(use_responses_api=True)`: langchain sends
  each turn's reasoning item back (Qwen templates render past think blocks; Qwen4 thinks less on later turns without
  them). Never `previous_response_id`: vLLM's store leaks, llama.cpp has none. A repaired tool call keeps its turn's
  reasoning block." and in the "Empty run" bullet say `finish_reason` is langchain's `normalized_finish_reason`.

- [ ] **Step 4: Run** the full gate: `uv run ruff check && uv run ruff format --check && uv run pyright && uv run pytest --cov && uv run interrogate -v` — all green, report numbers.

- [ ] **Step 5: Env files (local, gitignored, not committed)** — in the main checkout's `env/.env.*`, replace
  `/v1/chat/completions` with `/v1/responses` in `LLM_BASE_URL` (same ports). Check with
  `grep -h '^LLM_BASE_URL' env/.env.* | sort | uniq -c`: no `chat/completions` left.

- [ ] **Step 6: Commit** — `docs(agents): Responses API decisions; effort refusal matches /responses errors`.

### Task 4: Live check and review (user's go-ahead first)

- [ ] **Step 1:** Ask the user before running. Then one short bull_bear backtest against HyperQwen `:18020`
  (`uv run agent --start D --end D+3 sessions bull_bear backtesting`). Pass when: the log shows tool calls and
  submissions, at least one agent's telemetry row has non-null `reasoning_tokens`, no
  `server refused reasoning_effort` warning, no exception from the agents.
- [ ] **Step 2:** Stage the task's changes, run `/ponytail:ponytail-review`, fix every "Must fix", re-run the gate,
  list the "Should fix" to the user.
