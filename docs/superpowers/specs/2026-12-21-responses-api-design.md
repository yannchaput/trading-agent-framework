# Responses API migration (framework) — design

## Intent

Every agent calls the LLM through `/v1/chat/completions`, which OpenAI now treats as legacy and which has no standard
reasoning field. So each turn's reasoning is dropped today and never sent back. Move to `/v1/responses` with the stock
`ChatOpenAI(use_responses_api=True)`, as `benchmark-vllm-models` did (its PR #4,
`docs/superpowers/specs/2026-12-21-responses-api-design.md` there, live-probed on HyperQwen). The two projects then
measure the same thing.

## Goals

- Every agent model call goes to `/v1/responses` with stock `ChatOpenAI(use_responses_api=True)`; no subclass, no
  override of langchain or openai classes.
- Each assistant turn's reasoning item is sent back on later turns (langchain does this in Responses mode).
- Everything else behaves as today: tool calls and tool-call repair, forced first tool, output cap, thinking budget,
  `reasoning_effort` (and its drop-on-refusal), compaction, telemetry tokens, `AgentRunResult.finish_reason == "length"`
  on a cap stop, timeouts.

## Non-goals

- No `previous_response_id` / server-side state (vLLM's store leaks, llama.cpp has none): full history each turn.
- No switch to keep Chat Completions alongside: one API path.
- No streaming; no change to prompts, tools or strategy logic.

## Anti-goals

- A silent loss: repair that stops firing because content is now a list of blocks, a `finish_reason` that is never
  `"length"`, reasoning tokens that turn `None`, or a refusal match that no longer matches so a 400 kills the run.
- Reasoning text leaking into `AgentRunResult.output` (it must stay the reply's text blocks only).

## Accepted consequence (user's decision)

The reasoning round trip changes model behaviour (Qwen templates render past think blocks; Qwen4 thinks more on later
turns). Runs after this change are not comparable with older ones; the user accepts this.

## Approaches

1. **Switch everything to `/responses`, stock class** (chosen). One flag where the model is built, then fix the few
   places that read the reply or match error text. Same code the benchmark validated.
2. Per-strategy switch between the two APIs: two client paths, only useful if a server failed; none did in the
   benchmark's probe.
3. Stateful `previous_response_id`: rejected (leaking store on vLLM, unsupported on llama.cpp).
4. Share the benchmark's code as a package: the overlap is tiny; not worth a dependency.

## Design

- `manager._resolve_model`: `ChatOpenAI(..., use_responses_api=True)`, other arguments unchanged. Pre-built models
  passed by the caller are used as-is (their API is the caller's choice).
- `config.normalize_base_url`: strip a pasted `/responses` suffix as well as `/chat/completions`.
- `results.parse_agent_messages`: read `response_metadata["normalized_finish_reason"]` (langchain 1.8.7 maps a
  Responses `status: incomplete` / `max_output_tokens` to `"length"`, `completed` to `"stop"` or `"tool_call"`).
  The logged value for a tool-call turn becomes `tool_call` instead of `tool_calls` (only a log string reads it).
  Docstrings in `results.py`, `output_cap.py`, `manager.py`, and the bull_bear parameter comment follow.
- Tool-call repair middleware: pass `ai_message.text` (text blocks only) to `_parse_pseudo_tool_call` /
  `_parse_glm_tool_call`, not `ai_message.content`, which is a list of blocks in Responses mode.
- `output_cap`: unchanged (langchain renames `max_tokens` to `max_output_tokens`); verify the context-window refusal
  phrase (`"maximum context length"`) against vLLM's `/responses` error and adjust only if it differs.
- `reasoning_effort` middleware: unchanged (langchain turns it into `reasoning: {effort}`); verify the refusal match
  (`"reasoning_effort"` in the error text) against the `/responses` error and adjust only if it differs.
- Thinking budget middleware: unchanged (`extra_body` fields reach the server; llama.cpp copies the body onto its Chat
  Completions path).
- Telemetry: unchanged if langchain fills `usage_metadata.output_token_details.reasoning` from Responses usage; a test
  proves it.
- Tests: fakes and fixtures that build Chat Completions replies or `finish_reason` metadata move to Responses shapes
  (`tests/agents/`, `tests/strategies/bull_bear/test_bull_bear_graph.py`, any test that checks `ChatOpenAI`
  arguments). New tests: `use_responses_api=True` is set; `/responses` suffix stripped; cap stop reads `"length"`;
  repair works on block-list content; reasoning is sent back as an input item on the next turn (through langchain's
  payload builder, no network).
- Env files (gitignored, local only): each `LLM_BASE_URL` moves from `/v1/chat/completions` to `/v1/responses` on the
  same port (11 HyperQwen `:18020`, 8 vLLM `:8009`, 1 GLM `:8006`), so each strategy keeps its server.
- `agents/CLAUDE.md`: one decision bullet: stateless Responses API, reasoning round trip is langchain's, why.

## Constraints

- Python 3.14, `langchain-openai` 1.8.7 (raise the floor in `pyproject.toml` from `>=1.0` to `>=1.8.7`, since
  `normalized_finish_reason` and the Responses mapping depend on it).
- Quality gate as in the root `CLAUDE.md`; tests never touch the network.

## Live check before merge (user's go-ahead first)

One short bull_bear backtest (a few days) against HyperQwen `:18020`: the log shows tool calls, reasoning tokens and a
`finish_reason`; telemetry rows are populated; `reasoning_effort` is not refused. It calls the server only, stops
nothing.

## Left to the builder

- Exact test fixtures; which bull_bear window the live check uses.
- If a `/responses` refusal text differs, the new match string.
