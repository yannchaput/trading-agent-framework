# agents/models.py: model-specific tool-call parsers

## Intent

Gather the code that depends on how a model family writes text (not on the server) in one module,
`agents/models.py`, so `manager.py` keeps only agent building and middleware. Server-specific code
(thinking budget, reasoning effort, output cap, config comments) stays where it is: moving it would
make the manager harder to read.

## Scope

- Move from `agents/manager.py` to `agents/models.py`, code unchanged, names made public:
  `_parse_pseudo_tool_call` -> `parse_pseudo_tool_call`, `_is_glm_model` -> `is_glm_model`,
  `_parse_glm_tool_call` -> `parse_glm_tool_call`, plus the three private `_GLM_*` constants.
- `manager.py` imports them; `_tool_call_repair_middleware` stays in the manager (LangChain imports
  stay in `manager.py`). Drop `re` (and `json` only if unused).
- Tests: the pure parser tests (`test_the_glm_parser_*`, `test_glm_models_are_recognized_by_name`) move
  to `tests/agents/test_agent_models.py`; the middleware tests stay in
  `test_agent_manager_tool_call_repair.py`.

## Non-goals

No behaviour change, no new wrapper function, no change to `agents/CLAUDE.md`.

## Approaches

- **Move only (picked):** smallest diff, same behaviour.
- One wrapper `parse_text_tool_call(text, names, model_name)`: changes the call site for nothing asked.
- Move the repair middleware too: puts LangChain code in a pure module.

No other model-specific code was found in `src/` or `packages/` (searched GLM, Qwen, Gemma, Mistral,
DeepSeek, gpt-oss, think/tool-call tags, model-name checks).
