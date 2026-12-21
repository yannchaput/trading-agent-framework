# agents/models.py Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Move the model-family tool-call parsers out of `agents/manager.py` into `agents/models.py`, and their unit tests into `tests/agents/test_agent_models.py`.

**Architecture:** Pure move: code bodies unchanged, three functions made public. `manager.py` imports them; the repair middleware stays in the manager (LangChain imports stay there).

**Tech Stack:** Python 3.14, uv, pytest, ruff, pyright, interrogate.

**Spec:** `docs/superpowers/specs/2026-12-21-agent-models-module-design.md`

## Global Constraints

- No behaviour change; bodies, docstrings and the `# ty: ignore[unresolved-attribute]` comment move verbatim.
- New names: `parse_pseudo_tool_call`, `is_glm_model`, `parse_glm_tool_call`; constants stay `_GLM_ARG_KEY`, `_GLM_TOOL_NAME`, `_GLM_ARGUMENT`.
- `agents/models.py` imports only the standard library (`json`, `re`, `typing.Any`); no LangChain.
- No change to `agents/CLAUDE.md`.

## Review Focus

- A leftover import of `_parse_glm_tool_call` / `_is_glm_model` / `_parse_pseudo_tool_call` anywhere (src, packages, tests, scripts) breaks at import: grep must be empty.
- `json` stays imported in `manager.py` (still used by `_tool_succeeded` and the budget code); `re` goes.
- Middleware tests in `test_agent_manager_tool_call_repair.py` still pass unchanged (they prove the wiring).

---

### Task 1: Create `agents/models.py` and move the parser tests

**Files:**
- Create: `src/trading_agent_framework/agents/models.py`
- Modify: `src/trading_agent_framework/agents/manager.py:10-101` (remove the three functions and constants, `import re`; add the import)
- Create: `tests/agents/test_agent_models.py`
- Modify: `tests/agents/test_agent_manager_tool_call_repair.py:23,192-224`

**Interfaces:**
- Produces: `parse_pseudo_tool_call(content: Any, valid_names: set[str]) -> tuple[str, dict[str, Any]] | None`, `is_glm_model(model_name: str | None) -> bool`, `parse_glm_tool_call(content: Any, valid_names: set[str]) -> tuple[str, dict[str, Any]] | None`, all in `trading_agent_framework.agents.models`.

- [ ] **Step 1: Write the test file** — move `test_the_glm_parser_reads_the_tool_name_glued_to_prose_and_every_argument`, `test_the_glm_parser_strips_whitespace_around_keys_and_values`, `test_the_glm_parser_rejects_what_it_cannot_read_unambiguously`, `test_glm_models_are_recognized_by_name` and `_GLM_CONTENT` verbatim into `tests/agents/test_agent_models.py`, calling the public names, imported from `trading_agent_framework.agents.models`. Delete them from the repair test file; it keeps `_GLM_CONTENT` (used by `test_a_glm_model_s_leaked_tool_call_is_repaired_and_actually_runs`) and imports only `AgentManager`.
- [ ] **Step 2: Run** `uv run pytest tests/agents/test_agent_models.py -q` — Expected: collection error, `No module named 'trading_agent_framework.agents.models'`.
- [ ] **Step 3: Move the code** into `agents/models.py` with a module docstring (models that write tool calls as text; how each format is recovered). In `manager.py`: `from trading_agent_framework.agents.models import is_glm_model, parse_glm_tool_call, parse_pseudo_tool_call`, update the three call sites and the `_tool_call_repair_middleware` docstring references.
- [ ] **Step 4: Run** `grep -rn "_parse_glm_tool_call\|_is_glm_model\|_parse_pseudo_tool_call" src packages tests scripts` — Expected: no output. Then `uv run pytest tests/agents -q` — Expected: all pass.
- [ ] **Step 5: Quality gate** — `uv run ruff check && uv run ruff format --check && uv run pyright && uv run pytest --cov -q && uv run interrogate -v`; all green, coverage >= 80%.
- [ ] **Step 6: Commit**

```bash
git add src/trading_agent_framework/agents/models.py src/trading_agent_framework/agents/manager.py tests/agents/test_agent_models.py tests/agents/test_agent_manager_tool_call_repair.py
git commit -m "refactor(agents): move model-specific tool-call parsers to agents/models.py"
```
