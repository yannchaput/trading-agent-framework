"""Model-specific tool-call parsers (`agents/models.py`).

glm-4.7-flash sometimes writes its own template instead of a JSON call:
`remember_decision<arg_key>text</arg_key><arg_value>...</arg_value></tool_call>`, often glued to prose
(observed in news_binary live/paper/backtest logs). The repair middleware that uses these parsers is
tested in `test_agent_manager_tool_call_repair.py`.
"""

from __future__ import annotations

import pytest

from trading_agent_framework.agents.models import is_glm_model, parse_glm_tool_call

_GLM_CONTENT = (
    "The regime stays defensive. 本次未完成切换。remember_decision<arg_key>text</arg_key><arg_value>No regime flip; remain in SHV.</arg_value>"
    "<arg_key>symbol</arg_key><arg_value>SHV</arg_value><arg_key>action</arg_key><arg_value>hold</arg_value></tool_call>"
)


def test_the_glm_parser_reads_the_tool_name_glued_to_prose_and_every_argument() -> None:
    assert parse_glm_tool_call(_GLM_CONTENT, {"remember_decision"}) == (
        "remember_decision",
        {"text": "No regime flip; remain in SHV.", "symbol": "SHV", "action": "hold"},
    )


def test_the_glm_parser_strips_whitespace_around_keys_and_values() -> None:
    content = "<tool_call>remember_decision\n<arg_key> text </arg_key>\n<arg_value>\nKEEP\n</arg_value>\n</tool_call>"

    assert parse_glm_tool_call(content, {"remember_decision"}) == ("remember_decision", {"text": "KEEP"})


@pytest.mark.parametrize(
    "content",
    [
        # Starts mid-call: no tool name before the first <arg_key> (observed in a backtest log).
        "Trade plan: No trade.</arg_value><arg_key>text</arg_key><arg_value>DEFENSIVE</arg_value></tool_call>",
        "not_a_real_tool<arg_key>text</arg_key><arg_value>x</arg_value></tool_call>",
        "remember_decision without any argument tags",
        "remember_decision<arg_key>text</arg_key> but the value tag never comes",
    ],
)
def test_the_glm_parser_rejects_what_it_cannot_read_unambiguously(content: str) -> None:
    assert parse_glm_tool_call(content, {"remember_decision"}) is None


@pytest.mark.parametrize(
    ("model_name", "expected"),
    [("glm-4.7-flash", True), ("zai-org/GLM-4.7-Flash", True), ("qwen3-8b", False), ("", False), (None, False)],
)
def test_glm_models_are_recognized_by_name(model_name: str | None, expected: bool) -> None:
    assert is_glm_model(model_name) is expected
