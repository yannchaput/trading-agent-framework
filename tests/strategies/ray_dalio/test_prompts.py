from __future__ import annotations

from trading_agent_strategies.ray_dalio.prompts import (
    ANALYSTS,
    CONTEXT,
    DISAGREEMENT,
    FRED_SERIES,
    SYSTEM_PROMPTS,
    TASK_PROMPTS,
    UNIVERSE,
)


def _context_strings() -> list[str]:
    values: list[str] = []
    for value in CONTEXT.values():
        if isinstance(value, dict):
            values.extend(f"{key} {text}" for key, text in value.items())
        elif isinstance(value, list):
            values.extend(str(item) for item in value)
        elif isinstance(value, str):
            values.append(value)
    return values


def test_universe_is_the_official_etfs_plus_nine_with_shv_last():
    official = {"SPY", "QQQ", "IWM", "VNQ", "EEM", "FXI", "TLT", "IEF", "TIP", "GLD", "DBC", "UUP", "SHV"}
    added = {"HYG", "EMB", "XLP", "XLV", "XLU", "XLE", "EWJ", "INDA", "DBA"}
    assert set(UNIVERSE) == official | added and list(UNIVERSE)[-1] == "SHV"


def test_every_symbol_has_a_description_and_the_agents_get_them():
    assert all(isinstance(text, str) and text.strip() for text in UNIVERSE.values())
    assert CONTEXT["universe"] == UNIVERSE


def test_nothing_the_agents_read_mentions_leverage():
    texts = [*SYSTEM_PROMPTS.values(), *TASK_PROMPTS.values(), *_context_strings()]
    for word in ("leverage", "3x", "2x", "inverse", "TQQQ", "UPRO", "TMF"):
        assert all(word.lower() not in text.lower() for text in texts), word


def test_analysts_are_asked_to_expose_weak_assumptions():
    assert all("weak assumptions" in SYSTEM_PROMPTS[name] for name in ANALYSTS)


def test_the_disagreement_agent_has_the_official_traders_duties():
    text = SYSTEM_PROMPTS[DISAGREEMENT]
    assert "override" in text and "variable weights" in text
    for sleeve in ("growth", "duration", "inflation", "currency", "defensive"):
        assert sleeve in text, sleeve


def test_every_agent_has_a_system_and_a_task_prompt():
    assert set(SYSTEM_PROMPTS) == set(TASK_PROMPTS) == {*ANALYSTS, DISAGREEMENT}


def test_no_lumibot_tool_name_is_left():
    gone = ("alpaca_news", "account_portfolio", "account_positions", "market_last_price", "orders_submit_order", "list_fred_series", "LumiBot")
    texts = [*SYSTEM_PROMPTS.values(), *TASK_PROMPTS.values(), *_context_strings()]
    for name in gone:
        assert all(name not in text for text in texts), name


def test_only_the_disagreement_agent_is_told_to_submit_a_basket():
    assert "submit_basket" in SYSTEM_PROMPTS[DISAGREEMENT] and "submit_basket" in TASK_PROMPTS[DISAGREEMENT]
    assert "0.98" in SYSTEM_PROMPTS[DISAGREEMENT]  # the limit the tool enforces
    for name in ANALYSTS:
        assert "submit_basket" not in SYSTEM_PROMPTS[name] and "submit_basket" not in TASK_PROMPTS[name]
    assert all("submit_order" not in text for text in (*SYSTEM_PROMPTS.values(), *TASK_PROMPTS.values()))


def test_every_prompt_explains_the_trends_and_only_the_disagreement_one_the_last_basket():
    assert all("`trends`" in text for text in SYSTEM_PROMPTS.values())
    assert [name for name, text in SYSTEM_PROMPTS.items() if "`last_basket`" in text] == [DISAGREEMENT]


def test_every_agent_gets_the_fred_names_that_exist():
    for text in SYSTEM_PROMPTS.values():
        assert all(series in text for series in FRED_SERIES)
    assert {"BAMLH0A0HYM2", "DTWEXBGS", "DFEDTARU"} <= set(FRED_SERIES)
    assert not {"HYOAS", "DXY", "DRTSCIL", "TGA", "SP500"} & set(FRED_SERIES)  # names the agents made up, or that FRED refuses at a past date


def test_the_disagreement_agent_is_told_when_code_trades():
    text = SYSTEM_PROMPTS[DISAGREEMENT]
    assert "once a week" in text and "average" in text and "exactly as submitted" not in text
