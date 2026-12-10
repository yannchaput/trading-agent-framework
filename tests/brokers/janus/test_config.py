from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pytest

from trading_agent_framework.brokers.janus.config import config_path, ledger_path, load_budgets
from trading_agent_framework.config.env import TradingMode
from trading_agent_framework.utils.errors import ConfigurationError


def test_load_budgets_reads_decimal_budgets(tmp_path: Path) -> None:
    path = tmp_path / "janus.json"
    path.write_text('{"strategies": [{"name": "bull_bear", "budget": 5000}, {"name": "cross_momentum", "budget": 3000.5}]}')

    assert load_budgets(path) == {"bull_bear": Decimal("5000"), "cross_momentum": Decimal("3000.5")}


@pytest.mark.parametrize(
    "text",
    [
        None,
        "{",
        "{}",
        '{"strategies": [{"name": "a", "budget": 1}, {"name": "a", "budget": 2}]}',
        '{"strategies": [{"name": "a", "budget": 0}]}',
        '{"strategies": [{"name": "a", "budget": -1}]}',
        '{"strategies": [{"name": "a", "budget": "abc"}]}',
    ],
    ids=["missing", "invalid-json", "no-strategies", "duplicate", "zero", "negative", "not-a-number"],
)
def test_load_budgets_rejects_bad_files(tmp_path: Path, text: str | None) -> None:
    path = tmp_path / "janus.json"
    if text is not None:
        path.write_text(text)

    with pytest.raises(ConfigurationError) as excinfo:
        load_budgets(path)
    assert str(path) in str(excinfo.value)


def test_paths_follow_the_mode(tmp_path: Path) -> None:
    assert config_path(tmp_path, TradingMode.LIVE) == tmp_path / "data/janus/janus_config-live.json"
    assert ledger_path(tmp_path, TradingMode.PAPER).name == "janus_ledger-paper.db"
