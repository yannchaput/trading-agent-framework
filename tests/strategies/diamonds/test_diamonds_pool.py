from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from trading_agent_strategies.diamonds.parameters import DiamondsParams
from trading_agent_strategies.diamonds.pool import as_traded, pool_row

PARAMS = DiamondsParams()


def _closes(*, low: float = 50.0, last: float = 60.0, sessions: int = 260) -> list[float]:
    """100 for most of the year, a fall to `low`, then a rise to `last` over the last 30 sessions."""
    return [100.0] * (sessions - 90) + [low] * 60 + list(np.linspace(low, last, 30))


def _frame(closes: list[float], *, traded: float | None = None, volume: float = 1_000.0) -> pd.DataFrame:
    """Daily bars; with `traded`, the last close really traded at that price (a later split changed the others)."""
    index = pd.date_range(end=datetime(2025, 5, 7, 20, tzinfo=UTC), periods=len(closes), freq="D")
    frame = pd.DataFrame({"open": closes, "high": closes, "low": closes, "close": closes, "volume": volume}, index=index)
    if traded is not None:
        scale = traded / closes[-1]
        frame["traded_close"], frame["traded_volume"] = frame["close"] * scale, frame["volume"] / scale
    return frame


def test_a_stock_down_forty_percent_and_rising_again_is_in() -> None:
    row = pool_row("AAA", _frame(_closes()), PARAMS)

    assert row is not None
    assert (row.symbol, row.fall, row.rise, row.price) == ("AAA", pytest.approx(0.4), pytest.approx(0.2), 60.0)
    assert row.change_20 == pytest.approx(60 / _closes()[-21] - 1)
    assert row.dollars_per_day == pytest.approx(1_000 * float(np.median(_closes()[-20:])))


@pytest.mark.parametrize(
    "closes",
    [
        pytest.param(_closes(last=61.0), id="fell only 39%"),
        pytest.param([100.0] * 170 + [40.0] * 40 + [70.0] * 25 + list(np.linspace(40, 45, 25)), id="under its 50-day average"),
        pytest.param([100.0] * 170 + [40.0] * 60 + [59.0] * 5 + [58.0] * 25, id="down over 20 sessions"),
        pytest.param(_closes(sessions=251), id="less than a year of history"),
    ],
)
def test_each_condition_is_needed(closes: list[float]) -> None:
    assert pool_row("AAA", _frame(closes), PARAMS) is None


def test_the_price_is_the_one_traded_that_day() -> None:
    row = pool_row("AAA", _frame([300.0] * 170 + [142.0] * 60 + list(np.linspace(142, 170.8, 30)), traded=4.88), PARAMS)

    assert row is not None
    assert row.price == pytest.approx(4.88)
    assert row.fall == pytest.approx(1 - 170.8 / 300)


def test_there_is_no_limit_on_price_or_traded_dollars() -> None:
    row = pool_row("AAA", _frame([value / 1_000 for value in _closes()], volume=10.0), PARAMS)

    assert row is not None
    assert row.price == pytest.approx(0.06)


def test_a_stock_with_a_missing_price_is_left_out() -> None:
    assert pool_row("AAA", _frame([*_closes()[:-1], float("nan")]), PARAMS) is None


def test_prices_shown_end_at_the_traded_price_and_keep_their_changes() -> None:
    frame = _frame([100.0, 85.4, 170.8], traded=4.88)

    shown = as_traded(frame)

    assert shown["close"].tolist() == pytest.approx([4.88 * 100 / 170.8, 2.44, 4.88])
    assert shown["volume"].iloc[-1] == pytest.approx(1_000 * 170.8 / 4.88)
    assert frame["close"].iloc[-1] == 170.8


def test_prices_without_a_traded_column_are_shown_as_they_are() -> None:
    assert as_traded(_frame([10.0, 11.0]))["close"].tolist() == [10.0, 11.0]
