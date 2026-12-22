#!/usr/bin/env python3
"""Manual run of the point-in-time universe history against the real Alpaca and SEC.

NOT part of the automated test suite: the suite never touches the network. Run it by hand:

    uv run --env-file env/.env.<strategy>.paper python scripts/tests/smoke_universe_history.py

It needs `ALPACA_DATA_*` and `SEC_EDGAR_USER_AGENT`. It builds the history from 2017-03 to the current month with
`ensure_universe_history`, writing the history file to a temporary directory (the real
`data/universe/us_stock_universe_history.json` is not touched) and using the REAL cache, `cache/universe_history/`, so a
rerun or a later backtest reuses the download. The first run downloads about ten years of prices for some 16,000 stocks.

Six checks, each printed as PASS or FAIL; the exit code is non-zero on any FAIL.
"""

from __future__ import annotations

import sys
import tempfile
from datetime import date
from pathlib import Path

from trading_agent_strategies.common.all_stocks.bars import read_bars
from trading_agent_strategies.common.all_stocks.build import FIRST_MONTH, AllStocks, ensure_universe_history
from trading_agent_strategies.common.all_stocks.listings import owner_at
from trading_agent_strategies.common.universe_params import BACKTEST_FUNDS, MIN_PRICE, TOP_N

CHECK_MONTH = "2017-06"
BEFORE_MONTH = date(2017, 5, 31)  # the last session before 2017-06


def check_nvda_in_2017_06(built: AllStocks) -> tuple[bool, str]:
    """Check that NVDA is in the 2017-06 list.

    Args:
        built: The built universe.

    Returns:
        A (passed, detail) pair; the detail is printed next to the verdict.
    """
    symbols = built.history.months[CHECK_MONTH]
    if "NVDA" not in symbols:
        return False, f"NVDA is not among the {len(symbols)} symbols of {CHECK_MONTH}"
    return True, f"NVDA is number {symbols.index('NVDA') + 1} of {len(symbols)} in {CHECK_MONTH}"


def check_prices_in_2017_06(built: AllStocks) -> tuple[bool, str]:
    """Check that every symbol of the 2017-06 list traded at the minimum price or more before the month.

    Args:
        built: The built universe.

    Returns:
        A (passed, detail) pair; the detail is printed next to the verdict.
    """
    below: list[str] = []
    for symbol in built.history.months[CHECK_MONTH]:
        listing = owner_at([listing for listing in built.listings if listing.ticker == symbol], BEFORE_MONTH)
        frame = read_bars(built.cache_dir, listing.file)
        closes = frame.loc[frame.index.date <= BEFORE_MONTH, "traded_close"]
        if closes.empty or float(closes.iloc[-1]) < MIN_PRICE:
            below.append(symbol)
    if below:
        return False, f"{len(below)} symbol(s) of {CHECK_MONTH} under ${MIN_PRICE:g} on {BEFORE_MONTH}: {', '.join(below[:20])}"
    return True, f"all {len(built.history.months[CHECK_MONTH])} symbols of {CHECK_MONTH} traded at ${MIN_PRICE:g} or more on {BEFORE_MONTH}"


def check_at_most_top_n(built: AllStocks) -> tuple[bool, str]:
    """Check that no month's list is longer than the top-N limit.

    Args:
        built: The built universe.

    Returns:
        A (passed, detail) pair; the detail is printed next to the verdict.
    """
    largest_month, largest = max(((month, len(symbols)) for month, symbols in built.history.months.items()), key=lambda item: item[1])
    return largest <= TOP_N, f"the longest list has {largest} symbols ({largest_month}), the limit is {TOP_N}"


def check_universe_moves(built: AllStocks) -> tuple[bool, str]:
    """Check that the universe changes over time: some symbols of the first month are gone from the latest list.

    Args:
        built: The built universe.

    Returns:
        A (passed, detail) pair; the detail is printed next to the verdict.
    """
    months = built.history.months
    latest = max(months)
    gone = sorted(set(months[CHECK_MONTH]) - set(months[latest]))
    return bool(gone), f"{len(gone)} symbol(s) of {CHECK_MONTH} are not in {latest}'s list (e.g. {', '.join(gone[:5]) or 'none'})"


def check_delisted_stocks(built: AllStocks) -> tuple[bool, str]:
    """Check that two companies delisted since are in the lists until they stopped trading, and not after.

    Args:
        built: The built universe.

    Returns:
        A (passed, detail) pair; the detail is printed next to the verdict.
    """
    months = built.history.months
    wrong = [f"{symbol} {month}" for symbol, month in (("SIVB", "2023-02"), ("TWTR", "2022-09")) if symbol not in months[month]]
    wrong += [f"{symbol} {month}" for symbol, month in (("SIVB", "2023-04"), ("TWTR", "2022-12")) if symbol in months[month]]
    return not wrong, f"wrong: {', '.join(wrong) or 'none'}; {built.counts}"


def check_no_fund(built: AllStocks) -> tuple[bool, str]:
    """Check that the funds cached for the strategies are in no list.

    Args:
        built: The built universe.

    Returns:
        A (passed, detail) pair; the detail is printed next to the verdict.
    """
    listed = sorted({symbol for symbols in built.history.months.values() for symbol in symbols} & set(BACKTEST_FUNDS))
    return not listed, f"funds in a list: {', '.join(listed) or 'none'}"


CHECKS = (
    ("1. NVDA is in the 2017-06 list", check_nvda_in_2017_06),
    ("2. every 2017-06 symbol traded at $10 or more on 2017-05-31", check_prices_in_2017_06),
    ("3. no list has more than 1,200 symbols", check_at_most_top_n),
    ("4. a 2017-06 symbol is absent from the latest month's list", check_universe_moves),
    ("5. SIVB and TWTR are listed until they were delisted", check_delisted_stocks),
    ("6. SPY and the parking funds are in no list", check_no_fund),
)


def run_checks(built: AllStocks) -> bool:
    """Print PASS or FAIL for each check; True when all passed."""
    ok_all = True
    for title, check in CHECKS:
        try:
            ok, detail = check(built)
        except Exception as exc:  # a manual script: report any parse or file failure as a FAIL
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        ok_all = ok_all and ok
        print(f"{'PASS' if ok else 'FAIL'}: {title}\n      {detail}")
    return ok_all


def main() -> int:
    """Build the point-in-time universe history in a temporary file and run the checks on it.

    Returns:
        The process exit code: 0 on success or when skipped, 1 on failure.
    """
    end = date.today().replace(day=1)
    with tempfile.TemporaryDirectory() as tmp:
        try:
            built = ensure_universe_history(FIRST_MONTH, end, output_dir=Path(tmp))
        except Exception as exc:
            print(f"FAIL: building the history {FIRST_MONTH:%Y-%m} to {end:%Y-%m}\n      {type(exc).__name__}: {exc}")
            return 1
    history = built.history
    print(f"built {len(history.months)} monthly lists, {min(history.months)} to {max(history.months)} (pool of {history.pool_date})")
    return 0 if run_checks(built) else 1


if __name__ == "__main__":
    sys.exit(main())
