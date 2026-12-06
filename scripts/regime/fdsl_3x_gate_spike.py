"""Spike: does a 3x tier gated on ADX strength + direction beat the shipped 3x-off fallout_defensive_swing_leveraged?

Design: docs/superpowers/specs/2026-12-07-fdsl-3x-gate-design.md (rules and pass bar fixed before running).

Run:
  uv run python scripts/regime/fdsl_3x_gate_spike.py check    # self-checks on synthetic series (no network)
  uv run python scripts/regime/fdsl_3x_gate_spike.py track    # synthetic 2x/3x funds against the real ones, 2011-2015
  uv run python scripts/regime/fdsl_3x_gate_spike.py select   # 1999 -> 2015: 16 variants + reference, writes the pass guard
  uv run python scripts/regime/fdsl_3x_gate_spike.py confirm  # 2016 -> 2026, the winner only, once

The tier decided from bars through session t-1 is held during session t (switches fill at its open).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
CACHE = REPO / "cache" / "regime"
DATA = CACHE / "fdsl_3x_gate_yahoo.parquet"

FUNDS = {"SSO": ("SPY", 2), "UPRO": ("SPY", 3), "QLD": ("QQQ", 2), "TQQQ": ("QQQ", 3)}
FEE = {2: 0.0090, 3: 0.0160}  # yearly cost per leverage; the 3x value sits above its 0.9% ratio because `track` showed 3x funds lagging 0.5-1.0%/yr


def load() -> dict[str, pd.DataFrame]:
    """Yahoo adjusted daily OHLC per ticker (lower-case columns), cached once so every mode reads the same data."""
    if not DATA.exists():
        import yfinance as yf

        raw = yf.download(
            ["SPY", "QQQ", "SSO", "QLD", "UPRO", "TQQQ", "SHV", "^IRX"],
            start="1999-03-10",
            end="2026-12-05",
            progress=False,
            auto_adjust=True,
        )
        raw.columns = [f"{ticker.lstrip('^')}|{field.lower()}" for field, ticker in raw.columns]
        CACHE.mkdir(parents=True, exist_ok=True)
        raw.to_parquet(DATA)
    flat = pd.read_parquet(DATA)
    out: dict[str, pd.DataFrame] = {}
    for ticker in sorted({column.split("|")[0] for column in flat.columns}):
        frame = flat[[c for c in flat.columns if c.startswith(ticker + "|")]]
        frame.columns = [c.split("|")[1] for c in frame.columns]
        out[ticker] = frame.dropna(subset=["close"])
    return out


def cash_returns(data: dict[str, pd.DataFrame]) -> pd.Series:
    """Daily cash return: SHV close-to-close where it exists, else the previous close's ^IRX (percent) / 100 / 252."""
    shv = data["SHV"].close.pct_change(fill_method=None)
    irx = data["IRX"].close.reindex(data["SPY"].index).ffill()
    return shv.reindex(irx.index).fillna(irx.shift(1) / 100 / 252)


def synthetic(index: pd.DataFrame, k: int, cash: pd.Series, fee: float) -> pd.DataFrame:
    """A daily-reset k-times fund of `index` (open/high/low/close): k x the return, less (k-1) x financing and the fee."""
    previous = index.close.shift(1)
    close_return = k * index.close.pct_change() - (k - 1) * cash - fee / 252
    close = 100 * (1 + close_return.fillna(0.0)).cumprod()
    prior = close.shift(1)
    frame = pd.DataFrame({"close": close})
    for column in ("open", "high", "low"):
        frame[column] = prior * (1 + k * (index[column] / previous - 1))
    frame["open"] = frame.open.fillna(frame.close)
    frame["high"] = frame[["open", "high", "close"]].max(axis=1)
    frame["low"] = frame[["open", "low", "close"]].min(axis=1)
    return frame[["open", "high", "low", "close"]]


def splice(syn: pd.DataFrame, real: pd.DataFrame) -> pd.DataFrame:
    """`syn` up to the first real bar, then the real bars rescaled to the synthetic close of that day (no price jump)."""
    first = real.index[0]
    scaled = real * (syn.close.loc[first] / real.close.loc[first])
    return pd.concat([syn.loc[syn.index < first], scaled.loc[scaled.index >= first]])


def fund(name: str, data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Daily OHLC of a leveraged fund: synthetic before its first real bar, real after."""
    base, k = FUNDS[name]
    cash = cash_returns(data)
    return splice(synthetic(data[base], k, cash.reindex(data[base].index).fillna(0.0), FEE[k]), data[name])


def track() -> None:
    """Print, per real fund and year 2011-2015, the log-return gap of the synthetic fund minus the real one."""
    data = load()
    cash = cash_returns(data)
    for name, (base, k) in FUNDS.items():
        syn = synthetic(data[base], k, cash.reindex(data[base].index).fillna(0.0), FEE[k]).close
        real = data[name].close
        both = pd.concat([np.log(syn).diff(), np.log(real).diff()], axis=1, keys=["syn", "real"]).dropna()
        gap = (both.syn - both.real).groupby(both.index.year).sum()
        print(name, {int(y): round(float(v), 4) for y, v in gap.loc[2011:2015].items()})


def check() -> None:
    """Assert the synthetic funds, the splice and the replay on hand-made series."""
    idx = pd.bdate_range("2020-01-01", periods=10)
    index = pd.DataFrame({"open": 100.0, "high": 102.0, "low": 98.0, "close": 100.0}, index=idx)
    index["close"] = [100, 101, 99, 100, 102, 101, 103, 102, 104, 105.0]
    no_cash = pd.Series(0.0, index=idx)
    r = index.close.pct_change()
    # k=1, no cash, no fee: the index itself
    one = synthetic(index, 1, no_cash, 0.0)
    assert np.allclose(one.close.pct_change().iloc[1:], r.iloc[1:])
    # k=2: twice the index return, less one times the financing
    cash = pd.Series(0.0001, index=idx)
    two = synthetic(index, 2, cash, 0.0)
    assert np.isclose(two.close.pct_change().iloc[1], 2 * r.iloc[1] - 0.0001)
    # splice: from the day after the first real bar, the fund's own returns; no jump on the real day
    real = pd.DataFrame({"open": 50.0, "high": 52.0, "low": 48.0, "close": [50, 51, 55, 54, 56.0]}, index=idx[5:])
    both = splice(two, real)
    assert np.isclose(both.close.loc[idx[5]], two.close.loc[idx[5]])
    assert np.isclose(both.close.pct_change().loc[idx[6]], real.close.pct_change().loc[idx[6]])
    assert np.allclose(both.close.iloc[:5], two.close.iloc[:5])
    print("self-check OK")


def main() -> None:
    """Entry point: `check`, `track`, `select` or `confirm` (see the module docstring)."""
    mode = sys.argv[1] if len(sys.argv) > 1 else "check"
    if mode == "check":
        return check()
    if mode == "track":
        return track()
    sys.exit(f"unknown mode {mode!r}")


if __name__ == "__main__":
    main()
