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
DATA, SELECT_PASS = CACHE / "fdsl_3x_gate_yahoo.parquet", CACHE / "fdsl_3x_gate_select.pass"
SELECT, CONFIRM = ("2000-01-03", "2015-12-31"), ("2016-01-04", "2026-12-04")
REFERENCE = (101, False, 0)  # the shipped setup: 3x off

FUNDS = {"SSO": ("SPY", 2), "UPRO": ("SPY", 3), "QLD": ("QQQ", 2), "TQQQ": ("QQQ", 3)}
COST = 0.0005  # per side, on the traded value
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


def tiers(index: pd.DataFrame, adx_x3: float, macd_gate: bool, rising: int) -> pd.Series:
    """Tier (0-3) held during each session, decided from bars through the session before (the rule of `signals.read_tier`).

    Tier 3 needs ADX > `adx_x3`, plus (gates) MACD above its signal and ADX above its value `rising` sessions ago
    (`rising` 0 = gate off). Indicators not ready read tier 0.
    """
    import pandas_ta_classic as ta

    close = index.close
    ema = ta.ema(close, length=100)
    adx = ta.adx(index.high, index.low, close, length=14)["ADX_14"]
    macd = ta.macd(close, fast=12, slow=26, signal=9)
    up = close > ema
    macd_up = macd["MACD_12_26_9"] > macd["MACDs_12_26_9"]
    three = up & (adx > adx_x3)
    if macd_gate:
        three &= macd_up
    if rising:
        three &= adx > adx.shift(rising)
    tier = pd.Series(0, index=index.index)
    tier[up | macd_up] = 1
    tier[up & (adx > 20)] = 2
    tier[three] = 3
    return tier.shift(1).fillna(0).astype(int)


def with_atr(frame: pd.DataFrame) -> pd.DataFrame:
    """`frame` plus an `atr` column: Wilder ATR(14) through the session before."""
    import pandas_ta_classic as ta

    out = frame.copy()
    out["atr"] = ta.atr(frame.high, frame.low, frame.close, length=14, mamode="rma").shift(1)
    return out


def sleeve(tier: pd.Series, funds: dict[int, pd.DataFrame], cash: pd.Series, stop_atr: float = 1.5) -> pd.Series:
    """Equity curve (start 1.0) of one sleeve on daily bars, the rules 3-7 of the strategy.

    A tier change switches at the open. The stop sits `stop_atr` x ATR under the entry fill: an open at or under it
    fills at the open, a low at or under it fills at the stop. After a stop, a buy limit at sale x 0.99 from the next
    session while the tier is unchanged. Parked (tier 0) earns the cash return; stopped earns nothing.
    """
    n = len(tier)
    t_arr = tier.to_numpy()
    open_, low, close, atr = ({k: f[col].to_numpy() for k, f in funds.items()} for col in ("open", "low", "close", "atr"))
    cash_r = cash.to_numpy()
    equity = np.empty(n)
    value, units, state, held, stop, sale = 1.0, 0.0, "cash", 0, 0.0, 0.0
    for t in range(n):
        want = t_arr[t]
        if state == "inv":
            if want != held:  # switch at the open
                value, units, state = units * open_[held][t] * (1 - COST), 0.0, "cash"
            else:
                fill = open_[held][t] if open_[held][t] <= stop else stop if low[held][t] <= stop else None
                if fill is None:
                    value = units * close[held][t]
                else:
                    value, units, state, sale = units * fill * (1 - COST), 0.0, "stopped", fill
                equity[t] = value
                continue
        if state == "stopped":
            if want != held:  # a new tier cancels the buy-back
                state = "cash"
            else:
                limit = sale * 0.99
                if low[held][t] > limit:
                    equity[t] = value
                    continue
                price = min(open_[held][t], limit)
                units, state, stop = value * (1 - COST) / price, "inv", price - stop_atr * atr[held][t]
                if low[held][t] <= stop:
                    value, units, state, sale = units * stop * (1 - COST), 0.0, "stopped", stop
                else:
                    value = units * close[held][t]
                equity[t] = value
                continue
        if want == 0 or np.isnan(atr[want][t]):
            value *= 1 + cash_r[t]
        else:
            held, price = want, open_[want][t]
            units, state, stop = value * (1 - COST) / price, "inv", price - stop_atr * atr[want][t]
            if low[want][t] <= stop:
                value, units, state, sale = units * stop * (1 - COST), 0.0, "stopped", stop
            else:
                value = units * close[want][t]
        equity[t] = value
    return pd.Series(equity, index=tier.index)


def metrics(equity: pd.Series) -> dict[str, float]:
    """Total return, worst drop and Sharpe (daily returns, no risk-free rate) of an equity curve."""
    daily = equity.pct_change().dropna()
    return {
        "ret": float(equity.iloc[-1] / equity.iloc[0] - 1),
        "dd": float((equity / equity.cummax() - 1).min()),
        "sharpe": float(daily.mean() / daily.std() * np.sqrt(252)),
    }


def evaluate(data: dict[str, pd.DataFrame], start: str, end: str, variants: list[tuple[float, bool, int]]) -> tuple[dict, dict]:
    """Metrics of each variant (50/50 SPY and QQQ sleeves, each compounding alone) and of SPY buy-and-hold, over start..end.

    Tiers and ATR come from the whole history, then the window is cut, so every window starts with ready indicators.
    """
    cash = cash_returns(data)
    sleeves = {}
    for name, (sym, two, three) in {"spy": ("SPY", "SSO", "UPRO"), "qqq": ("QQQ", "QLD", "TQQQ")}.items():
        base = data[sym]
        funds = {1: base, 2: fund(two, data), 3: fund(three, data)}
        sleeves[name] = (base, {k: with_atr(f.reindex(base.index).ffill()) for k, f in funds.items()})
    window = slice(start, end)
    rows = {}
    for variant in variants:
        curves, at_three = [], 0
        for base, funds in sleeves.values():
            tier = tiers(base, *variant).loc[window]
            at_three += int((tier == 3).sum())
            curves.append(sleeve(tier, {k: f.loc[window] for k, f in funds.items()}, cash.reindex(tier.index).fillna(0.0)))
        rows[variant] = {**metrics(sum(curves) / len(curves)), "tier3": at_three}
    spy = data["SPY"].close.loc[window]
    return rows, metrics(spy)


def select() -> None:
    """Selection period: print the 16 variants, the reference and SPY; write the pass guard with the winner or say NO."""
    data = load()
    grid = [(x3, macd, rising) for x3 in (25, 30, 35, 40) for macd in (False, True) for rising in (0, 5)]
    rows, spy = evaluate(data, SELECT[0], SELECT[1], [REFERENCE, *grid])
    ref = rows[REFERENCE]
    print(f"{SELECT[0]} -> {SELECT[1]}   bar: return > {ref['ret']:+.1%} (reference) and drop no deeper than {spy['dd']:.1%} (SPY)")
    print(f"{'adx_x3':>7} {'macd':>5} {'rise':>4} {'return':>9} {'drop':>7} {'sharpe':>6} {'tier3':>6}  pass")
    passing = []
    for variant, row in rows.items():
        ok = variant != REFERENCE and row["ret"] > ref["ret"] and row["dd"] >= spy["dd"]
        passing += [(row["ret"], variant)] if ok else []
        label = "reference (3x off)" if variant == REFERENCE else f"{variant[0]:>7} {variant[1]!s:>5} {variant[2]:>4}"
        print(f"{label:>18} {row['ret']:>+9.1%} {row['dd']:>7.1%} {row['sharpe']:>6.2f} {row['tier3']:>6}  {'PASS' if ok else ''}")
    print(f"{'SPY buy-and-hold':>18} {spy['ret']:>+9.1%} {spy['dd']:>7.1%} {spy['sharpe']:>6.2f}")
    if not passing:
        print("NO: no variant passes the bar; the 3x tier stays off")
        return
    winner = max(passing)[1]
    SELECT_PASS.write_text(",".join(str(x) for x in winner) + "\n")
    print(f"winner {winner} -> {SELECT_PASS}")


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
    # replay: a stop gapped through fills at the open; one only touched fills at the stop; the buy-back fills at its limit
    c = COST
    sessions = pd.bdate_range("2020-01-01", periods=8)

    def bars(open_, low, close):
        return pd.DataFrame({"open": open_, "high": 101.0, "low": low, "close": close, "atr": 2.0}, index=sessions)

    ones = pd.Series(1, index=sessions)
    nocash = pd.Series(0.0, index=sessions)
    gap = bars([100, 100, 100, 95, 98, 95, 98, 98], [99, 99, 99, 94, 96, 93, 97, 97], [100, 100, 100, 95, 98, 96, 98, 98])
    eq = sleeve(ones, {1: gap}, nocash)  # bought at 100, stop 97
    assert np.isclose(eq.iloc[3], (1 - c) ** 2 * 0.95)  # gap: sold at the open 95
    assert np.isclose(eq.iloc[4], eq.iloc[3])  # limit 95 x 0.99 = 94.05 not reached
    assert np.isclose(eq.iloc[5], eq.iloc[3] * (1 - c) / 94.05 * 96)  # bought back at the limit 94.05, stop 91.05 not touched
    touch = bars([100, 100, 100, 99, 98, 98, 98, 98], [99, 99, 99, 96, 97, 97, 97, 97], [100, 100, 100, 98, 98, 98, 98, 98])
    assert np.isclose(sleeve(ones, {1: touch}, nocash).iloc[3], (1 - c) ** 2 * 0.97)  # touch: sold at the stop 97
    # look-ahead: the last bar changes nothing in the last tier; and a gate can only remove tier-3 sessions
    rng = np.random.default_rng(1)
    walk = 100 * np.cumprod(1 + rng.normal(0.0008, 0.01, 400))
    days = pd.bdate_range("2018-01-01", periods=400)
    long_index = pd.DataFrame({"open": walk, "high": walk * 1.005, "low": walk * 0.995, "close": walk}, index=days)
    base = tiers(long_index, 25, False, 0)
    moved = long_index.copy()
    moved.iloc[-1] = moved.iloc[-1] * 0.5
    assert tiers(moved, 25, False, 0).iloc[-1] == base.iloc[-1]
    gated = tiers(long_index, 25, True, 5)
    assert ((gated == 3) <= (base == 3)).all() and (base == 3).sum() > (gated == 3).sum() > 0
    assert (tiers(long_index.iloc[:40], 25, True, 5) < 3).all()  # indicators not ready: no exception, no tier 3
    print("self-check OK")


def main() -> None:
    """Entry point: `check`, `track`, `select` or `confirm` (see the module docstring)."""
    mode = sys.argv[1] if len(sys.argv) > 1 else "check"
    if mode == "check":
        return check()
    if mode == "track":
        return track()
    if mode == "select":
        return select()
    sys.exit(f"unknown mode {mode!r}")


if __name__ == "__main__":
    main()
