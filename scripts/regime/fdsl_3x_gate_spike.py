"""Spike: does a 3x tier gated on ADX strength + direction beat the shipped 3x-off fallout_defensive_swing_leveraged?

Design: docs/superpowers/specs/2026-12-07-fdsl-3x-gate-design.md (rules and pass bar fixed before running).

Run:
  uv run python scripts/regime/fdsl_3x_gate_spike.py check    # self-checks on synthetic series (no network)
  uv run python scripts/regime/fdsl_3x_gate_spike.py track    # synthetic 2x/3x funds against the real ones, 2011-2015
  uv run python scripts/regime/fdsl_3x_gate_spike.py select   # 1999 -> 2015: 16 variants + reference, writes the pass guard
  uv run python scripts/regime/fdsl_3x_gate_spike.py window   # 2016 -> 2026, every variant (asked for after the selection NO)
  uv run python scripts/regime/fdsl_3x_gate_spike.py lessons  # round trips by tier, rebounds after stops, 3x stop width, both periods
  uv run python scripts/regime/fdsl_3x_gate_spike.py levers   # never park, 2x by volatility, decide at the close: 2016-2026 halves
  uv run python scripts/regime/fdsl_3x_gate_spike.py bear     # below-EMA tier-1 rule in bear rallies: variants and the index per state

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


def indicators(index: pd.DataFrame) -> pd.DataFrame:
    """Close above EMA100 (`up`), ADX(14), MACD(12,26,9) line, MACD above its signal, 20-day realised volatility (yearly)."""
    import pandas_ta_classic as ta

    close = index.close
    macd = ta.macd(close, fast=12, slow=26, signal=9)
    return pd.DataFrame(
        {
            "up": close > ta.ema(close, length=100),
            "adx": ta.adx(index.high, index.low, close, length=14)["ADX_14"],
            "macd": macd["MACD_12_26_9"],
            "macd_up": macd["MACD_12_26_9"] > macd["MACDs_12_26_9"],
            "vol": np.log(close).diff().rolling(20).std() * np.sqrt(252),
        }
    )


def tiers(index: pd.DataFrame, adx_x3: float, macd_gate: bool, rising: int, below: str = "macd", vol_x2: float | None = None) -> pd.Series:
    """Tier (0-3) held during each session, decided from bars through the session before (the rule of `signals.read_tier`).

    Tier 3 needs ADX > `adx_x3`, plus (gates) MACD above its signal and ADX above its value `rising` sessions ago
    (`rising` 0 = gate off). Below the EMA, `below` picks tier 1: "macd" (today: MACD above its signal), "zero" (and the
    MACD line above zero), "off" (never) or "always" (never park). `vol_x2` set: 2x when the
    realised volatility is under it, in place of ADX > 20. Indicators not ready read tier 0 (except with "always").
    """
    ind = indicators(index)
    up, adx, macd_up = ind.up, ind.adx, ind.macd_up
    lower = {"macd": macd_up, "zero": macd_up & (ind.macd > 0), "off": pd.Series(False, index=index.index)}.get(below)
    if below == "always":
        lower = pd.Series(True, index=index.index)
    three = up & (adx > adx_x3)
    if macd_gate:
        three &= macd_up
    if rising:
        three &= adx > adx.shift(rising)
    tier = pd.Series(0, index=index.index)
    tier[up | lower] = 1
    tier[up & ((ind.vol < vol_x2) if vol_x2 is not None else (adx > 20))] = 2
    tier[three] = 3
    return tier.shift(1).fillna(0).astype(int)


def with_atr(frame: pd.DataFrame) -> pd.DataFrame:
    """`frame` plus an `atr` column: Wilder ATR(14) through the session before."""
    import pandas_ta_classic as ta

    out = frame.copy()
    out["atr"] = ta.atr(frame.high, frame.low, frame.close, length=14, mamode="rma").shift(1)
    return out


def sleeve(
    tier: pd.Series,
    funds: dict[int, pd.DataFrame],
    cash: pd.Series,
    stop_atr: float | dict[int, float] = 1.5,
    log: list | None = None,
    at_close: bool = False,
) -> pd.Series:
    """Equity curve (start 1.0) of one sleeve on daily bars, the rules 3-7 of the strategy.

    A tier change switches at the open. The stop sits `stop_atr` x ATR under the entry fill: an open at or under it
    fills at the open, a low at or under it fills at the stop. After a stop, a buy limit at sale x 0.99 from the next
    session while the tier is unchanged. Parked (tier 0) earns the cash return; stopped earns nothing.
    `stop_atr` may be one width or one per fund tier; `log` collects ("buy", t, tier, price) and ("sell", t, tier, price, reason). `at_close`: switches fill at the
    previous session's close (the same information, traded at the close instead of the next open).
    """
    n = len(tier)
    t_arr = tier.to_numpy()
    open_, low, close, atr = ({k: f[col].to_numpy() for k, f in funds.items()} for col in ("open", "low", "close", "atr"))
    cash_r = cash.to_numpy()
    # switches and new entries fill here; stops and buy-backs keep the session's own open and low
    entry = {k: np.r_[o[:1], close[k][:-1]] for k, o in open_.items()} if at_close else open_
    width = stop_atr if isinstance(stop_atr, dict) else dict.fromkeys(funds, stop_atr)
    equity = np.empty(n)

    def note(*event) -> None:
        if log is not None:
            log.append(event)

    value, units, state, held, stop, sale = 1.0, 0.0, "cash", 0, 0.0, 0.0
    for t in range(n):
        want = t_arr[t]
        if state == "inv":
            if want != held:  # switch at the open
                value, units, state = units * entry[held][t] * (1 - COST), 0.0, "cash"
                note("sell", t, held, entry[held][t], "switch")
            else:
                fill = open_[held][t] if open_[held][t] <= stop else stop if low[held][t] <= stop else None
                if fill is None:
                    value = units * close[held][t]
                else:
                    value, units, state, sale = units * fill * (1 - COST), 0.0, "stopped", fill
                    note("sell", t, held, fill, "stop")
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
                units, state, stop = value * (1 - COST) / price, "inv", price - width[held] * atr[held][t]
                note("buy", t, held, price)
                if low[held][t] <= stop:
                    value, units, state, sale = units * stop * (1 - COST), 0.0, "stopped", stop
                    note("sell", t, held, stop, "stop")
                else:
                    value = units * close[held][t]
                equity[t] = value
                continue
        if want == 0 or np.isnan(atr[want][t]):
            value *= 1 + cash_r[t]
        else:
            held, price = want, entry[want][t]
            units, state, stop = value * (1 - COST) / price, "inv", price - width[want] * atr[want][t]
            note("buy", t, want, price)
            if low[want][t] <= stop:
                fill = min(open_[want][t], stop)  # an entry at the previous close can see the open gap under the stop
                value, units, state, sale = units * fill * (1 - COST), 0.0, "stopped", fill
                note("sell", t, want, fill, "stop")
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


def build_sleeves(data: dict[str, pd.DataFrame]) -> dict[str, tuple[pd.DataFrame, dict[int, pd.DataFrame]]]:
    """Per sleeve: the index bars and its fund bars by tier (1 = the index, 2 and 3 leveraged), each with its ATR."""
    sleeves = {}
    for name, (sym, two, three) in {"spy": ("SPY", "SSO", "UPRO"), "qqq": ("QQQ", "QLD", "TQQQ")}.items():
        base = data[sym]
        funds = {1: base, 2: fund(two, data), 3: fund(three, data)}
        sleeves[name] = (base, {k: with_atr(f.reindex(base.index).ffill()) for k, f in funds.items()})
    return sleeves


def evaluate(data: dict[str, pd.DataFrame], start: str, end: str, variants: list[tuple], stop3: float = 1.5, at_close: bool = False) -> tuple[dict, dict]:
    """Metrics of each variant (50/50 SPY and QQQ sleeves, each compounding alone) and of SPY buy-and-hold, over start..end.

    Tiers and ATR come from the whole history, then the window is cut, so every window starts with ready indicators.
    `stop3` is the stop width (ATRs) of the 3x funds; the others stay at 1.5. `at_close`: see `sleeve`.
    """
    cash = cash_returns(data)
    sleeves = build_sleeves(data)
    window = slice(start, end)
    rows = {}
    for variant in variants:
        curves, at_three = [], 0
        for base, funds in sleeves.values():
            tier = tiers(base, *variant).loc[window]
            at_three += int((tier == 3).sum())
            curves.append(sleeve(tier, {k: f.loc[window] for k, f in funds.items()}, cash.reindex(tier.index).fillna(0.0), {1: 1.5, 2: 1.5, 3: stop3}, at_close=at_close))
        rows[variant] = {**metrics(sum(curves) / len(curves)), "tier3": at_three}
    spy = data["SPY"].close.loc[window]
    return rows, metrics(spy)


GRID = [(x3, macd, rising) for x3 in (25, 30, 35, 40) for macd in (False, True) for rising in (0, 5)]


def table(data: dict[str, pd.DataFrame], period: tuple[str, str]) -> list[tuple[float, tuple]]:
    """Print the 16 variants, the reference and SPY over `period` against the bar; return the passing (return, variant)."""
    rows, spy = evaluate(data, period[0], period[1], [REFERENCE, *GRID])
    ref = rows[REFERENCE]
    print(f"{period[0]} -> {period[1]}   bar: return > {ref['ret']:+.1%} (reference) and drop no deeper than {spy['dd']:.1%} (SPY)")
    print(f"{'adx_x3':>7} {'macd':>5} {'rise':>4} {'return':>9} {'drop':>7} {'sharpe':>6} {'tier3':>6}  pass")
    passing = []
    for variant, row in rows.items():
        ok = variant != REFERENCE and row["ret"] > ref["ret"] and row["dd"] >= spy["dd"]
        passing += [(row["ret"], variant)] if ok else []
        label = "reference (3x off)" if variant == REFERENCE else f"{variant[0]:>7} {variant[1]!s:>5} {variant[2]:>4}"
        print(f"{label:>18} {row['ret']:>+9.1%} {row['dd']:>7.1%} {row['sharpe']:>6.2f} {row['tier3']:>6}  {'PASS' if ok else ''}")
    print(f"{'SPY buy-and-hold':>18} {spy['ret']:>+9.1%} {spy['dd']:>7.1%} {spy['sharpe']:>6.2f}")
    return passing


def select() -> None:
    """Selection period: print the table; write the pass guard with the winner or say NO."""
    passing = table(load(), SELECT)
    if not passing:
        print("NO: no variant passes the bar; the 3x tier stays off")
        return
    winner = max(passing)[1]
    SELECT_PASS.write_text(",".join(str(x) for x in winner) + "\n")
    print(f"winner {winner} -> {SELECT_PASS}")


def window() -> None:
    """The same table on the 2016-2026 period (the user asked for it after the selection NO; not a clean holdout any more)."""
    passing = table(load(), CONFIRM)
    print("passing:", [v for _, v in sorted(passing, reverse=True)] or "none")


def avg(values: list[float]) -> float:
    """Mean, NaN when empty."""
    return float(np.mean(values)) if values else float("nan")


def lessons() -> None:
    """Why 3x helps or hurts: round trips by tier, rebounds after stops, and the 3x stop width, on both periods."""
    data = load()
    cash = cash_returns(data)
    sleeves = build_sleeves(data)
    for period in (SELECT, CONFIRM):
        print(f"\n=== {period[0]} -> {period[1]} ===")
        for variant in [(30, False, 0), (40, False, 0)]:
            print(f"-- 3x on, adx_x3 {variant[0]}: round trips by fund tier (gross, before costs)")
            print(f"{'tier':>5} {'trips':>6} {'avg':>8} {'stopped':>8} {'avg stop':>9} {'avg switch':>11} {'10d after stop up':>18} {'10d after stop avg':>19}")
            events = {2: [], 3: []}
            for base, funds in sleeves.values():
                tier = tiers(base, *variant).loc[period[0] : period[1]]
                window_funds = {k: f.loc[period[0] : period[1]] for k, f in funds.items()}
                log: list = []
                sleeve(tier, window_funds, cash.reindex(tier.index).fillna(0.0), log=log)
                buys: dict[int, float] = {}
                for event in log:
                    kind, t, fund_tier, price = event[:4]
                    if kind == "buy":
                        buys[fund_tier] = price
                        continue
                    closes = window_funds[fund_tier].close.to_numpy()
                    after = closes[min(t + 10, len(closes) - 1)] / price - 1
                    events.setdefault(fund_tier, []).append((price / buys[fund_tier] - 1, event[4], after))
            for fund_tier in (2, 3):
                trips = events[fund_tier]
                stops = [r for r, why, _ in trips if why == "stop"]
                switches = [r for r, why, _ in trips if why == "switch"]
                after = [a for _, why, a in trips if why == "stop"]
                print(
                    f"{fund_tier:>5} {len(trips):>6} {avg([r for r, _, _ in trips]):>+8.2%} {len(stops):>8} {avg(stops):>+9.2%} "
                    f"{avg(switches):>+11.2%} {np.mean([a > 0 for a in after]) if after else float('nan'):>18.0%} {avg(after):>+19.2%}"
                )
        print("-- stop width of the 3x funds (ATRs; 2x stays 1.5), adx_x3 30 and 40, no gates: return / drop")
        for x3 in (30, 40):
            cells = []
            for width in (1.5, 2.25, 3.0, 4.5, 1000.0):
                rows, spy = evaluate(data, period[0], period[1], [(x3, False, 0)], stop3=width)
                row = rows[(x3, False, 0)]
                cells.append(f"{'none' if width == 1000 else width:>5}: {row['ret']:+.0%} / {row['dd']:.0%}")
            print(f"  adx_x3 {x3}:  " + "   ".join(cells))
        rows, spy = evaluate(data, period[0], period[1], [REFERENCE])
        print(f"  reference (3x off): {rows[REFERENCE]['ret']:+.0%} / {rows[REFERENCE]['dd']:.0%}; SPY {spy['ret']:+.0%} / {spy['dd']:.0%}")


def bear() -> None:
    """Below-EMA rule: today's MACD rule against always-cash and MACD-above-zero, then the index in bear rallies.

    Bar (fixed before running): beat today's rule on return with a worst drop no deeper, on both periods.
    Diagnostic returns are open-to-open (the strategy trades at the open), state read at the previous close.
    """
    data = load()
    rules = {"macd": "A today (MACD up)", "zero": "C MACD up and > 0", "off": "B always cash"}
    results = {}
    for period in (SELECT, CONFIRM):
        rows, spy = evaluate(data, period[0], period[1], [(101, False, 0, rule) for rule in rules])
        results[period] = {variant[3]: row for variant, row in rows.items()}
        print(f"\n=== {period[0]} -> {period[1]}  (3x off; SPY {spy['ret']:+.1%} / {spy['dd']:.1%}) ===")
        for rule, label in rules.items():
            row = results[period][rule]
            print(f"  {label:20} {row['ret']:>+9.1%} {row['dd']:>7.1%} {row['sharpe']:>6.2f}")
    for rule in ("zero", "off"):
        ok = all(results[p][rule]["ret"] > results[p]["macd"]["ret"] and results[p][rule]["dd"] >= results[p]["macd"]["dd"] for p in (SELECT, CONFIRM))
        print(f"{rules[rule]}: {'PASS' if ok else 'NO'} (beats today on return with no deeper drop, both periods)")
    print("\nIndex in each state (open-to-open, state at the previous close): sessions, mean/day, up days, annualised")
    years: dict[str, pd.DataFrame] = {}
    for sym in ("SPY", "QQQ"):
        base = data[sym]
        state = indicators(base).shift(1)
        move = base.open.shift(-1) / base.open - 1
        above, below, rally = state.up.eq(True), state.up.eq(False), state.macd_up.eq(True)
        masks = {"above EMA": above, "below, MACD up (rally)": below & rally, "below, MACD down": below & state.macd_up.eq(False)}
        for period in (SELECT, CONFIRM):
            print(f"  {sym} {period[0][:4]}-{period[1][:4]}")
            for label, mask in masks.items():
                r = move[mask].loc[period[0] : period[1]].dropna()
                yearly = (1 + r).prod() ** (252 / len(r)) - 1
                print(f"    {label:24} {len(r):>5} {r.mean():>+8.3%} {(r > 0).mean():>6.0%} {yearly:>+8.1%}")
        frame = pd.DataFrame({k: move.where(m) for k, m in masks.items() if k != "above EMA"}).loc[SELECT[0] : CONFIRM[1]]
        years[sym] = frame.groupby(frame.index.year).agg(lambda col: (1 + col.dropna()).prod() - 1)
        counts = frame.notna().groupby(frame.index.year).sum()
        years[sym] = years[sym].where(counts.sum(axis=1) >= 40)
    print("\nPer year, years with 40+ sessions below the EMA: index return compounded over rally / MACD-down sessions")
    both = pd.concat(years, axis=1).dropna(how="all")
    for year, row in both.iterrows():
        cells = "   ".join(f"{sym} {row[(sym, 'below, MACD up (rally)')]:>+7.1%} / {row[(sym, 'below, MACD down')]:>+7.1%}" for sym in years)
        print(f"  {year}  {cells}")


HALVES = (("2016-01-04", "2020-12-31"), ("2021-01-04", "2026-12-04"))


def levers() -> None:
    """Levers 1-3 on 2016-2026 (never park, 2x by realised volatility, decide at the close) and their combinations.

    Bar (fixed before running): beat today's rule on return with a worst drop no deeper, in both halves of 2016-2026.
    The full window and 2000-2015 are printed for information only.
    """
    data = load()
    cases = {"A today": ("macd", None, False), "1 never park": ("always", None, False), "3 at the close": ("macd", None, True)}
    for vol in (0.12, 0.15, 0.18, 0.20, 0.25):
        cases[f"2 vol < {vol:.0%}"] = ("macd", vol, False)
        cases[f"1+2 vol < {vol:.0%}"] = ("always", vol, False)
        cases[f"2+3 vol < {vol:.0%}"] = ("macd", vol, True)
        cases[f"1+2+3 vol < {vol:.0%}"] = ("always", vol, True)
    cases["1+3"] = ("always", None, True)
    periods = [*HALVES, CONFIRM, SELECT]
    out: dict[str, list[dict]] = {}
    for label, (below, vol, at_close) in cases.items():
        key = (101, False, 0, below, vol)
        out[label] = [evaluate(data, p[0], p[1], [key], at_close=at_close)[0][key] for p in periods]
    spy = [evaluate(data, p[0], p[1], [REFERENCE])[1] for p in periods]
    head = "".join(f"{p[0][:4]}-{p[1][2:4]} ret / drop   " for p in periods)
    print(f"{'':22} {head} pass")
    today = out["A today"]
    for label, rows in out.items():
        ok = label != "A today" and all(rows[i]["ret"] > today[i]["ret"] and rows[i]["dd"] >= today[i]["dd"] for i in (0, 1))
        cells = "".join(f"{r['ret']:>+7.0%} / {r['dd']:>5.0%}   " for r in rows)
        print(f"{label:22} {cells} {'PASS' if ok else ''}")
    print(f"{'SPY buy-and-hold':22} " + "".join(f"{r['ret']:>+7.0%} / {r['dd']:>5.0%}   " for r in spy))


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
    # a wider stop for one tier is not touched where the default one is; the log lists the buys and the sells
    assert np.isclose(sleeve(ones, {1: touch}, nocash, {1: 3.0}).iloc[3], (1 - c) * 0.98)
    events: list = []
    sleeve(ones, {1: touch}, nocash, log=events)
    assert events == [("buy", 0, 1, 100.0), ("sell", 3, 1, 97.0, "stop")]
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
    # below the EMA: "off" never holds the index, "zero" holds it in fewer rallies than today's rule
    bears = np.r_[rng.normal(0.002, 0.012, 200), rng.normal(-0.004, 0.02, 150), rng.normal(0.0, 0.03, 150)]
    path = 100 * np.cumprod(1 + bears)
    bear_index = pd.DataFrame({"open": path, "high": path * 1.005, "low": path * 0.995, "close": path}, index=pd.bdate_range("2018-01-01", periods=500))
    held = {rule: tiers(bear_index, 101, False, 0, rule) >= 1 for rule in ("macd", "zero", "off")}
    assert (held["off"] <= held["zero"]).all() and (held["zero"] <= held["macd"]).all()
    assert held["off"].sum() < held["zero"].sum() < held["macd"].sum()
    # lever 1: "always" holds at least the index once the indicators are ready
    assert (tiers(bear_index, 101, False, 0, "always").iloc[150:] >= 1).all()
    # lever 2: a volatility cap above any realised volatility gives 2x on every up session, a zero cap never
    up_sessions = int(indicators(bear_index).up.shift(1).eq(True).sum())
    assert int((tiers(bear_index, 101, False, 0, "macd", 10.0) == 2).sum()) == up_sessions
    assert int((tiers(bear_index, 101, False, 0, "macd", 0.0) == 2).sum()) == 0
    # lever 3: at the close, a switch fills at the previous session's close (the first session at its open)
    late = bars([100, 100, 100, 100, 100, 100, 100, 100], [99] * 8, [90, 100, 100, 100, 100, 100, 100, 100])
    step = pd.Series([0, 1, 1, 1, 1, 1, 1, 1], index=sessions)
    assert np.isclose(sleeve(step, {1: late}, nocash, at_close=True).iloc[1], (1 - c) / 90 * 100)
    assert np.isclose(sleeve(step, {1: late}, nocash).iloc[1], (1 - c) / 100 * 100)
    assert np.isclose(sleeve(ones, {1: gap}, nocash, at_close=True).iloc[3], (1 - c) ** 2 * 0.95)  # a gap still fills at the open
    drop = bars([100, 95, 95, 95, 95, 95, 95, 95], [99, 94, 94, 94, 94, 94, 94, 94], [100, 95, 95, 95, 95, 95, 95, 95])
    assert np.isclose(sleeve(step, {1: drop}, nocash, at_close=True).iloc[1], (1 - c) ** 2 * 0.95)  # entry at 100, gap under 97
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
    if mode == "window":
        return window()
    if mode == "lessons":
        return lessons()
    if mode == "bear":
        return bear()
    if mode == "levers":
        return levers()
    sys.exit(f"unknown mode {mode!r}")


if __name__ == "__main__":
    main()
