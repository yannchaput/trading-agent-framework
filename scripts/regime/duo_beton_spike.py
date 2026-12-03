"""Spike: YBrain's "Duo Béton" solo, 50% ETF dual momentum + 50% crash-managed 12-1 stock momentum.

Design (rules fixed before running): docs/superpowers/specs/2026-12-02-duo-beton-spike-design.md

Run:
  uv run python scripts/regime/duo_beton_spike.py check   # self-checks on synthetic series (no network)
  uv run python scripts/regime/duo_beton_spike.py run     # downloads once into cache/duo_beton/, prints every table
  uv run python scripts/regime/duo_beton_spike.py switch  # step two: cross_momentum, the Duo while in_market_fall is ON
                                                          # (docs/superpowers/specs/2026-12-03-duo-beton-cm-switch-spike-design.md)

A target decided at the close of a rebalance session is traded at the close of the next session; holdings drift
between rebalances. Weights always sum to 1, the rest in SHY.
"""

import json
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
CACHE = REPO / "cache" / "duo_beton"
STRESS = REPO / "cache" / "stress_2005"  # point-in-time lists from 2003-10 and their Yahoo bars
LIST_A = REPO / "data" / "universe" / "us_stock_universe_history.json"
SECTORS = REPO / "cache" / "sectors.json"

# Rules (design doc, fixed before running)
ETFS = ["SPY", "QQQ", "IWM", "XLK", "XLF", "XLE", "XLV", "XLI", "XLP", "XLU", "GLD", "TLT", "DBC", "SHY"]
CASH = "SHY"
A_TOP, A_SPANS, VOL_N = 4, (63, 126, 252), 60
B_TOP, B_TRANCHES, SKIP, LOOK, SMA_N, MIN_BARS = 15, 3, 21, 252, 200, 253
TARGET_VOL, BRAKE_N = 0.15, 126
COST, STRESS_COST = 0.0010, 0.0025
SUPERSTARS = ["NVDA", "NFLX", "AVGO", "TSLA", "AAPL", "BKNG", "LRCX", "AMZN", "KLAC", "MA"]
PER_SECTOR, A_SIZE, B_SIZE = 17, 185, 500
OFFSETS = (0, 5, 10, 15)
END = date(2026, 11, 19)
WINDOWS = {"a": (date(2006, 1, 3), date(2026, 6, 30)), "a_ext": (date(2006, 1, 3), END), "b": (date(2017, 1, 3), END), "b_long": (date(2006, 1, 3), END)}
SUBPERIODS = {"2006-15": (date(2006, 1, 1), date(2015, 12, 31)), "2016-21": (date(2016, 1, 1), date(2021, 12, 31)), "2022-26": (date(2022, 1, 1), END)}
CRASHES = {
    "2008": (date(2007, 10, 9), date(2009, 3, 9)),
    "2011": (date(2011, 4, 29), date(2011, 10, 3)),
    "2018": (date(2018, 9, 20), date(2018, 12, 24)),
    "2020": (date(2020, 2, 19), date(2020, 3, 23)),
    "2022": (date(2022, 1, 1), date(2022, 12, 31)),
    "2025": (date(2025, 2, 19), date(2025, 4, 8)),
}


# ---------- rules ----------


def rebalance_days(days: list[date], offset: int) -> list[date]:
    """First session of each month, moved `offset` sessions later (never past the month's last session)."""
    months: dict[tuple[int, int], list[date]] = {}
    for d in days:
        months.setdefault((d.year, d.month), []).append(d)
    return [s[min(offset, len(s) - 1)] for s in months.values()]


def engine_a(close: pd.DataFrame, when: list[date]) -> dict[date, pd.Series]:
    """Dual momentum: top 4 ETFs by mean 3/6/12-month excess over SHY, inverse-vol weights, a slot <= 0 goes to SHY."""
    px = close[ETFS]
    score = sum((px / px.shift(n) - 1).sub(px[CASH] / px[CASH].shift(n) - 1, axis=0) for n in A_SPANS) / len(A_SPANS)
    vol = px.pct_change(fill_method=None).rolling(VOL_N).std()
    out = {}
    for d in when:
        s = score.loc[d].drop(CASH).dropna()
        if len(s) < A_TOP:
            continue
        top = s.nlargest(A_TOP)
        iv = 1 / vol.loc[d, top.index]
        w = iv / iv.sum()
        t = pd.Series({CASH: w[top <= 0].sum()})
        out[d] = pd.concat([w[top > 0], t])
    return out


def stock_picks(close: pd.DataFrame, when: list[date], members) -> dict[date, pd.Series]:
    """Top 15 members above SMA200 by (12-1 month return) / annualised 60-session vol, equal weight; none -> SHY."""
    mom = close.shift(SKIP) / close.shift(LOOK) - 1
    vol = close.pct_change(fill_method=None).rolling(VOL_N).std() * np.sqrt(252)
    above = close > close.rolling(SMA_N).mean()
    enough = close.notna().cumsum() >= MIN_BARS
    score = (mom / vol).where(above & enough)
    out = {}
    for d in when:
        s = score.loc[d, score.columns.intersection(list(members(d)))].dropna()
        top = s.nlargest(B_TOP).index
        out[d] = pd.Series(1 / len(top), index=top) if len(top) else pd.Series({CASH: 1.0})
    return out


def tranches(picks: dict[date, pd.Series]) -> dict[date, pd.Series]:
    """Book = mean of the last 3 monthly picks (each tranche 1/3, held 3 months; fewer at the start)."""
    # shortcut: the whole book is reset to the tranche mean monthly, so tranches do not drift apart; fine for monthly
    keys, out = sorted(picks), {}
    for i, d in enumerate(keys):
        recent = [picks[k] for k in keys[max(0, i - B_TRANCHES + 1) : i + 1]]
        out[d] = pd.concat(recent, axis=1).fillna(0).sum(axis=1) / len(recent)
    return out


def braked(book: dict[date, pd.Series], rets: pd.DataFrame) -> dict[date, pd.Series]:
    """Crash brake: exposure min(1, 15% / realised vol of the unscaled book over the prior 126 sessions), rest SHY."""
    raw = simulate(book, rets, 0.0)
    out = {}
    for d, w in book.items():
        past = raw.loc[:d].iloc[-BRAKE_N:]
        realised = past.std() * np.sqrt(252) if len(past) >= 20 else 0.0
        k = min(1.0, TARGET_VOL / realised) if realised > 0 else 1.0
        out[d] = (w * k).add(pd.Series({CASH: 1 - k}), fill_value=0)
    return out


def blend(a: dict[date, pd.Series], b: dict[date, pd.Series]) -> dict[date, pd.Series]:
    """Duo: 50/50, reset at each rebalance both engines share."""
    return {d: (0.5 * a[d]).add(0.5 * b[d], fill_value=0) for d in sorted(set(a) & set(b))}


def simulate(targets: dict[date, pd.Series], rets: pd.DataFrame, cost: float) -> pd.Series:
    """Daily returns from the first trade: targets decided at close d trade at the next close, cost x |change| per side."""
    days = list(rets.index)
    pos = {d: i for i, d in enumerate(days)}
    col = {c: j for j, c in enumerate(rets.columns)}
    trade_at = {pos[d] + 1: t for d, t in targets.items() if pos[d] + 1 < len(days)}
    r = np.nan_to_num(rets.to_numpy())
    w, out, first = np.zeros(len(col)), [], min(trade_at)
    for i in range(first, len(days)):
        p = float(w @ r[i])
        w = w * (1 + r[i]) / (1 + p) if w.any() else w
        if i in trade_at:
            new = np.zeros(len(col))
            for c, v in trade_at[i].items():
                new[col[c]] += v
            p -= cost * np.abs(new - w).sum()
            w = new
        out.append(p)
    return pd.Series(out, index=days[first:])


# ---------- metrics ----------


def window(r: pd.Series, start: date, end: date) -> pd.Series:
    """The returns inside [start, end]."""
    return r[(r.index >= start) & (r.index <= end)]


def stats(r: pd.Series) -> dict[str, float]:
    """CAGR, Sharpe (no risk-free), max DD."""
    level = (1 + r).cumprod()
    years = (r.index[-1] - r.index[0]).days / 365.25
    return {"cagr": level.iloc[-1] ** (1 / years) - 1, "sharpe": r.mean() / r.std() * np.sqrt(252), "mdd": (level / level.cummax() - 1).min()}


def line(name: str, r: pd.Series) -> str:
    """One table row: CAGR / Sharpe / max DD, then sub-periods and crashes inside the series' span."""
    m = stats(r)
    cells = [f"{name:34s} {m['cagr']:+6.1%} {m['sharpe']:5.2f} {m['mdd']:+7.1%}"]
    for s, e in SUBPERIODS.values():
        w = window(r, s, e)
        cells.append(f"{stats(w)['cagr']:+6.1%}" if len(w) > 200 and w.index[0] <= s.replace(day=20) else f"{'':>6s}")
    for s, e in CRASHES.values():
        w = window(r, s, e)
        cells.append(f"{(1 + w).prod() - 1:+6.1%}" if len(w) and w.index[0] <= s + timedelta(days=7) else f"{'':>6s}")
    return " ".join(cells)


HEADER = f"{'row':34s} {'CAGR':>6s} {'Shrp':>5s} {'max DD':>7s} " + " ".join(f"{k:>6s}" for k in SUBPERIODS) + " " + " ".join(f"{'c' + k:>6s}" for k in CRASHES)


# ---------- data ----------


def yahoo_closes(symbols: list[str], name: str) -> pd.DataFrame:
    """Adjusted closes from 2004-01, downloaded once into cache/duo_beton/<name>.parquet."""
    path = CACHE / f"{name}.parquet"
    if not path.exists():
        import yfinance as yf

        raw = yf.download(symbols, start="2004-01-01", end="2026-11-28", progress=False, auto_adjust=True, threads=True)["Close"]
        CACHE.mkdir(parents=True, exist_ok=True)
        raw.to_parquet(path)
    df = pd.read_parquet(path)
    df.index = [d.date() for d in pd.to_datetime(df.index)]
    return df


def universe_a() -> list[str]:
    """Today's ~185 US large caps: per sector the 17 largest of the 2026-11 list's first 600, the 10 superstars forced in."""
    path = CACHE / "universe_a.json"
    if not path.exists():
        import yfinance as yf

        names, info = json.loads(LIST_A.read_text())["months"]["2026-11"][:600], {}
        for s in names:
            try:
                i = yf.Ticker(s).info
                info[s] = {"sector": i.get("sector"), "cap": i.get("marketCap") or 0, "country": i.get("country"), "type": i.get("quoteType")}
            except Exception as e:  # a failed lookup leaves the name out, logged
                print(f"info failed {s}: {e}")
        stocks = {s: v for s, v in info.items() if v["sector"] and v["country"] == "United States" and v["type"] == "EQUITY"}
        stocks = {s: v for s, v in stocks.items() if not (s.endswith("GOOG") and "GOOGL" in stocks)}  # one share class
        chosen: list[str] = []
        for sector in {v["sector"] for v in stocks.values()}:
            ranked = sorted((s for s, v in stocks.items() if v["sector"] == sector), key=lambda s: -stocks[s]["cap"])
            chosen += ranked[:PER_SECTOR]
        chosen = sorted(chosen, key=lambda s: -stocks[s]["cap"])[:A_SIZE]
        for star in SUPERSTARS:
            if star not in chosen:
                sector = stocks[star]["sector"]
                smallest = min((s for s in chosen if stocks[s]["sector"] == sector and s not in SUPERSTARS), key=lambda s: stocks[s]["cap"])
                chosen[chosen.index(smallest)] = star
        CACHE.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"chosen": sorted(chosen), "info": info}, indent=1))
    return json.loads(path.read_text())["chosen"]


def universe_b() -> tuple[dict[str, list[str]], pd.DataFrame]:
    """Monthly top 500 of the point-in-time lists (cache/stress_2005) and their adjusted closes."""
    months = {m: v[:B_SIZE] for m, v in json.loads((STRESS / "history.json").read_text())["months"].items()}
    path = CACHE / "b_closes.parquet"
    if not path.exists():
        cols = {}
        for s in sorted({s for v in months.values() for s in v}):
            f = STRESS / "bars" / f"{s}.parquet"
            if f.exists():
                cols[s] = pd.read_parquet(f, columns=["Adj Close"])["Adj Close"]
        pd.DataFrame(cols).to_parquet(path)
    df = pd.read_parquet(path)
    df.index = [d.date() for d in pd.to_datetime(df.index)]
    return months, df


# ---------- runs ----------


def strategy_rows(close: pd.DataFrame, members, offset: int = 0, cost: float = COST) -> dict[str, pd.Series]:
    """A, B, Duo daily returns on one price frame (ETFs + stocks), one rebalance offset, one cost."""
    rets = close.pct_change(fill_method=None)
    when = rebalance_days(list(close.index), offset)
    a = engine_a(close, when)
    b = braked(tranches(stock_picks(close.drop(columns=ETFS), when, members)), rets)
    return {"A": simulate(a, rets, cost), "B": simulate(b, rets, cost), "Duo": simulate(blend(a, b), rets, cost)}


def study(label: str, close: pd.DataFrame, members, windows: list[str]) -> dict[str, dict[str, pd.Series]]:
    """Every variant on one universe: base, ex-top10, 25 bps, offsets; prints one table per window."""

    def stars_out(d: date) -> list[str]:
        return [s for s in members(d) if s not in SUPERSTARS]

    variants = {"base": strategy_rows(close, members), "ex-top10": strategy_rows(close, stars_out), "25 bps": strategy_rows(close, members, cost=STRESS_COST)}
    variants["ex-top10 25 bps"] = strategy_rows(close, stars_out, cost=STRESS_COST)
    for off in OFFSETS[1:]:
        variants[f"offset {off}"] = strategy_rows(close, members, offset=off)
    spy = close["SPY"].pct_change(fill_method=None)
    for wname in windows:
        s, e = WINDOWS[wname]
        print(f"\n== {label}, window {wname}: {s} -> {e}\n{HEADER}")
        print(line("SPY buy-and-hold", window(spy, s, e)))
        for vname, rows in variants.items():
            for eng in ("A", "B", "Duo") if vname in ("base", "ex-top10") else ("Duo",):
                print(line(f"{eng} {vname}", window(rows[eng], s, e)))
    return variants


def calendar_years(r: pd.Series, name: str) -> None:
    """Calendar-year returns of one series."""
    y = (1 + r).groupby([d.year for d in r.index]).prod() - 1
    print(f"{name:20s} " + " ".join(f"{v:+.0%}" for v in y) + f"   ({sum(y > 0)}/{len(y)} positive, worst {y.min():+.1%} in {y.idxmin()})")


def load_b(etf: pd.DataFrame, days: list[date]):
    """Universe (b): ETF + point-in-time stock closes on `days`, and the month's members for a date."""
    months, b_bars = universe_b()
    close = pd.concat([etf, b_bars.drop(columns=[c for c in ETFS if c in b_bars])], axis=1).reindex(days)

    def members(d: date) -> list[str]:
        return months.get(f"{d.year}-{d.month:02d}", [])

    return close, members


def run() -> None:
    """Both universes, every table, then the pass bar on (b) 2017-01 -> 2026-11-19."""
    etf = yahoo_closes(ETFS, "etfs")
    days = [d for d in etf.index if d <= END]

    a_names = universe_a()
    close_a = pd.concat([etf, yahoo_closes(a_names, "universe_a")[a_names]], axis=1).loc[days]
    print(f"universe (a): {len(a_names)} names, superstars in: {all(s in a_names for s in SUPERSTARS)}")
    va = study("(a) today's 185 large caps", close_a, lambda d: a_names, ["a", "a_ext"])

    close_b, members_b = load_b(etf, days)
    print(f"\nuniverse (b): monthly top {B_SIZE} of cache/stress_2005 ({len(close_b.columns) - len(ETFS)} names with bars)")
    vb = study("(b) point-in-time top 500", close_b, members_b, ["b", "b_long"])

    print("\n== calendar years (Duo base)")
    calendar_years(window(va["base"]["Duo"], *WINDOWS["a"]), "(a) 2006-2026-06")
    calendar_years(window(vb["base"]["Duo"], *WINDOWS["b_long"]), "(b-long) 2006-2026")
    calendar_years(window(close_a["SPY"].pct_change(fill_method=None), *WINDOWS["b_long"]), "SPY 2006-2026")

    ra = stats(window(va["base"]["Duo"], *WINDOWS["a"]))
    print(
        f"\n== reproduction (a): CAGR {ra['cagr']:+.1%} vs +11.6% (+-2 pts), max DD {ra['mdd']:+.1%} vs -20.0% (+-5 pts): "
        + ("REPRODUCED" if abs(ra["cagr"] - 0.116) <= 0.02 and abs(ra["mdd"] + 0.20) <= 0.05 else "NOT reproduced")
    )

    w = WINDOWS["b"]
    base, spy = stats(window(vb["base"]["Duo"], *w)), stats(window(close_b["SPY"].pct_change(fill_method=None), *w))
    ex, fee = stats(window(vb["ex-top10"]["Duo"], *w)), stats(window(vb["25 bps"]["Duo"], *w))
    offs = [base["cagr"]] + [stats(window(vb[f"offset {o}"]["Duo"], *w))["cagr"] for o in OFFSETS[1:]]
    checks = [
        (f"1. Sharpe {base['sharpe']:.2f} >= SPY {spy['sharpe']:.2f}", base["sharpe"] >= spy["sharpe"]),
        (f"2. max DD {base['mdd']:+.1%} no deeper than -25%", base["mdd"] >= -0.25),
        (f"3. ex-top10 Sharpe {ex['sharpe']:.2f} >= 0.8 x {base['sharpe']:.2f}", ex["sharpe"] >= 0.8 * base["sharpe"]),
        (f"4. 25 bps CAGR loss {base['cagr'] - fee['cagr']:.1%} <= 2 pts", base["cagr"] - fee["cagr"] <= 0.02),
        ("5. offsets CAGR " + " ".join(f"{c:+.1%}" for c in offs) + " all > 0, range <= 3 pts", min(offs) > 0 and max(offs) - min(offs) <= 0.03),
    ]
    print(f"\n== pass bar, (b) {w[0]} -> {w[1]}, Duo 50/50, 10 bps")
    for text, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {text}")
    print("GO" if all(ok for _, ok in checks) else "NO")


# ---------- step two: cross_momentum, the Duo while the market-fall warning is ON ----------

CM_RUN = REPO / "logs" / "cross_momentum" / "backtesting" / "2026-11-21_211324_backtesting" / "equity.parquet"
SWITCH_WINDOW = (date(2017, 1, 3), date(2026, 10, 5))
FALL_HISTORY = 250  # sessions replayed by in_market_fall at each close (its docstring: 250 is safe)


def fall_flags(days: list[date]) -> pd.Series:
    """`in_market_fall` at each close, on the 250 sessions up to it (VIX/VIX3M/VIXY forward-filled up to 5 sessions)."""
    from trading_agent_framework.utils.helpers import in_market_fall

    v = yahoo_closes(["^VIX", "^VIX3M", "VIXY"], "vix").reindex(days).ffill(limit=5)
    vixy = v["VIXY"].where(v["VIXY"] > 0)
    out = {}
    for i, d in enumerate(days):
        lo = max(0, i - FALL_HISTORY + 1)
        vix, vix3m = v["^VIX"].iloc[lo : i + 1], v["^VIX3M"].iloc[lo : i + 1]
        if vix.isna().any() or vix3m.isna().any():
            continue
        out[d] = in_market_fall(vix.tolist(), vix3m.tolist(), vixy.iloc[lo : i + 1].tolist())
    return pd.Series(out)


def splice(cm: pd.Series, duo: pd.Series, fall: pd.Series, lag: int, cost: float) -> tuple[pd.Series, pd.Series]:
    """Daily returns and the in-Duo flag: decided at close d, traded at close d+1+lag, a switch costs 2 x cost."""
    held = fall.reindex(cm.index).shift(2 + lag).fillna(False).astype(bool)
    switched = held != held.shift(1).fillna(held.iloc[0])
    r = duo.reindex(cm.index).where(held, cm) - 2 * cost * switched.shift(-1).fillna(False).astype(float)
    return r, held


def switch() -> None:
    """cross_momentum solo, Duo solo, SPY and the switch on 2017-01-03 -> 2026-10-05, then the pass bar."""
    etf = yahoo_closes(ETFS, "etfs")
    days = [d for d in etf.index if d <= END]
    close_b, members_b = load_b(etf, days)
    duo = strategy_rows(close_b, members_b)["Duo"]
    eq = pd.read_parquet(CM_RUN)["portfolio_value"]
    eq.index = [t.date() for t in eq.index]
    s, e = SWITCH_WINDOW
    cm = window(eq.pct_change().dropna(), s, e)
    fall = fall_flags(days)
    spy = window(etf["SPY"].pct_change(fill_method=None), s, e)

    rows = {"SPY buy-and-hold": spy, "cross_momentum solo": cm, "Duo solo": window(duo, s, e)}
    held = {}
    for name, lag, cost in (("switch", 0, COST), ("switch +1 session", 1, COST), ("switch 25 bps", 0, STRESS_COST)):
        rows[name], held[name] = splice(cm, duo, fall, lag, cost)
    print(f"== cross_momentum, Duo while in_market_fall is ON: {cm.index[0]} -> {cm.index[-1]}\n{HEADER}")
    for name, r in rows.items():
        print(line(name, r))
    h = held["switch"]
    years = (h.index[-1] - h.index[0]).days / 365.25
    print(f"\nin the Duo {h.mean():.0%} of sessions, {int((h != h.shift(1)).iloc[1:].sum()) / years:.1f} switches a year")
    print("\n== calendar years")
    for name in ("SPY buy-and-hold", "cross_momentum solo", "Duo solo", "switch"):
        calendar_years(rows[name], name)

    m = {k: stats(v) for k, v in rows.items()}
    sw, cmm, sp = m["switch"], m["cross_momentum solo"], m["SPY buy-and-hold"]
    checks = [
        (f"1. Sharpe {sw['sharpe']:.2f} >= cross_momentum {cmm['sharpe']:.2f} and SPY {sp['sharpe']:.2f}", sw["sharpe"] >= max(cmm["sharpe"], sp["sharpe"])),
        (f"2. CAGR {sw['cagr']:+.1%} >= cross_momentum {cmm['cagr']:+.1%} - 1 pt", sw["cagr"] >= cmm["cagr"] - 0.01),
        (f"3. max DD {sw['mdd']:+.1%} shallower than cross_momentum {cmm['mdd']:+.1%}", sw["mdd"] > cmm["mdd"]),
    ]
    for name in ("switch +1 session", "switch 25 bps"):
        v = m[name]
        ok = v["sharpe"] >= max(cmm["sharpe"], sp["sharpe"]) and v["mdd"] > cmm["mdd"]
        checks.append((f"4. {name}: Sharpe {v['sharpe']:.2f}, max DD {v['mdd']:+.1%} still meet 1 and 3", ok))
    print("\n== pass bar")
    for text, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {text}")
    print("GO" if all(ok for _, ok in checks) else "NO")


# ---------- self-check ----------


def check() -> None:
    """Self-checks on synthetic series: rebalance days, drift and costs, tranches, brake, the A rule."""
    days = list(pd.bdate_range("2020-01-01", "2021-12-31").date)
    assert rebalance_days(days, 0)[:2] == [date(2020, 1, 1), date(2020, 2, 3)]
    assert rebalance_days(days, 5)[1] == date(2020, 2, 10)

    rets = pd.DataFrame({"X": 0.01, CASH: 0.0}, index=days)
    r = simulate({days[0]: pd.Series({"X": 1.0})}, rets, 0.001)
    assert r.index[0] == days[1] and abs(r.iloc[0] + 0.001) < 1e-12 and abs(r.iloc[1] - 0.01) < 1e-12  # trade next close, cost once
    half = simulate({days[0]: pd.Series({"X": 0.5, CASH: 0.5})}, rets, 0.0)
    assert abs(half.iloc[1] - 0.005) < 1e-12 and half.iloc[2] > 0.005  # the riser's weight drifts up

    p = {days[0]: pd.Series({"X": 1.0}), days[20]: pd.Series({"Y": 1.0}), days[40]: pd.Series({"Z": 1.0}), days[60]: pd.Series({"W": 1.0})}
    t = tranches(p)
    assert t[days[20]].to_dict() == {"X": 0.5, "Y": 0.5} and set(t[days[60]].index) == {"Y", "Z", "W"}

    noisy = pd.DataFrame({"X": np.tile([0.03, -0.03], len(days) // 2 + 1)[: len(days)], CASH: 0.0}, index=days)
    when = rebalance_days(days, 0)
    k = braked({d: pd.Series({"X": 1.0}) for d in when}, noisy)
    assert k[when[0]]["X"] == 1.0 and abs(k[when[-1]]["X"] - TARGET_VOL / (0.03 * np.sqrt(252) * np.sqrt(BRAKE_N / (BRAKE_N - 1)))) < 0.01

    n = len(days)
    trend = {e: np.linspace(100, 100 + 10 * (i - 6), n) for i, e in enumerate(ETFS)}  # later ETFs rise more, early ones fall
    close = pd.DataFrame(trend, index=days) * (1 + 0.001 * np.sin(np.arange(n)))[:, None]
    close[CASH] = np.linspace(100, 101, n)
    w = engine_a(close, [days[-1]])[days[-1]]
    assert abs(w.sum() - 1) < 1e-9 and set(w.index) <= {"GLD", "TLT", "DBC", "XLU", CASH} and w.get(CASH, 0) == 0
    d5 = days[:6]
    sw, held = splice(pd.Series(0.01, index=d5), pd.Series(-0.01, index=d5), pd.Series([False, True, True, True, True, True], index=d5), 0, 0.001)
    assert held.tolist() == [False, False, False, True, True, True]  # ON at close 1, traded close 2, Duo earns from 3
    assert abs(sw.iloc[2] - (0.01 - 0.002)) < 1e-12 and sw.iloc[3] == -0.01
    print("self-check OK")


def main() -> None:
    """Entry point: `check` or `run` (see the module docstring)."""
    mode = sys.argv[1] if len(sys.argv) > 1 else "check"
    if mode == "check":
        return check()
    if mode == "run":
        return run()
    if mode == "switch":
        return switch()
    sys.exit(f"unknown mode {mode!r}: check | run | switch")


if __name__ == "__main__":
    main()
