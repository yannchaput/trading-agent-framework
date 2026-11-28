"""Spike: vol-scaled core + RSI(2) dip-buy overlay on QQQ, always invested, no leverage.

Design (rules fixed before running): docs/superpowers/specs/2026-11-28-voltarget-dip-qqq-spike-design.md

Run:
  uv run python scripts/regime/voltarget_dip_spike.py check   # self-checks on synthetic series (no network)
  uv run python scripts/regime/voltarget_dip_spike.py dev     # 2006-01-03 -> last session; writes the pass guard
  uv run python scripts/regime/voltarget_dip_spike.py test    # 1999 -> 2005 held-out, once, only after a dev pass

The weight decided at the close of session t (from closes up to t) earns session t+1's close-to-close return.
"""

import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from trading_agent_framework.core.regime_scorecard import zigzag

REPO = Path(__file__).resolve().parents[2]
CACHE = REPO / "cache" / "regime"
DATA, DEV_PASS, TEST_DONE = CACHE / "voltarget_dip_yahoo.parquet", CACHE / "voltarget_dip_dev.pass", CACHE / "voltarget_dip_test.done"

# Rules (design doc, fixed before running)
TARGET_VOL, VOL_SESSIONS, BAND = 0.15, 20, 0.10
RSI_IN, RSI_OUT, DIP_MAX = 10.0, 70.0, 5
COST = 0.0005  # per side, on the traded share of the book
FALL, AFTER = 0.15, 63
WINDOWS = {"dev": (date(2006, 1, 3), None), "test": (None, date(2005, 12, 30))}


def load() -> pd.DataFrame:
    """Yahoo adjusted closes QQQ, SHV and ^IRX (percent), cached once so dev and test read the same data."""
    if not DATA.exists():
        import yfinance as yf

        raw = yf.download(["QQQ", "SHV", "^IRX"], start="1999-03-01", end="2026-11-29", progress=False, auto_adjust=True)["Close"]
        CACHE.mkdir(parents=True, exist_ok=True)
        raw.rename(columns={"^IRX": "IRX"}).to_parquet(DATA)
    df = pd.read_parquet(DATA).dropna(subset=["QQQ"])
    df.index = [d.date() for d in pd.to_datetime(df.index)]
    return df


def cash_returns(df: pd.DataFrame) -> pd.Series:
    """Daily cash return: SHV close-to-close where it exists, else the previous close's ^IRX / 100 / 252."""
    shv = df.SHV.pct_change(fill_method=None)
    return shv.fillna(df.IRX.ffill().shift(1) / 100 / 252)


def rsi2(close: pd.Series) -> pd.Series:
    """RSI(2), Wilder smoothing (exponential averages of gains and losses, alpha 1/2)."""
    change = close.diff()
    gain = change.clip(lower=0).ewm(alpha=0.5, adjust=False).mean()
    loss = (-change.clip(upper=0)).ewm(alpha=0.5, adjust=False).mean()
    return 100 - 100 / (1 + gain / loss)


def core(vt: pd.Series) -> pd.Series:
    """Core weight: starts at vt, re-set to vt only when vt is BAND or more away from it."""
    c, out = float(vt.iloc[0]), []
    for v in vt:
        if abs(v - c) >= BAND:
            c = float(v)
        out.append(c)
    return pd.Series(out, index=vt.index)


def dip(rsi: pd.Series) -> tuple[pd.Series, list[tuple[date, date]]]:
    """Dip flag at each close and the (entry close, exit close) trades; a trade open at the end exits on the last close."""
    on, held, entry, flags, trades = False, 0, None, [], []
    for d, v in rsi.items():
        if on:
            held += 1
            if v > RSI_OUT or held >= DIP_MAX:
                on = False
                trades.append((entry, d))
        if not on and v < RSI_IN:
            on, held, entry = True, 0, d
        flags.append(on)
    if on:
        trades.append((entry, rsi.index[-1]))
    return pd.Series(flags, index=rsi.index), trades


def portfolio(w: pd.Series, rq: pd.Series, rc: pd.Series) -> pd.Series:
    """Daily returns from the second session: w(t) earns session t+1, cost COST x |w(t) - w(t-1)| (w before start = 0)."""
    held = w.shift(1)
    traded = (w - w.shift(1).fillna(0.0)).abs().shift(1)
    return (held * rq + (1 - held) * rc - COST * traded).iloc[1:]


def metrics(r: pd.Series) -> dict[str, float]:
    """Total, CAGR, max DD, Sharpe (no risk-free), Calmar and worst calendar year of a daily return series."""
    level = (1 + r).cumprod()
    years = (r.index[-1] - r.index[0]).days / 365.25
    cagr, mdd = level.iloc[-1] ** (1 / years) - 1, (level / level.cummax() - 1).min()
    yearly = (1 + r).groupby([d.year for d in r.index]).prod() - 1
    sharpe = r.mean() / r.std() * np.sqrt(252)
    return {"total": level.iloc[-1] - 1, "cagr": cagr, "mdd": mdd, "sharpe": sharpe, "calmar": cagr / abs(mdd), "worst_year": yearly.min(), "worst_year_at": int(yearly.idxmin())}


def run(mode: str, df: pd.DataFrame) -> dict:
    """Weights, portfolios, metrics, dip trades and post-trough returns of every row on one window; prints the table."""
    rq_all = df.QQQ.pct_change()
    vol = rq_all.rolling(VOL_SESSIONS).std() * np.sqrt(252)
    rsi_all = rsi2(df.QQQ)
    start, end = WINDOWS[mode]
    days = [d for d in df.index if not np.isnan(vol[d]) and (start is None or d >= start) and (end is None or d <= end)]
    rq, rc = rq_all.loc[days], cash_returns(df).loc[days]
    c = core((TARGET_VOL / vol.loc[days]).clip(upper=1.0))
    flag, trades = dip(rsi_all.loc[days])
    rule = np.maximum(c, flag.astype(float))
    weights = {
        "rule": rule,
        "QQQ buy-and-hold": pd.Series(1.0, index=days),
        "A line (static blend)": pd.Series(rule.iloc[:-1].mean(), index=days),
        "vt alone": c,
        "dip alone": flag.astype(float),
        "info: rule, +1 session lag": rule.shift(1).fillna(0.0),
    }
    years = (days[-1] - days[0]).days / 365.25
    rows, levels = {}, {}
    for name, w in weights.items():
        r = portfolio(w, rq, rc)
        rows[name] = {**metrics(r), "avg_w": w.iloc[:-1].mean(), "turnover": (w - w.shift(1).fillna(0.0)).abs().sum() / years}
        levels[name] = pd.concat([pd.Series([1.0], index=[days[0]]), (1 + r).cumprod()])
    trade_r = [df.QQQ[x] / df.QQQ[e] - 1 - 2 * COST for e, x in trades]
    pos = {d: i for i, d in enumerate(days)}
    falls = [ep for ep in zigzag(list(df.index), df.QQQ.tolist(), FALL) if ep.trough in pos and pos[ep.trough] + AFTER < len(days)]

    print(f"{mode}: {days[0]} -> {days[-1]}, {len(days)} sessions, cash = SHV from {df.SHV.first_valid_index()}, ^IRX/252 before")
    print(f"\n{'row':28s} {'total':>9s} {'CAGR':>6s} {'max DD':>7s} {'Sharpe':>6s} {'Calmar':>6s} {'worst year':>15s} {'avg w':>6s} {'turn/yr':>7s}")
    for name, m in rows.items():
        worst = f"{m['worst_year']:+.1%} ({m['worst_year_at']})"
        print(f"{name:28s} {m['total']:+9.1%} {m['cagr']:+6.1%} {m['mdd']:+7.1%} {m['sharpe']:6.2f} {m['calmar']:6.2f} {worst:>15s} {m['avg_w']:6.0%} {m['turnover']:7.1f}")
    mean_trade = float(np.mean(trade_r)) if trade_r else float("nan")
    win = float(np.mean([x > 0 for x in trade_r])) if trade_r else float("nan")
    print(f"\ndip trades: {len(trade_r)}, win rate {win:.0%}, mean after costs {mean_trade:+.2%}, median {np.median(trade_r):+.2%}")
    print(f"\nQQQ falls >= {FALL:.0%} with a trough inside the window: return over the {AFTER} sessions after the trough")
    for ep in falls:
        i = pos[ep.trough]
        after = {n: levels[n].iloc[i + AFTER] / levels[n].iloc[i] - 1 for n in ("rule", "QQQ buy-and-hold")}
        print(f"  {ep.peak} -> {ep.trough} ({ep.depth:+.1%}): rule {after['rule']:+.1%}, buy-and-hold {after['QQQ buy-and-hold']:+.1%}, rule weight at trough {rule[ep.trough]:.2f}")
    bar = {
        "(a) total > A line": rows["rule"]["total"] > rows["A line (static blend)"]["total"],
        "(b) max DD smaller than buy-and-hold": rows["rule"]["mdd"] > rows["QQQ buy-and-hold"]["mdd"],
        "(c) dip mean trade > 0": mean_trade > 0,
    }
    print("\n=== bar")
    for k, ok in bar.items():
        print(f"  {k}: {'PASS' if ok else 'FAIL'}")
    passed = all(bar.values())
    print(f"{mode}: {'PASS' if passed else 'FAIL'}")
    return {"rows": rows, "passed": passed}


def check() -> None:
    """Assert the portfolio maths, the lag, RSI(2), the band and the dip state machine on synthetic series."""
    idx = [date(2020, 1, 1) + timedelta(days=i) for i in range(10)]
    rng = np.random.default_rng(3)
    rq, rc = pd.Series(rng.normal(0, 0.01, 10), index=idx), pd.Series(0.0001, index=idx)
    # 0-weight run = cash; 1-weight run = buy-and-hold less the 5 bps entry
    assert np.allclose(portfolio(pd.Series(0.0, index=idx), rq, rc), rc.iloc[1:])
    one = portfolio(pd.Series(1.0, index=idx), rq, rc)
    assert np.allclose(one, rq.iloc[1:] - COST * np.r_[1, np.zeros(8)])
    # lag: a weight of 1 decided at close k earns session k+1 only, costs on k+1 (in) and k+2 (out)
    w = pd.Series(0.0, index=idx)
    w.iloc[4] = 1.0
    r = portfolio(w, rq, rc)
    assert np.isclose(r[idx[5]], rq[idx[5]] - COST) and np.isclose(r[idx[4]], rc[idx[4]]) and np.isclose(r[idx[6]], rc[idx[6]] - COST)
    # RSI(2) on a known series: up 1, up 1, down 2 -> gains 1, 1, 0 (ewm 1, 1, 0.5), losses 0, 0, 2 (ewm 0, 0, 1)
    rsi = rsi2(pd.Series([10.0, 11.0, 12.0, 10.0]))
    assert np.isnan(rsi[0]) and rsi[1] == 100 and rsi[2] == 100 and np.isclose(rsi[3], 100 - 100 / 1.5)
    # band: re-set only at 10 points or more
    assert core(pd.Series([0.5, 0.55, 0.59, 0.61, 0.65, 1.0])).tolist() == [0.5, 0.5, 0.5, 0.61, 0.61, 1.0]
    # dip: on below 10, off above 70 or after 5 sessions held, re-arms on the same close
    s = pd.Series([50, 5, 20, 80, 50, 5, 5, 5, 5, 5, 5, 80], index=[date(2021, 1, 1) + timedelta(days=i) for i in range(12)], dtype=float)
    flag, trades = dip(s)
    assert flag.tolist() == [False, True, True, False, False] + [True] * 6 + [False]
    d = s.index
    assert trades == [(d[1], d[3]), (d[5], d[10]), (d[10], d[11])]
    print("self-check OK")


def main() -> None:
    """Entry point: `check`, `dev` or `test` (see the module docstring)."""
    mode = sys.argv[1] if len(sys.argv) > 1 else "check"
    if mode == "check":
        return check()
    if mode not in WINDOWS:
        sys.exit(f"unknown mode {mode!r}")
    if mode == "test" and not DEV_PASS.exists():
        sys.exit(f"refused: dev has not passed ({DEV_PASS} missing)")
    if mode == "test" and TEST_DONE.exists():
        sys.exit(f"refused: the held-out window was already run ({TEST_DONE})")
    if mode == "test":
        TEST_DONE.write_text(f"run {date.today()}\n")
    result = run(mode, load())
    if mode == "dev" and result["passed"]:
        DEV_PASS.write_text(f"passed {date.today()}\n")


if __name__ == "__main__":
    main()
