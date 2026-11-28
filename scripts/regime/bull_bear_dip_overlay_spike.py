"""Spike: a 30% sleeve that moves from SHV into QQQ while QQQ's RSI(2) dip is on, next to 70% bull_bear.

Design (rules fixed before running): docs/superpowers/specs/2026-11-28-bull-bear-dip-overlay-spike-design.md

Run:
  uv run python scripts/regime/bull_bear_dip_overlay_spike.py check   # self-checks on synthetic series (no network)
  uv run python scripts/regime/bull_bear_dip_overlay_spike.py run     # 5Y, COVID and rank-only 2005-2026 curves, once

The dip flag at the close of session t decides the sleeve over session t+1 (close-to-close).
"""

import importlib.util
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from trading_agent_framework.core.regime_scorecard import zigzag

HERE = Path(__file__).resolve().parent


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_qqq = _load("voltarget_dip_spike", HERE / "voltarget_dip_spike.py")
load_yahoo, cash_returns, rsi2, dip, metrics = _qqq.load, _qqq.cash_returns, _qqq.rsi2, _qqq.dip, _qqq.metrics

# Rules (design doc, fixed before running)
BOOK, SLEEVE = 0.7, 0.3
ETF_COST, BOOK_COST = 0.0005, 0.0010  # per side
COST_A = 2 * ETF_COST * SLEEVE  # sell SHV + buy QQQ (or back), on the sleeve
COST_B = (BOOK_COST + ETF_COST) * SLEEVE  # sell SHV + buy book (or back)
TRADE_COST = 4 * ETF_COST  # one dip trade's four legs, on the sleeve
DD_SLACK, FALL, AFTER = 0.02, 0.15, 63
RUNS = {"5Y": "2026-11-05_012455_backtesting", "COVID": "2026-11-09_224910_backtesting"}


def _main_checkout() -> Path:
    """Root of the main checkout: the git-ignored bull_bear logs and the rank-only cache live there."""
    out = subprocess.run(["git", "-C", str(HERE), "rev-parse", "--path-format=absolute", "--git-common-dir"], capture_output=True, text=True, check=True)
    return Path(out.stdout.strip()).parent


def curves() -> dict[str, pd.Series]:
    """The three bull_bear equity curves, indexed by session date."""
    main, out = _main_checkout(), {}
    for name, run in RUNS.items():
        c = pd.read_parquet(main / "logs" / "bull_bear" / "backtesting" / run / "equity.parquet")["portfolio_value"]
        c.index = [stamp.date() for stamp in c.index]
        out[name] = c
    rank = pd.read_csv(main / "cache" / "stress_2005" / "equity.csv", index_col=0)["0.098"]
    rank.index = [date.fromisoformat(str(d)) for d in rank.index]
    out["rank-only"] = rank
    return out


def overlay(flag: pd.Series, book: pd.Series, risk: pd.Series, cash: pd.Series, cost: float) -> pd.Series:
    """Daily returns from the second session: BOOK x book + SLEEVE x (risk if flag(t-1) else cash), `cost` per switch."""
    held = flag.astype(float).shift(1)
    switched = (flag.astype(float) - flag.astype(float).shift(1).fillna(0.0)).abs().shift(1)
    return (BOOK * book + SLEEVE * (held * risk + (1 - held) * cash) - cost * switched).iloc[1:]


def run_curve(name: str, curve: pd.Series, yahoo: pd.DataFrame) -> dict:
    """Every row, the dip trades and the post-trough returns on one curve; prints them and the bar."""
    days = list(curve.index)
    px = yahoo.reindex(yahoo.index.union(days)).ffill().loc[days]
    b, q = curve.pct_change(), px.QQQ.pct_change()
    c = cash_returns(yahoo).reindex(yahoo.index.union(days)).loc[days].fillna(0.0)
    rsi = rsi2(yahoo.QQQ).reindex(yahoo.index.union(days)).ffill().loc[days]
    flag, trades = dip(rsi)
    never = pd.Series(False, index=days)
    w_bar = BOOK + SLEEVE * flag.astype(float).shift(1).iloc[1:].mean()
    returns = {
        "bull_bear 100%": b.iloc[1:],
        "70/30 bull_bear/SHV static": overlay(never, b, q, c, COST_A),
        f"A line ({w_bar:.1%} bull_bear)": (w_bar * b + (1 - w_bar) * c).iloc[1:],
        "QQQ buy-and-hold": q.iloc[1:],
        "overlay A (QQQ sleeve)": overlay(flag, b, q, c, COST_A),
        "info: overlay B (book sleeve)": overlay(flag, b, b, c, COST_B),
        "info: overlay A, +1 session lag": overlay(flag.shift(1, fill_value=False), b, q, c, COST_A),
    }
    rows = {n: metrics(r) for n, r in returns.items()}
    levels = {n: pd.concat([pd.Series([1.0], index=[days[0]]), (1 + r).cumprod()]) for n, r in returns.items()}
    trade_r = [px.QQQ[x] / px.QQQ[e] - 1 - TRADE_COST for e, x in trades]
    mean_trade = float(np.mean(trade_r))

    print(f"\n##### {name}: {days[0]} -> {days[-1]}, {len(days)} sessions, sleeve in QQQ {flag.mean():.1%} of sessions")
    print(f"{'row':34s} {'total':>9s} {'CAGR':>6s} {'max DD':>7s} {'worst year':>15s}")
    for n, m in rows.items():
        print(f"{n:34s} {m['total']:+9.1%} {m['cagr']:+6.1%} {m['mdd']:+7.1%} {m['worst_year']:+8.1%} ({m['worst_year_at']})")
    print(f"dip trades: {len(trade_r)}, win rate {np.mean([x > 0 for x in trade_r]):.0%}, mean after costs {mean_trade:+.2%}")
    pos = {d: i for i, d in enumerate(days)}
    falls = [ep for ep in zigzag(days, curve.tolist(), FALL) if pos[ep.trough] + AFTER < len(days)]
    print(f"bull_bear falls >= {FALL:.0%}: return over the {AFTER} sessions after the trough, overlay A vs bull_bear 100%")
    for ep in falls:
        i = pos[ep.trough]
        a, bb = (levels[n].iloc[i + AFTER] / levels[n].iloc[i] - 1 for n in ("overlay A (QQQ sleeve)", "bull_bear 100%"))
        print(f"  {ep.peak} -> {ep.trough} ({ep.depth:+.1%}): overlay A {a:+.1%}, bull_bear {bb:+.1%}")
    a, line, mix = rows["overlay A (QQQ sleeve)"], rows[next(n for n in rows if n.startswith("A line"))], rows["70/30 bull_bear/SHV static"]
    bar = {
        "(a) total > A line": a["total"] > line["total"],
        f"(b) max DD >= 70/30's {mix['mdd']:+.1%} - 2 pts": a["mdd"] >= mix["mdd"] - DD_SLACK,
        "(c) dip mean trade > 0": mean_trade > 0,
    }
    for k, ok in bar.items():
        print(f"  {k}: {'PASS' if ok else 'FAIL'}")
    return {"passed": all(bar.values())}


def check() -> None:
    """Assert the overlay maths on synthetic series: never on = 70/30, the lag, the switch costs."""
    idx = [date(2020, 1, 1) + timedelta(days=i) for i in range(8)]
    rng = np.random.default_rng(5)
    b, q = pd.Series(rng.normal(0, 0.01, 8), index=idx), pd.Series(rng.normal(0, 0.01, 8), index=idx)
    c = pd.Series(0.0001, index=idx)
    never = pd.Series(False, index=idx)
    static = (BOOK * b + SLEEVE * c).iloc[1:]
    assert np.allclose(overlay(never, b, q, c, COST_A), static) and np.allclose(overlay(never, b, b, c, COST_B), static)
    # lag: flag on at close 3 only -> session 4 earns QQQ in the sleeve and pays the switch in; session 5 pays the switch out
    flag = pd.Series([k == 3 for k in range(8)], index=idx)
    r = overlay(flag, b, q, c, COST_A)
    assert np.isclose(r[idx[3]], static[idx[3]])
    assert np.isclose(r[idx[4]], BOOK * b[idx[4]] + SLEEVE * q[idx[4]] - COST_A)
    assert np.isclose(r[idx[5]], static[idx[5]] - COST_A)
    assert np.isclose(COST_A, 0.0003) and np.isclose(COST_B, 0.00045)
    print("self-check OK")


def main() -> None:
    """Entry point: `check` or `run` (see the module docstring)."""
    mode = sys.argv[1] if len(sys.argv) > 1 else "check"
    if mode == "check":
        return check()
    if mode != "run":
        sys.exit(f"unknown mode {mode!r}")
    yahoo = load_yahoo()
    results = {name: run_curve(name, curve, yahoo) for name, curve in curves().items()}
    verdict = "GO" if all(r["passed"] for r in results.values()) else "NO"
    print(f"\nverdict: {verdict} ({', '.join(f'{n} {"PASS" if r["passed"] else "FAIL"}' for n, r in results.items())})")


if __name__ == "__main__":
    main()
