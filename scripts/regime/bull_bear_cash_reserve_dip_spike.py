"""Spike: (1 - R) bull_bear + R cash, the reserve goes into the bull_bear book while QQQ's RSI(2) dip is on.

Design (rules fixed before running): docs/superpowers/specs/2026-11-29-bull-bear-cash-reserve-dip-spike-design.md

Run:
  uv run python scripts/regime/bull_bear_cash_reserve_dip_spike.py check   # self-checks on synthetic series (no network)
  uv run python scripts/regime/bull_bear_cash_reserve_dip_spike.py run     # 5Y and rank-only (judged), COVID (reported)

The dip flag at the close of session t decides session t+1 (close-to-close, drift-free daily weights).
"""

import importlib.util
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_qqq = _load("voltarget_dip_spike", HERE / "voltarget_dip_spike.py")
_overlay = _load("bull_bear_dip_overlay_spike", HERE / "bull_bear_dip_overlay_spike.py")

R, INFO_R, COST = 0.20, (0.10, 0.30), 0.0010  # cost on the reserve moved, per move
JUDGED = ("5Y", "rank-only")
SHARE, DD_GAIN, TRADE_COST = 0.90, 0.03, 2 * COST


def reserve(flag: pd.Series, book: pd.Series, cash: pd.Series, r: float) -> pd.Series:
    """Daily returns from the second session: (1 - r) book + r (book if flag(t-1) else cash), COST x r per move."""
    held = flag.astype(float).shift(1)
    moved = (flag.astype(float) - flag.astype(float).shift(1).fillna(0.0)).abs().shift(1)
    return ((1 - r) * book + r * (held * book + (1 - held) * cash) - COST * r * moved).iloc[1:]


def metrics(r: pd.Series) -> dict[str, float]:
    """Total, CAGR, max DD, Sharpe (no risk-free) and worst calendar year of daily returns."""
    lv = (1 + r).cumprod()
    lv = pd.concat([pd.Series([1.0]), lv.reset_index(drop=True)])
    years = (r.index[-1] - r.index[0]).days / 365.25
    yearly = (1 + r).groupby([d.year for d in r.index]).prod() - 1
    return {
        "total": lv.iloc[-1] - 1,
        "cagr": lv.iloc[-1] ** (1 / years) - 1,
        "mdd": (lv / lv.cummax() - 1).min(),
        "sharpe": r.mean() / r.std() * np.sqrt(252),
        "worst": yearly.min(),
        "worst_at": int(yearly.idxmin()),
    }


def run_curve(name: str, curve: pd.Series, yahoo: pd.DataFrame) -> bool:
    """Print every row and, for a judged curve, the bar; return whether R = 20% passes it."""
    days = list(curve.index)
    b = curve.pct_change()
    c = _qqq.cash_returns(yahoo).reindex(yahoo.index.union(days)).loc[days].fillna(0.0)
    rsi = _qqq.rsi2(yahoo.QQQ).reindex(yahoo.index.union(days)).ffill().loc[days]
    flag, trades = _qqq.dip(rsi)
    never = pd.Series(False, index=days)
    at_full = flag.astype(float).shift(1).iloc[1:]
    w_bar = (1 - R) + R * float(at_full.mean())
    returns = {
        "bull_bear 100%": b.iloc[1:],
        f"rule R = {R:.0%}": reserve(flag, b, c, R),
        f"fixed {1 - R:.0%} bull_bear + {R:.0%} cash": reserve(never, b, c, R),
        f"A line ({w_bar:.1%} bull_bear)": (w_bar * b + (1 - w_bar) * c).iloc[1:],
        **{f"info: rule R = {r:.0%}": reserve(flag, b, c, r) for r in INFO_R},
        f"info: rule R = {R:.0%}, +1 session lag": reserve(flag.shift(1, fill_value=False), b, c, R),
    }
    rows = {n: metrics(r) for n, r in returns.items()}
    book_r = [curve[x] / curve[e] - 1 for e, x in trades]

    judged = name in JUDGED
    print(f"\n##### {name} ({'judged' if judged else 'reported, not judged'}): {days[0]} -> {days[-1]}, {len(days)} sessions")
    print(f"{'row':38s} {'total':>9s} {'CAGR':>6s} {'max DD':>7s} {'Sharpe':>6s} {'worst year':>16s}")
    for n, m in rows.items():
        print(f"{n:38s} {m['total']:+9.1%} {m['cagr']:+6.1%} {m['mdd']:+7.1%} {m['sharpe']:6.2f} {m['worst']:+9.1%} ({m['worst_at']})")
    mean_dip = float(np.mean(book_r))
    print(f"sessions at 100% book: {int(at_full.sum())} of {len(at_full)}; dip trades {len(book_r)}")
    print(f"mean book return during a dip: {mean_dip:+.2%} before costs, {mean_dip - TRADE_COST:+.2%} after the round trip")
    bb, rule, line = rows["bull_bear 100%"], rows[f"rule R = {R:.0%}"], rows[f"A line ({w_bar:.1%} bull_bear)"]
    pairs = ", ".join(f"{k} {bb[k]:+.1%} | {rule[k]:+.1%}" for k in ("total", "cagr", "mdd", "worst"))
    print(f"side by side (bull_bear 100% | rule R = {R:.0%}): {pairs}, Sharpe {bb['sharpe']:.2f} | {rule['sharpe']:.2f}")
    bar = {
        f"(a) total >= {SHARE:.0%} of bull_bear's ({SHARE * bb['total']:+.1%})": rule["total"] >= SHARE * bb["total"],
        f"(b) max DD at least {DD_GAIN:.0%} pts smaller ({bb['mdd'] + DD_GAIN:+.1%})": rule["mdd"] >= bb["mdd"] + DD_GAIN,
        "(c) total > A line": rule["total"] > line["total"],
    }
    for k, ok in bar.items():
        print(f"  {k}: {'PASS' if ok else 'FAIL'}" + ("" if judged else " (not judged)"))
    return all(bar.values())


def check() -> None:
    """Assert R = 0 is bull_bear, the dip never on is the fixed mix, and the lag."""
    days = [date(2021, 1, 4) + timedelta(days=i) for i in range(10)]
    rng = np.random.default_rng(11)
    b, c = pd.Series(rng.normal(0, 0.01, 10), index=days), pd.Series(0.0001, index=days)
    never = pd.Series(False, index=days)
    assert np.allclose(reserve(pd.Series(True, index=days), b, c, 0.0), b.iloc[1:])
    assert np.allclose(reserve(never, b, c, R), ((1 - R) * b + R * c).iloc[1:])
    flag = pd.Series([k == 4 for k in range(10)], index=days)
    r = reserve(flag, b, c, R)
    assert np.isclose(r[days[4]], (1 - R) * b[days[4]] + R * c[days[4]])  # the flag's own session is not affected
    assert np.isclose(r[days[5]], b[days[5]] - COST * R)  # the next one is 100% book, paying the move in
    assert np.isclose(r[days[6]], (1 - R) * b[days[6]] + R * c[days[6]] - COST * R)  # and the move out
    print("self-check OK")


def main() -> None:
    """Entry point: `check` or `run` (see the module docstring)."""
    mode = sys.argv[1] if len(sys.argv) > 1 else "check"
    if mode == "check":
        return check()
    if mode != "run":
        sys.exit(f"unknown mode {mode!r}")
    yahoo = _qqq.load()
    results = {name: run_curve(name, curve, yahoo) for name, curve in _overlay.curves().items()}
    verdict = "GO" if all(results[n] for n in JUDGED) else "NO"
    print(f"\nverdict (judged on {', '.join(JUDGED)}): {verdict} ({', '.join(f'{n} {"PASS" if results[n] else "FAIL"}' for n in JUDGED)})")


if __name__ == "__main__":
    main()
