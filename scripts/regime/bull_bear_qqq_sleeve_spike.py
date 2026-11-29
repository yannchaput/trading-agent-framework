"""Spike: 70% bull_bear + 30% independent sleeve running the QQQ vol-target 15% + RSI(2) dip rule, monthly rebalanced.

Design (rules fixed before running): docs/superpowers/specs/2026-11-29-bull-bear-qqq-sleeve-spike-design.md

Run:
  uv run python scripts/regime/bull_bear_qqq_sleeve_spike.py check   # self-checks on synthetic series (no network)
  uv run python scripts/regime/bull_bear_qqq_sleeve_spike.py run     # 5Y, COVID and rank-only 2005-2026 curves, once
"""

import importlib.util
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
_overlay = _load("bull_bear_dip_overlay_spike", HERE / "bull_bear_dip_overlay_spike.py")

COST, BOOK, SLEEVE = 0.0005, 0.7, 0.3  # 5 bps on dollars traded at the monthly rebalance
FALL, AFTER = 0.15, 63


def sleeve_weights(days: list[date], yahoo: pd.DataFrame) -> pd.Series:
    """The QQQ rule's weight at each close of `days` (state machines started on the first one)."""
    qqq = yahoo.QQQ.reindex(yahoo.index.union(days)).ffill()
    vol = qqq.pct_change().rolling(_qqq.VOL_SESSIONS).std() * np.sqrt(252)
    c = _qqq.core((_qqq.TARGET_VOL / vol.loc[days]).clip(upper=1.0))
    flag, _ = _qqq.dip(_qqq.rsi2(qqq).loc[days])
    return np.maximum(c, flag.astype(float))


def mix(legs: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
    """Equity from 1 of legs held at `weights`, reset to them at the close of each month's first session (COST on dollars traded).

    `legs` holds each leg's daily return per session; the first row is ignored (the start).
    """
    values = dict(weights)
    days = list(legs.index)
    equity = [1.0]
    for prev, day in zip(days, days[1:], strict=False):
        values = {k: v * (1 + legs.at[day, k]) for k, v in values.items()}
        total = sum(values.values())
        if day.month != prev.month:
            cost = COST * sum(abs(w * total - values[k]) for k, w in weights.items())
            values = {k: w * (total - cost) for k, w in weights.items()}
        equity.append(sum(values.values()))
    return pd.Series(equity, index=days)


def metrics(level: pd.Series) -> dict[str, float]:
    """Total, CAGR, max DD, Sharpe (no risk-free) and worst calendar year of an account from 1."""
    r = level.pct_change().iloc[1:]
    years = (level.index[-1] - level.index[0]).days / 365.25
    yearly = (1 + r).groupby([d.year for d in r.index]).prod() - 1
    return {
        "total": level.iloc[-1] - 1,
        "cagr": level.iloc[-1] ** (1 / years) - 1,
        "mdd": (level / level.cummax() - 1).min(),
        "sharpe": r.mean() / r.std() * np.sqrt(252),
        "worst": yearly.min(),
        "worst_at": int(yearly.idxmin()),
    }


def run_curve(name: str, curve: pd.Series, yahoo: pd.DataFrame) -> bool:
    """Print every row, the info lines and the bar for one curve; return whether P passes."""
    days = list(curve.index)
    px = yahoo.reindex(yahoo.index.union(days)).ffill().loc[days]
    rq = px.QQQ.pct_change().fillna(0.0)
    rc = _qqq.cash_returns(yahoo).reindex(yahoo.index.union(days)).loc[days].fillna(0.0)
    w = sleeve_weights(days, yahoo)
    sleeve = _qqq.portfolio(w, rq, rc).reindex(days, fill_value=0.0)
    lagged = _qqq.portfolio(w.shift(1).fillna(0.0), rq, rc).reindex(days, fill_value=0.0)
    legs = pd.DataFrame({"bb": curve.pct_change().fillna(0.0), "sleeve": sleeve, "lagged": lagged, "qqq": rq, "cash": rc})
    w_bar = float(w.iloc[:-1].mean())
    rows = {
        "bull_bear 100%": {"bb": 1.0},
        "P: 70% bull_bear + 30% sleeve": {"bb": BOOK, "sleeve": SLEEVE},
        "70% bull_bear + 30% QQQ": {"bb": BOOK, "qqq": SLEEVE},
        f"A line: 70% bb + {SLEEVE * w_bar:.1%} QQQ": {"bb": BOOK, "qqq": SLEEVE * w_bar, "cash": SLEEVE * (1 - w_bar)},
        "70% bull_bear + 30% cash": {"bb": BOOK, "cash": SLEEVE},
        "info: 80% bb + 20% sleeve": {"bb": 0.8, "sleeve": 0.2},
        "info: 50% bb + 50% sleeve": {"bb": 0.5, "sleeve": 0.5},
        "info: P, sleeve +1 session lag": {"bb": BOOK, "lagged": SLEEVE},
        "info: sleeve alone": {"sleeve": 1.0},
    }
    levels = {n: mix(legs, wts) for n, wts in rows.items()}
    stats = {n: metrics(lv) for n, lv in levels.items()}
    turnover = (w - w.shift(1).fillna(0.0)).abs().sum() / ((days[-1] - days[0]).days / 365.25)
    corr = legs.bb.iloc[1:].corr(legs.sleeve.iloc[1:])

    print(f"\n##### {name}: {days[0]} -> {days[-1]}, {len(days)} sessions; sleeve average QQQ weight {w_bar:.1%}, turnover {turnover:.1f}/yr")
    print(f"{'row':34s} {'total':>9s} {'CAGR':>6s} {'max DD':>7s} {'Sharpe':>6s} {'worst year':>16s}")
    for n, m in stats.items():
        print(f"{n:34s} {m['total']:+9.1%} {m['cagr']:+6.1%} {m['mdd']:+7.1%} {m['sharpe']:6.2f} {m['worst']:+9.1%} ({m['worst_at']})")
    print(f"info: correlation of sleeve and bull_bear daily returns {corr:.2f}")
    pos = {d: i for i, d in enumerate(days)}
    falls = [ep for ep in zigzag(days, curve.tolist(), FALL) if pos[ep.trough] + AFTER < len(days)]
    p, bb = levels["P: 70% bull_bear + 30% sleeve"], levels["bull_bear 100%"]
    print(f"info: {AFTER} sessions after each bull_bear {FALL:.0%}+ trough, P vs bull_bear 100%")
    for ep in falls:
        i = pos[ep.trough]
        print(f"  {ep.peak} -> {ep.trough} ({ep.depth:+.1%}): P {p.iloc[i + AFTER] / p.iloc[i] - 1:+.1%}, bull_bear {bb.iloc[i + AFTER] / bb.iloc[i] - 1:+.1%}")
    a = stats[next(n for n in stats if n.startswith("A line"))]
    bar = {
        "(a) P total > A line": stats["P: 70% bull_bear + 30% sleeve"]["total"] > a["total"],
        "(b) P max DD smaller than 70% bb + 30% QQQ": stats["P: 70% bull_bear + 30% sleeve"]["mdd"] > stats["70% bull_bear + 30% QQQ"]["mdd"],
    }
    for k, ok in bar.items():
        print(f"  {k}: {'PASS' if ok else 'FAIL'}")
    return all(bar.values())


def check() -> None:
    """Assert the monthly mix and the sleeve's lag on synthetic series."""
    days = [date(2021, 1, 25) + timedelta(days=i) for i in range(40)]
    rng = np.random.default_rng(7)
    bb, rq = rng.normal(0, 0.01, 40), rng.normal(0, 0.01, 40)
    rc = np.full(40, 0.0001)
    legs = pd.DataFrame({"bb": bb, "sleeve": rc, "qqq": rq, "cash": rc}, index=days)
    # a sleeve equal to cash gives the 70/30 cash row; a 0 sleeve weight gives bull_bear (no cost)
    assert np.allclose(mix(legs, {"bb": BOOK, "sleeve": SLEEVE}), mix(legs, {"bb": BOOK, "cash": SLEEVE}))
    assert np.allclose(mix(legs, {"bb": 1.0, "sleeve": 0.0}), np.cumprod(np.r_[1.0, 1 + bb[1:]]))
    # monthly reset: 50/50, one leg +100% on the first session of February, the other flat -> 0.5 traded, cost 5 bps x 0.5
    flat = pd.DataFrame({"a": 0.0, "b": 0.0}, index=days)
    first_feb = days.index(date(2021, 2, 1))
    flat.iloc[first_feb, 0] = 1.0
    level = mix(flat, {"a": 0.5, "b": 0.5})
    assert np.isclose(level.iloc[first_feb], 1.5 - COST * 0.5) and np.isclose(level.iloc[first_feb - 1], 1.0)
    # the sleeve's weight at close k earns session k+1 only
    w = pd.Series(0.0, index=days)
    w.iloc[10] = 1.0
    r = _qqq.portfolio(w, pd.Series(rq, index=days), pd.Series(rc, index=days))
    assert np.isclose(r[days[11]], rq[11] - _qqq.COST) and np.isclose(r[days[10]], rc[10])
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
    verdict = "GO" if all(results.values()) else "NO"
    print(f"\nverdict: {verdict} ({', '.join(f'{n} {"PASS" if ok else "FAIL"}' for n, ok in results.items())})")


if __name__ == "__main__":
    main()
