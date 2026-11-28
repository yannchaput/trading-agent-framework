"""Spike: QQQ cash-secured puts (the wheel), with modelled option prices anchored on one OPRA snapshot.

Design (rules fixed before running): docs/superpowers/specs/2026-11-28-qqq-cash-secured-puts-spike-design.md

Run:
  uv run python scripts/regime/qqq_csp_spike.py check   # self-checks on synthetic series (no network)
  uv run python scripts/regime/qqq_csp_spike.py dev     # ~2002 -> 2015, variants G and U; writes the pass guard
  uv run python scripts/regime/qqq_csp_spike.py test    # 2016 -> last session, once, only the variants that passed dev

Every decision and fill happens at a session's close, from data up to that close.
"""

import math
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from trading_agent_framework.core.regime_scorecard import zigzag

REPO = Path(__file__).resolve().parents[2]
CACHE = REPO / "cache" / "regime"
DATA, DEV_PASS, TEST_DONE = CACHE / "qqq_csp_yahoo.parquet", CACHE / "qqq_csp_dev.pass", CACHE / "qqq_csp_test.done"

# Rules (design doc, fixed before running; K_ATM and SKEW from the 2026-11-27 OPRA put snapshot)
K_ATM, SKEW, FLOOR, Q = 0.866, -0.634, 0.5, 0.006
PUT_DELTA, CALL_DELTA, TAKE, MIN_DTE = -0.25, 0.30, 0.5, 30
HALF_SPREAD, COMMISSION, REGULATORY = 0.05, 1.00, 0.10  # per share / per contract
GATE, MEDIAN_SESSIONS, STRESS = 1.2, 252, 0.85
FALL, AFTER, START = 0.15, 63, 100_000.0
DEV_END, TEST_START = date(2015, 12, 31), date(2016, 1, 4)
MAX_LOSING = {"dev": 3, "test": 2}


def load() -> pd.DataFrame:
    """QQQ adjusted close, ^VXN, ^IRX (percent) on QQQ's sessions from 2001, cached once."""
    if not DATA.exists():
        import yfinance as yf

        raw = yf.download(["QQQ", "^VXN", "^IRX"], start="2001-01-01", end="2026-11-29", progress=False, auto_adjust=True)["Close"]
        CACHE.mkdir(parents=True, exist_ok=True)
        raw.rename(columns={"^VXN": "VXN", "^IRX": "IRX"}).to_parquet(DATA)
    df = pd.read_parquet(DATA).dropna(subset=["QQQ"])
    df[["VXN", "IRX"]] = df[["VXN", "IRX"]].ffill(limit=5)
    df.index = [d.date() for d in pd.to_datetime(df.index)]
    return df


def _cdf(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def vol(spot: float, strike: float, vxn: float, scale: float = 1.0) -> float:
    """Skewed IV: K_ATM x VXN at the money, SKEW per unit of ln(K / S), floored at FLOOR x the ATM IV."""
    atm = K_ATM * vxn / 100 * scale
    return max(FLOOR * atm, atm + SKEW * math.log(strike / spot))


def bs(spot: float, strike: float, sigma: float, years: float, rate: float, call: bool) -> tuple[float, float]:
    """Black-Scholes price and delta per share (dividend yield Q); intrinsic value at or after expiry."""
    if years <= 0:
        itm = spot > strike if call else spot < strike
        return max(0.0, (spot - strike) if call else (strike - spot)), (1.0 if call else -1.0) if itm else 0.0
    root = sigma * math.sqrt(years)
    d1 = (math.log(spot / strike) + (rate - Q + sigma * sigma / 2) * years) / root
    d2, carry, disc = d1 - root, math.exp(-Q * years), math.exp(-rate * years)
    if call:
        return spot * carry * _cdf(d1) - strike * disc * _cdf(d2), carry * _cdf(d1)
    return strike * disc * _cdf(-d2) - spot * carry * _cdf(-d1), -carry * _cdf(-d1)


def price(spot: float, strike: float, vxn: float, years: float, rate: float, call: bool, scale: float) -> tuple[float, float]:
    """Model mid and delta of an option at its own skewed IV."""
    return bs(spot, strike, vol(spot, strike, vxn, scale), years, rate, call)


def strike_for(target: float, spot: float, vxn: float, years: float, rate: float, call: bool, scale: float) -> float:
    """The strike whose model delta equals `target` (delta falls as the strike rises, for calls and puts), by bisection."""
    lo, hi = 0.2 * spot, 3.0 * spot
    for _ in range(80):
        mid = (lo + hi) / 2
        if price(spot, mid, vxn, years, rate, call, scale)[1] > target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def expiry_after(today: date) -> date:
    """The nearest third Friday at least MIN_DTE calendar days away."""
    y, mo = today.year, today.month
    while True:
        first = date(y, mo, 1)
        expiry = first + timedelta(days=(4 - first.weekday()) % 7 + 14)
        if (expiry - today).days >= MIN_DTE:
            return expiry
        y, mo = (y + 1, 1) if mo == 12 else (y, mo + 1)


def simulate(df: pd.DataFrame, days: list[date], gate: pd.Series | None, scale: float = 1.0) -> dict:
    """The wheel over `days`: account and delta exposure per session, and trade counts.

    `gate` (bool per session) allows new puts only where True (variant G); None sells them always (variant U).
    """
    cash, shares, opt = START, 0.0, None
    counts = dict.fromkeys(("puts sold", "assigned", "puts closed 50%", "calls sold", "called away", "calls closed 50%"), 0)
    equity, exposure = [], []
    for i, d in enumerate(days):
        s, vx, rate = float(df.QQQ[d]), float(df.VXN[d]), float(df.IRX[d]) / 100
        if i > 0:
            cash *= 1 + float(df.IRX[days[i - 1]]) / 100 / 252
        if opt and d >= opt["expiry"]:
            if not opt["call"] and s < opt["k"]:
                cash, shares = cash - 100 * opt["n"] * opt["k"], shares + 100 * opt["n"]
                counts["assigned"] += 1
            elif opt["call"] and s > opt["k"]:
                cash, shares = cash + shares * opt["k"], 0.0
                counts["called away"] += 1
            opt = None
        elif opt:
            mid = price(s, opt["k"], vx, (opt["expiry"] - d).days / 365, rate, opt["call"], scale)[0]
            if mid <= TAKE * opt["sold"]:
                cash -= opt["n"] * (100 * (mid + HALF_SPREAD) + REGULATORY)
                counts["calls closed 50%" if opt["call"] else "puts closed 50%"] += 1
                opt = None
        if opt is None and (shares > 0 or gate is None or gate[d]):
            call = shares > 0
            expiry = expiry_after(d)
            years = (expiry - d).days / 365
            k = strike_for(CALL_DELTA if call else PUT_DELTA, s, vx, years, rate, call, scale)
            mid = price(s, k, vx, years, rate, call, scale)[0]
            n = shares / 100 if call else cash / (100 * k)
            cash += n * (100 * (mid - HALF_SPREAD) - COMMISSION - REGULATORY)
            opt = {"call": call, "k": k, "expiry": expiry, "n": n, "sold": mid}
            counts["calls sold" if call else "puts sold"] += 1
        value, delta = (0.0, 0.0) if opt is None else price(s, opt["k"], vx, (opt["expiry"] - d).days / 365, rate, opt["call"], scale)
        n = 0.0 if opt is None else opt["n"]
        equity.append(cash + shares * s - 100 * n * value)
        exposure.append((shares - 100 * n * delta) * s / equity[-1])
    return {"equity": pd.Series(equity, index=days), "exposure": pd.Series(exposure, index=days), "counts": counts}


def metrics(level: pd.Series) -> dict:
    """Total, CAGR, max DD, Sharpe (no risk-free), worst year, losing years and yearly returns of an account."""
    r = level.pct_change().iloc[1:]
    years = (level.index[-1] - level.index[0]).days / 365.25
    yearly = (1 + r).groupby([d.year for d in r.index]).prod() - 1
    return {
        "total": level.iloc[-1] / level.iloc[0] - 1,
        "cagr": (level.iloc[-1] / level.iloc[0]) ** (1 / years) - 1,
        "mdd": (level / level.cummax() - 1).min(),
        "sharpe": r.mean() / r.std() * np.sqrt(252),
        "worst": yearly.min(),
        "losing": int((yearly < 0).sum()),
        "yearly": yearly,
    }


def window(df: pd.DataFrame, mode: str) -> list[date]:
    """dev: from the first session with MEDIAN_SESSIONS VXN closes behind it to DEV_END; test: TEST_START on."""
    have = df.VXN.notna().cumsum()
    first = next(d for d in df.index if have[d] >= MEDIAN_SESSIONS)
    if mode == "dev":
        return [d for d in df.index if first <= d <= DEV_END]
    return [d for d in df.index if d >= TEST_START]


def run(mode: str, variants: list[str], df: pd.DataFrame) -> list[str]:
    """Print every table of one window; return the variants that pass the bar."""
    days = window(df, mode)
    gate = df.VXN >= GATE * df.VXN.rolling(MEDIAN_SESSIONS).median()
    rq, rc = df.QQQ.pct_change().loc[days], (df.IRX.shift(1) / 100 / 252).loc[days]
    level = {"QQQ buy-and-hold": df.QQQ.loc[days] / df.QQQ[days[0]], "T-bills": (1 + rc.iloc[1:]).cumprod().reindex(days, fill_value=1.0)}
    sims, exp = {}, {}
    for v in variants:
        for scale, tag in ((1.0, ""), (STRESS, ", IV x 0.85 (info)")):
            sim = simulate(df, days, gate if v == "G" else None, scale)
            sims[v + tag] = sim
            level[f"{v}{tag}"] = sim["equity"] / START
        w = float(sims[v]["exposure"].mean())
        exp[v] = w
        level[f"A line {v} ({w:.0%} QQQ)"] = (1 + (w * rq + (1 - w) * rc).iloc[1:]).cumprod().reindex(days, fill_value=1.0)
    rows = {n: metrics(lv) for n, lv in level.items()}

    print(f"{mode}: {days[0]} -> {days[-1]}, {len(days)} sessions; G's VXN gate on {gate.loc[days].mean():.0%} of sessions")
    print(f"\n{'row':30s} {'total':>9s} {'CAGR':>6s} {'max DD':>7s} {'Sharpe':>6s} {'worst yr':>8s} {'losing yrs':>10s} {'avg delta':>9s}")
    for n, m in rows.items():
        avg = f"{sims[n]['exposure'].mean():.0%}" if n in sims else ""
        print(f"{n:30s} {m['total']:+9.1%} {m['cagr']:+6.1%} {m['mdd']:+7.1%} {m['sharpe']:6.2f} {m['worst']:+8.1%} {m['losing']:10d} {avg:>9s}")
    for n, sim in sims.items():
        print(f"  {n}: " + ", ".join(f"{k} {c}" for k, c in sim["counts"].items()))
    years = rows["QQQ buy-and-hold"]["yearly"].index
    names = ["QQQ buy-and-hold", *sims]
    print("\nreturn per calendar year: " + " | ".join(names))
    for y in years:
        print(f"  {y}: " + " | ".join(f"{rows[n]['yearly'][y]:+7.1%}" for n in names))
    pos = {d: i for i, d in enumerate(days)}
    falls = [ep for ep in zigzag(list(df.index), df.QQQ.tolist(), FALL) if ep.trough in pos and pos[ep.trough] + AFTER < len(days)]
    print(f"\nQQQ falls >= {FALL:.0%}: exposure at the trough, and return over the {AFTER} sessions after it")
    for ep in falls:
        i = pos[ep.trough]
        after = {n: level[n].iloc[i + AFTER] / level[n].iloc[i] - 1 for n in ("QQQ buy-and-hold", *variants)}
        parts = ", ".join(f"{v} {after[v]:+.1%} (delta {sims[v]['exposure'].iloc[i]:.0%})" for v in variants)
        print(f"  {ep.peak} -> {ep.trough} ({ep.depth:+.1%}): buy-and-hold {after['QQQ buy-and-hold']:+.1%}, {parts}")
    last = days[-1]
    k = strike_for(PUT_DELTA, float(df.QQQ[last]), float(df.VXN[last]), (expiry_after(last) - last).days / 365, float(df.IRX[last]) / 100, False, 1.0)
    print(f"\none real contract on {last}: the 0.25-delta put strike {k:.0f} x 100 = ${100 * k:,.0f} of cash")

    print("\n=== bar")
    passed = []
    for v in variants:
        m, line = rows[v], rows[next(n for n in rows if n.startswith(f"A line {v} "))]
        bar = {
            "(a) total > A line": m["total"] > line["total"],
            "(b) max DD smaller than buy-and-hold": m["mdd"] > rows["QQQ buy-and-hold"]["mdd"],
            f"(c) losing years <= {MAX_LOSING[mode]}": m["losing"] <= MAX_LOSING[mode],
        }
        ok = all(bar.values())
        print(f"  {v}: " + ", ".join(f"{k} {'PASS' if b else 'FAIL'}" for k, b in bar.items()) + f" -> {'PASS' if ok else 'FAIL'}")
        if ok:
            passed.append(v)
    print(f"{mode}: passed {passed or 'none'}")
    return passed


def check() -> None:
    """Assert the pricer, assignment, the never-trading run and causality on synthetic series."""
    # put-call parity
    c, p = bs(100, 95, 0.3, 0.2, 0.04, True)[0], bs(100, 95, 0.3, 0.2, 0.04, False)[0]
    assert abs(c - p - (100 * math.exp(-Q * 0.2) - 95 * math.exp(-0.04 * 0.2))) < 1e-10
    # the solved strike has the target delta
    k = strike_for(PUT_DELTA, 100, 25, 0.1, 0.04, False, 1.0)
    assert abs(price(100, k, 25, 0.1, 0.04, False, 1.0)[1] - PUT_DELTA) < 1e-9 and k < 100
    days = [date(2021, 1, 4) + timedelta(days=i) for i in range(120)]
    flat = pd.DataFrame({"QQQ": 100.0, "VXN": 25.0, "IRX": 4.0}, index=days)
    # never trading = T-bills
    sim = simulate(flat, days, pd.Series(False, index=days))
    assert np.isclose(sim["equity"].iloc[-1], START * (1 + 0.04 / 252) ** (len(days) - 1)) and sim["counts"]["puts sold"] == 0
    # a crash right after the first put: assigned at expiry, then calls
    crash = flat.copy()
    crash.loc[days[1] :, "QQQ"] = 50.0
    sim = simulate(crash, days, None)
    assert sim["counts"]["assigned"] == 1 and sim["counts"]["calls sold"] >= 1 and sim["exposure"].iloc[-1] > 0.5
    # causality: changing prices after day k leaves the account up to k unchanged
    other = crash.copy()
    other.loc[days[60] :, "QQQ"] = 150.0
    a, b = simulate(crash, days, None)["equity"], simulate(other, days, None)["equity"]
    assert np.allclose(a.iloc[:60], b.iloc[:60]) and not np.isclose(a.iloc[60], b.iloc[60])
    # expiry rule
    assert expiry_after(date(2026, 11, 27)) == date(2027, 1, 15) and expiry_after(date(2026, 11, 1)) == date(2026, 12, 18)
    print("self-check OK")


def main() -> None:
    """Entry point: `check`, `dev` or `test` (see the module docstring)."""
    mode = sys.argv[1] if len(sys.argv) > 1 else "check"
    if mode == "check":
        return check()
    if mode == "dev":
        passed = run("dev", ["G", "U"], load())
        if passed:
            DEV_PASS.write_text(" ".join(passed) + "\n")
        return
    if mode == "test":
        if not DEV_PASS.exists():
            sys.exit(f"refused: no variant passed dev ({DEV_PASS} missing)")
        if TEST_DONE.exists():
            sys.exit(f"refused: the test window was already run ({TEST_DONE})")
        TEST_DONE.write_text(f"run {date.today()}\n")
        run("test", DEV_PASS.read_text().split(), load())
        return
    sys.exit(f"unknown mode {mode!r}")


if __name__ == "__main__":
    main()
