"""Spike: laddered re-entry after a fall -- price each false trough by rung size.

Design (rules fixed before running): docs/superpowers/specs/2026-12-18-fall-reentry-ladder-design.md

Run:
  uv run python scripts/regime/fall_reentry_ladder.py check   # self-check on synthetic sessions, no network
  uv run python scripts/regime/fall_reentry_ladder.py dev     # 2016 -> 2024: run, read
  uv run python scripts/regime/fall_reentry_ladder.py test    # 2008 -> 2015: once, only after a dev GO

A daily SPY weight in [0, 1] before the open of session t, from closes up to t-1; the rest is SHV.
The fall state is `in_market_fall` (VIX alone) OR the framework regime being -1; nothing here trades it.
"""

import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from trading_agent_framework.core.regime import RegimeParameters, regime_by_session
from trading_agent_framework.core.regime_scorecard import Episode, zigzag
from trading_agent_framework.utils.helpers import in_market_fall

REPO = Path(__file__).resolve().parents[2]
CACHE = REPO / "cache" / "regime"
DATA = CACHE / "fall_reentry_yahoo.parquet"
DEV_PASS = CACHE / "fall_reentry_dev.pass"
TEST_DONE = CACHE / "fall_reentry_test.done"

# Rules (design doc, fixed before running)
RUNG_A = (0.15, 0.15, 0.20)  # fixed rung sizes, Arm A (SPY weight per rung: 15 / 15 / 20 / the rest)
NOMINAL = (0.15, 0.15, 0.20)  # Arm B sleeves, each sized to TARGET_VOL
TARGET_VOL, VOL_WINDOW, RSI_ENTER, R2_GAP, SWITCH_COST = 0.20, 20, 10.0, 5, 0.0010
FALL_THRESHOLD = 0.08  # SPY fall used for the trough table and the entry-quiet baseline
MAX_DD_BAR, MAX_LAG, MAX_FALSE = -0.20, 10, 0.25
DRIFT_TOTAL, DRIFT_SHARPE, DRIFT_MDD = 0.01, 0.03, 0.005  # vs the published vix_exit_spike VIX-alone row
PUBLISHED_TOTAL, PUBLISHED_SHARPE, PUBLISHED_MDD = 1.188, 1.04, -0.142
WINDOWS = {"dev": (date(2016, 1, 4), date(2024, 12, 31)), "test": (date(2008, 1, 2), date(2015, 12, 31))}

ARM_A, ARM_B, FALL_BASELINE = "Arm A (fixed rungs)", "Arm B (volatility-targeted)", "fall state alone"


def load() -> pd.DataFrame:
    """Session frame: SPY OHLC, SHV open/close and VIX / VIX3M / VIXY closes (Yahoo adjusted), cached once.

    From 2003-01-01, so the regime's 503-session warm-up is cleared before every window. Rows missing any of
    open/close/open_shv/close_shv/vix/vix3m are dropped; a NaN VIXY merely disables the VIXY leg of the fall state.
    """
    CACHE.mkdir(parents=True, exist_ok=True)
    if DATA.exists():
        return pd.read_parquet(DATA)
    import yfinance as yf

    print(f"downloading {DATA.name} from Yahoo (2003-01-01 -> 2026-11-21, adjusted) ...", flush=True)
    raw = yf.download(["SPY", "SHV", "^VIX", "^VIX3M", "VIXY"], start="2003-01-01", end="2026-11-22", progress=False, auto_adjust=True)
    m = pd.DataFrame({"open": raw["Open"]["SPY"], "close": raw["Close"]["SPY"], "vix": raw["Close"]["^VIX"], "vix3m": raw["Close"]["^VIX3M"], "vixy": raw["Close"]["VIXY"]})
    m["open_shv"], m["close_shv"] = raw["Open"]["SHV"], raw["Close"]["SHV"]
    m = m.dropna(subset=["open", "close", "open_shv", "close_shv", "vix", "vix3m"]).sort_index()
    m.index = m.index.date
    m = m[~m.index.duplicated(keep="last")]
    m.to_parquet(DATA)
    return m


def vix_alone_state(m: pd.DataFrame) -> pd.Series:
    """The framework's fall state per session (True = act at that open): `in_market_fall` replayed over closes up to t-1."""
    vix, vix3m, vixy = m.vix.to_numpy(float), m.vix3m.to_numpy(float), m.vixy.to_numpy(float)
    flags = [False] + [in_market_fall(vix[:i], vix3m[:i], vixy[:i]) for i in range(1, len(m))]
    return pd.Series(flags, index=m.index, dtype=bool)


def bearish_state(m: pd.DataFrame) -> pd.Series:
    """The framework regime per session is -1 (True = act at that open); False before the warm-up has cleared."""
    readings = regime_by_session(list(m.index), m.close.to_numpy(float), m.vix.to_numpy(float), m.vix3m.to_numpy(float))
    flags = {d: reading.regime == -1 for d, reading in readings.items()}
    return pd.Series(flags, dtype=bool).reindex(m.index, fill_value=False)


def rsi2(close: pd.Series) -> pd.Series:
    """Wilder RSI(2) on closes (alpha 0.5); row t uses closes up to t, so callers shift it by 1."""
    change = close.diff()
    gain = change.clip(lower=0).ewm(alpha=0.5, adjust=False).mean()
    loss = (-change.clip(upper=0)).ewm(alpha=0.5, adjust=False).mean()
    return 100 - 100 / (1 + gain / loss)


def reclaim(close: pd.Series) -> pd.Series:
    """E1 per session: close(t-1) > max(close(t-6 .. t-2)), from the same rolling as vix_exit_spike."""
    return (close > close.shift(1).rolling(5).max()).shift(1, fill_value=False)


def sigma20(close: pd.Series) -> pd.Series:
    """20-session sample std of SPY daily log returns x sqrt(252), shifted so row t uses returns up to t-1."""
    return np.log(close).diff().rolling(VOL_WINDOW).std(ddof=1).shift(1) * np.sqrt(252)


@dataclass
class LadderStats:
    """What the ladder did, by global session position: rung entries, false rungs sold on a reset, resets, R4 returns."""

    entries: list[tuple[int, int]] = field(default_factory=list)
    false_rungs: list[tuple[int, int]] = field(default_factory=list)
    resets: list[int] = field(default_factory=list)
    end_rungs: list[int] = field(default_factory=list)


def ladder(
    fall: Sequence[bool], rsi: Sequence[float], reclaim: Sequence[bool], spy_prev: Sequence[float], spy_open: Sequence[float], sigma: Sequence[float], volatile: bool
) -> tuple[list[float], LadderStats]:
    """SPY weight per session from the four rungs of the design, run once over the whole history.

    R1 (rsi2 <= 10, 15%) arms when `recovered`; R2 (same dip, 5+ sessions later, 15%) follows R1; R3 (E1 reclaim
    while R1+R2 are held, 20%) adds a third rung; R4 (fall over) puts the remainder back to 100%, even with no rung.
    While in a fall, R1 and every rung whose fill the previous close is below are sold at once (`false` count), the
    exposure goes to 0 and `recovered` blocks an instant re-buy until a session with rsi2 > 10. One rung a session
    except R2+R3 co-firing; priority R1 > R2 > R3. Arm B sizes each sleeve to TARGET_VOL (nominal x 0.20 / sigma20,
    sigma non-finite or 0 -> the nominal size), capped by the remaining exposure.
    """
    sizes = NOMINAL if volatile else RUNG_A
    stats, out, fills = LadderStats(), [], {}
    e, in_fall, recovered, r1_pos = 0.0, False, True, -1

    def rung_size(n: int) -> float:
        remaining = 1.0 - e
        s = sigma[t] if volatile else np.nan
        if volatile and np.isfinite(s) and s > 0:
            return min(remaining, sizes[n - 1] * TARGET_VOL / s)
        return min(remaining, sizes[n - 1])

    for t in range(len(fall)):
        if not fall[t]:
            if in_fall:
                stats.end_rungs.append(t)
            in_fall, recovered, e, fills, r1_pos = False, True, 1.0, {}, -1
            out.append(e)
            continue
        if not in_fall:
            # Branch out at the fall's first session: sell all at the open (the
            # rung ladder is only the re-entry), then let this session's dip count.
            in_fall, recovered, e, fills, r1_pos = True, True, 0.0, {}, -1
        if fills and spy_prev[t] < fills[1]:
            for n, fill in fills.items():
                if spy_prev[t] < fill:
                    stats.false_rungs.append((t, n))
            stats.resets.append(t)
            e, fills, r1_pos, recovered = 0.0, {}, -1, False
            out.append(e)  # no rung on a reset session
            continue
        if rsi[t] > RSI_ENTER:
            recovered = True
        if recovered and 1 not in fills and rsi[t] <= RSI_ENTER:
            e += rung_size(1)
            fills[1], r1_pos = spy_open[t], t
            stats.entries.append((t, 1))
        if 1 in fills and 2 not in fills and rsi[t] <= RSI_ENTER and t - r1_pos >= R2_GAP:
            e += rung_size(2)
            fills[2] = spy_open[t]
            stats.entries.append((t, 2))
        if reclaim[t] and 1 in fills and 2 in fills and 3 not in fills:
            e += rung_size(3)
            fills[3] = spy_open[t]
            stats.entries.append((t, 3))
        out.append(e)
    return out, stats


def portfolio_exposure(e: pd.Series, m: pd.DataFrame) -> pd.Series:
    """Daily returns of `e` SPY + (1 - e) SHV, rebalanced at the open; cost SWITCH_COST x |change in e| (vix_staged_spike.py).

    The overnight move is earned by the old weights, the open-to-close move by the new ones; the first session has
    no overnight and no cost.
    """
    old = e.shift(1)
    overnight = old * (m.open / m.close.shift(1) - 1) + (1 - old) * (m.open_shv / m.close_shv.shift(1) - 1)
    intraday = e * (m.close / m.open - 1) + (1 - e) * (m.close_shv / m.open_shv - 1)
    r = (1 + overnight) * (1 + intraday) * (1 - SWITCH_COST * (e - old).abs()) - 1
    r.iloc[0] = intraday.iloc[0]
    return r


def metrics(r: pd.Series, years: float) -> dict[str, float]:
    """Total return, CAGR, max drawdown, Sharpe (no risk-free) and Calmar of a daily return series (vix_exit_spike.py)."""
    level = (1 + r).cumprod()
    cagr, mdd = level.iloc[-1] ** (1 / years) - 1, (level / level.cummax() - 1).min()
    return {"total": level.iloc[-1] - 1, "cagr": cagr, "mdd": mdd, "sharpe": r.mean() / r.std() * np.sqrt(252), "calmar": cagr / -mdd}


def run_ladder(m: pd.DataFrame, fall: pd.Series, volatile: bool) -> tuple[pd.Series, LadderStats]:
    """The ladder over the whole loaded history (no session reads its own close: every input is shifted there)."""
    values, stats = ladder(
        fall.to_numpy(bool),
        rsi2(m["close"]).shift(1).to_numpy(float),
        reclaim(m["close"]).to_numpy(bool),
        m["close"].shift(1).to_numpy(float),
        m["open"].to_numpy(float),
        sigma20(m["close"]).to_numpy(float),
        volatile,
    )
    return pd.Series(values, index=m.index, dtype=float), stats


def episodes_in(m: pd.DataFrame, days: Sequence[date]) -> list[Episode]:
    """SPY swing falls (>= `FALL_THRESHOLD`) whose trough falls in `days`, from the whole history's closes."""
    return [ep for ep in zigzag(list(m.index), m["close"].tolist(), FALL_THRESHOLD) if days[0] <= ep.trough <= days[-1]]


def rung_summary(stats: LadderStats, lo: int, hi: int) -> str:
    """Placed rungs, false rungs, resets and the false share, for the rungs inside a window (positions `lo`..`hi`)."""
    entries = [t for t, _ in stats.entries if lo <= t <= hi]
    false = [t for t, _ in stats.false_rungs if lo <= t <= hi]
    resets = [t for t in stats.resets if lo <= t <= hi]
    rate = len(false) / len(entries) if entries else 0.0
    return f"{len(entries)} rungs, {len(false)} false ({rate:.1%}), {len(resets)} resets"


def report(mode: str) -> bool:
    """Run the `mode` window, print money / drift / trough / pass tables, and return whether an arm is a GO."""
    start, end = WINDOWS[mode]
    m = load()
    days = [d for d in m.index if start <= d <= end]
    if not days:
        raise SystemExit(f"{mode}: no sessions between {start} and {end}")
    lo, hi = int(m.index.get_loc(days[0])), int(m.index.get_loc(days[-1]))
    if lo < RegimeParameters().min_bars:
        raise SystemExit(f"{mode}: the window starts before the regime warm-up ({RegimeParameters().min_bars} sessions, 2003 data is loaded for it)")
    years = (days[-1] - days[0]).days / 365.25

    vix_fall = vix_alone_state(m)
    fall = vix_fall | bearish_state(m)
    e_a, stats_a = run_ladder(m, fall, volatile=False)
    e_b, stats_b = run_ladder(m, fall, volatile=True)
    exposures = {"SHV": pd.Series(0.0, index=m.index), "SPY": pd.Series(1.0, index=m.index), "VIX alone": 1 - vix_fall.astype(float), FALL_BASELINE: 1 - fall.astype(float), ARM_A: e_a, ARM_B: e_b}
    # weights come from the whole history; returns start at the window (first session: no overnight, no cost)
    rows = {name: metrics(portfolio_exposure(e.loc[days], m.loc[days]), years) for name, e in exposures.items()}

    print(f"\n{mode}: {days[0]} -> {days[-1]} ({len(days)} sessions, {years:.2f} years), fall state = in_market_fall OR regime -1")
    print(f"\n{'arm':<24} {'total':>9} {'cagr':>8} {'max dd':>8} {'sharpe':>7} {'calmar':>7} {'avg SPY':>8}")
    for name, met in rows.items():
        avg = exposures[name].loc[days].mean()
        print(f"{name:<24} {met['total']:>8.1%} {met['cagr']:>8.1%} {met['mdd']:>8.1%} {met['sharpe']:>7.2f} {met['calmar']:>7.2f} {avg:>8.1%}")
    print(f"rung stats -- Arm A: {rung_summary(stats_a, lo, hi)}; Arm B: {rung_summary(stats_b, lo, hi)}")

    if mode == "dev":
        published = [
            ("total", rows["VIX alone"]["total"], PUBLISHED_TOTAL, DRIFT_TOTAL),
            ("sharpe", rows["VIX alone"]["sharpe"], PUBLISHED_SHARPE, DRIFT_SHARPE),
            ("mdd", rows["VIX alone"]["mdd"], PUBLISHED_MDD, DRIFT_MDD),
        ]
        drift = [f"{label}: {got:+.3f} vs published {pub:+.3f} (tolerance {tol:.3f})" for label, got, pub, tol in published if abs(got - pub) > tol]
        if drift:
            print("\nDRIFT STOP: VIX alone does not reproduce the published vix_exit_spike row -- no pass flag is written.")
            for line in drift:
                print(f"  {line}")
            return False
        print("\nVIX alone reproduces the published vix_exit_spike row within drift tolerance.")

    troughs = episodes_in(m, days)
    lag_rows, medians = [], {}
    for arm, series in ((ARM_A, e_a), (ARM_B, e_b), (FALL_BASELINE, exposures[FALL_BASELINE])):
        lags = []
        for ep in troughs:
            pos = int(m.index.get_loc(ep.trough))
            hit = next((t for t in range(pos + 1, hi + 1) if series.iloc[t] >= 1.0 - 1e-9), None)  # Arm B sums capped rungs in floats
            lags.append(None if hit is None else hit - pos)
        medians[arm] = float(np.median([lag for lag in lags if lag is not None])) if any(lag is not None for lag in lags) else float("inf")
        lag_rows.append((arm, lags))
    print(f"\nTrough -> 100% SPY falls (>= {FALL_THRESHOLD:.0%}, sessions after the trough; median in brackets):")
    print(f"{'arm':<24} " + " ".join(f"{ep.trough.isoformat()[5:]:>7}" for ep in troughs))
    for arm, lags in lag_rows:
        cells = " ".join(f"{lag:>7}" if lag is not None else "  never" for lag in lags)
        print(f"{arm:<24} {cells}   median {medians[arm]:.0f}" if medians[arm] != float("inf") else f"{arm:<24} {cells}   median never")

    verdict = None
    print("\nPass bars (all five must hold):")
    for arm, stats in ((ARM_A, stats_a), (ARM_B, stats_b)):
        met, baseline = rows[arm], rows[FALL_BASELINE]
        entries = [t for t, _ in stats.entries if lo <= t <= hi]
        false = [t for t, _ in stats.false_rungs if lo <= t <= hi]
        rate = len(false) / len(entries) if entries else 0.0
        bars = [
            ("sharpe > fall-alone baseline", met["sharpe"], met["sharpe"] > baseline["sharpe"]),
            ("total > fall-alone baseline", met["total"], met["total"] > baseline["total"]),
            (f"max dd >= {MAX_DD_BAR:.0%}", met["mdd"], met["mdd"] >= MAX_DD_BAR),
            (f"median trough->100% lag <= {MAX_LAG} sessions", medians[arm], medians[arm] <= MAX_LAG),
            (f"false-rung rate <= {MAX_FALSE:.0%}", rate, rate <= MAX_FALSE),
        ]
        ok = all(holds for _, _, holds in bars)
        print(f"\n{arm} ({'GO' if ok else 'no GO'}):")
        for label, value, holds in bars:
            shown = f"{value:.0f}" if label.startswith("median") else (f"{value:.1%}" if label.startswith(("false", "max dd")) else f"{value:.2f}")
            print(
                f"  {'pass' if holds else 'FAIL'}  {label}: {shown} (baseline Sharpe {baseline['sharpe']:.2f}, total {baseline['total']:.1%})"
                if "fall-alone" in label
                else f"  {'pass' if holds else 'FAIL'}  {label}: {shown}"
            )
        if ok:
            verdict = arm if verdict is None or met["sharpe"] - rows[verdict]["sharpe"] >= 0.05 else verdict

    print(f"\nVerdict: {'GO -- ' + verdict if verdict else 'NO GO -- no arm clears the five bars'}")
    return verdict is not None


def check() -> None:
    """Synthetic assertions on the ladder, the cost model and the shifts; no network, no cache, no file written."""

    def expect(cond: bool, msg: str) -> None:
        if not cond:
            raise AssertionError(msg)

    def walk(
        fall: Sequence[bool],
        rsi: Sequence[float],
        reclaimed: Sequence[bool] | None = None,
        prev: Sequence[float] | None = None,
        opens: Sequence[float] | None = None,
        sigma: Sequence[float] | None = None,
        volatile: bool = False,
    ) -> tuple[list[float], LadderStats]:
        n = len(fall)
        return ladder(
            np.array(fall, bool),
            np.array(rsi, float),
            np.array(reclaimed if reclaimed is not None else [False] * n, bool),
            np.array(prev if prev is not None else [100.0] * n, float),
            np.array(opens if opens is not None else [100.0] * n, float),
            np.array(sigma if sigma is not None else [np.nan] * n, float),
            volatile,
        )

    def same(values: list[float], wanted: Sequence[float], label: str) -> None:
        expect(len(values) == len(wanted) and np.allclose(values, wanted, atol=1e-9), f"{label}: got {np.round(values, 6)}, wanted {np.round(wanted, 6)}")

    # 1 -- no fall: never leave SPY
    values, stats = walk([False] * 3, [50.0] * 3)
    same(values, [1.0, 1.0, 1.0], "no fall")
    expect(stats.entries == [], "no fall: no rung")

    # 2 -- R1 @2 / R2 @7 at gap 5 / R3 @8 on reclaim, out at the fall end; two dips with a short gap do nothing
    fall = [True] * 9 + [False]
    values, stats = walk(fall, [20, 20, 9, 20, 20, 20, 9, 9, 20, 20], [False] * 8 + [True, False])
    same(values, [0.0, 0.0, 0.15, 0.15, 0.15, 0.15, 0.15, 0.30, 0.50, 1.0], "rungs")
    expect(stats.entries == [(2, 1), (7, 2), (8, 3)], f"rungs: entries {stats.entries}")
    expect(stats.end_rungs == [9], f"rungs: end_rungs {stats.end_rungs}")

    # 3 -- the previous close under R1's fill resets: false R1, exposure 0, no fire that session, a fresh R1 later
    fall = [True] * 7 + [False]
    values, stats = walk(fall, [20, 20, 9, 9, 20, 9, 20, 20], prev=[100, 100, 100, 98, 100, 100, 100, 100])
    same(values, [0.0, 0.0, 0.15, 0.0, 0.0, 0.15, 0.15, 1.0], "reset")
    expect(stats.false_rungs == [(3, 1)] and stats.resets == [3], f"reset: false {stats.false_rungs}, resets {stats.resets}")
    expect(stats.entries == [(2, 1), (5, 1)], f"reset: entries {stats.entries}")

    # 4 -- after a reset `recovered` stays False until rsi2 > 10, so a rsi2 <= 10 session cannot re-buy
    values, stats = walk([True] * 6 + [False], [5.0] * 7, prev=[100, 100, 100, 98, 100, 100, 100])
    same(values, [0.15, 0.15, 0.15, 0.0, 0.0, 0.0, 1.0], "recovered")
    expect(stats.entries == [(0, 1)], f"recovered: entries {stats.entries}")

    # 5 -- R4 returns to 100% at the fall end even with no rung placed
    values, stats = walk([True, False], [20.0, 20.0])
    same(values, [0.0, 1.0], "empty ladder")
    expect(stats.entries == [] and stats.end_rungs == [1], f"empty ladder: {stats.entries}, {stats.end_rungs}")

    # 6 -- R3 alone (reclaim without R1/R2 held) fires nothing
    values, stats = walk([True] * 4 + [False], [20.0] * 5, [True, False, False, False, False])
    same(values, [0.0, 0.0, 0.0, 0.0, 1.0], "R3 gated")
    expect(stats.entries == [], "R3 gated: no rung")

    # 7 -- R2 and R3 may co-fire on one session (R1 + R2 + R3 held = 50%), still one decision at the open
    fall = [True] * 6 + [False]
    values, stats = walk(fall, [9, 20, 20, 20, 20, 9, 20], [False] * 5 + [True, False])
    same(values, [0.15, 0.15, 0.15, 0.15, 0.15, 0.50, 1.0], "co-fire")
    expect(stats.entries == [(0, 1), (5, 2), (5, 3)], f"co-fire: entries {stats.entries}")

    # 8 -- Arm B: nominal x 0.20 / sigma20, capped at the remaining exposure; non-finite or 0 sigma is nominal
    values, _ = walk([True, True, False], [9, 20, 20], sigma=[0.30, np.nan, np.nan], volatile=True)
    same(values, [0.10, 0.10, 1.0], "Arm B 0.30")
    values, _ = walk([True, True, False], [9, 20, 20], sigma=[np.nan, np.nan, np.nan], volatile=True)
    same(values, [0.15, 0.15, 1.0], "Arm B NaN sigma")
    values, _ = walk([True, True, False], [9, 20, 20], sigma=[0.0, 0.0, 0.0], volatile=True)
    same(values, [0.15, 0.15, 1.0], "Arm B zero sigma")
    values, _ = walk([True, True, False], [9, 20, 20], sigma=[0.01, 0.01, 0.01], volatile=True)
    same(values, [1.0, 1.0, 1.0], "Arm B capped by the remainder")

    # 9 -- flat prices: 1 -> 0.5 costs exactly SWITCH_COST x 0.5 (5 bp); the first session pays nothing
    flat = pd.DataFrame({"open": [100.0, 100.0], "close": [100.0, 100.0], "open_shv": [100.0, 100.0], "close_shv": [100.0, 100.0]})
    r = portfolio_exposure(pd.Series([1.0, 0.5]), flat)
    expect(r.iloc[0] == 0.0 and abs(r.iloc[1] + SWITCH_COST * 0.5) < 1e-12, f"cost: {r.tolist()}")

    # 10 -- no look-ahead: every shifted leg uses its future code's data one session late
    rng = np.random.default_rng(0)
    close = pd.Series(100.0 + np.cumsum(rng.normal(0.0, 1.0, 100)))
    bumped = close.copy()
    bumped.iloc[60] *= 1.20
    for name, fn in (("rsi2", rsi2), ("reclaim", reclaim), ("sigma20", sigma20)):
        before, after = fn(close).shift(1), fn(bumped).shift(1)
        # as float, the bool leg (reclaim) compares as 0/1 with the shift's NaN
        expect(np.array_equal(before.iloc[:61].to_numpy(float), after.iloc[:61].to_numpy(float), equal_nan=True), f"{name}: rows <= 60 moved with close(60)")
        expect(_any_change(before.iloc[61:], after.iloc[61:]), f"{name}: rows > 60 did not move with close(60)")

    # 11 -- the fall state replayed over closes so far: prefix[i] reads closes 0 .. i-1 only
    vix, vix3m, vixy = np.full(40, 15.0), np.full(40, 20.0), np.full(40, 50.0)

    def prefix(vix_leg: np.ndarray) -> list[bool]:
        return [False] + [in_market_fall(vix_leg[:i], vix3m[:i], vixy[:i]) for i in range(1, 40)]

    base = prefix(vix)
    spiked = vix.copy()
    spiked[20:30] = 40.0
    after = prefix(spiked)
    expect(base[:21] == after[:21], "fall prefix: rows 0 .. 20 moved with vix rows 20 .. 29")
    expect(base[21] != after[21], "fall prefix: a spike from index 20 is not picked up at prefix 21")

    print("check: all synthetic assertions pass")


def _any_change(a: pd.Series, b: pd.Series) -> bool:
    """True if two shifted legs differ anywhere (NaN compares as unequal, which is what a bumped session should do)."""
    return bool((a.to_numpy() != b.to_numpy()).any())


USAGE = """usage: uv run python scripts/regime/fall_reentry_ladder.py <check|dev|test>

  check  synthetic assertions on the ladder, the cost model and the shifts; no network, nothing written
  dev    2016-01-04 -> 2024-12-31: drift check against the published VIX-alone row, then the GO/NO GO verdict
  test   2008-01-02 -> 2015-12-31: the one-shot holdout, only after a dev GO (spent exactly once)
"""


def main() -> int:
    """Dispatch `check` / `dev` / `test`; exit 0 on GO, 1 on NO GO (or drift stop), 2 on a bad argument."""
    if len(sys.argv) != 2 or sys.argv[1] not in {"check", "dev", "test"}:
        print(USAGE)
        return 2
    mode = sys.argv[1]
    if mode == "check":
        check()
        return 0
    if mode == "test":
        if not DEV_PASS.exists():
            raise SystemExit(f"holdout spent once, only after a dev GO: {DEV_PASS} does not exist, run `dev` first")
        if TEST_DONE.exists():
            raise SystemExit(f"the holdout was already run ({TEST_DONE.read_text().strip()}); it is not spent twice")
        TEST_DONE.write_text(f"{date.today()}\n")  # written before the run: a crash still spends the holdout
        print(f"holdout spent today: {TEST_DONE} written before the run")
    go = report(mode)
    if mode == "dev" and go:
        DEV_PASS.write_text(f"{date.today()}\n")
    return 0 if go else 1


if __name__ == "__main__":
    sys.exit(main())
