"""Spike: three VIX-regime sleeves (SPY put credit spreads, RSI(2) dips, QQQ/RSP trend), alone and combined.

Design (rules fixed before running): docs/superpowers/specs/2026-11-29-vix-three-sleeves-spike-design.md

Run:
  uv run python scripts/regime/vix_three_sleeves_spike.py check   # self-checks on synthetic series (no network)
  uv run python scripts/regime/vix_three_sleeves_spike.py anchor [quotes.csv expiry]  # K_ATM / SKEW from one SPY put chain
  uv run python scripts/regime/vix_three_sleeves_spike.py run     # 2008 -> last session, once
  uv run python scripts/regime/vix_three_sleeves_spike.py real    # Sleeve A on real option bars from 2024 (Alpaca)
"""

import contextlib
import io
import math
import sys
import tempfile
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from trading_agent_framework.config.env import AlpacaCredentials
from trading_agent_framework.core.regime import regime_by_session
from trading_agent_framework.core.regime_scorecard import zigzag
from trading_agent_framework.utils.helpers import in_market_fall

REPO = Path(__file__).resolve().parents[2]
CACHE = REPO / "cache" / "regime"
DATA = CACHE / "three_sleeves_yahoo.parquet"
START, DOWNLOAD_FROM = date(2008, 1, 2), "2006-01-01"

# Option model: `anchor` on 29 SPY puts (2026-12-31 expiry, Tastytrade mids at the 2026-11-27 close; RMSE 0.13 vol points)
K_ATM: float | None = 0.8433
SKEW: float | None = -0.8873
Q, FLOOR = 0.013, 0.5
EXPIRY_TARGET, EXPIRY_MIN, EXPIRY_MAX = 38, 30, 45
ETFS = ("SPY", "QQQ", "RSP", "SSO")
CAPITAL = 100_000.0

# Sleeve A
SHORT_DELTA, RISK_FULL, RISK_CALM, RISK_CAP, IV_RANK_MIN = -0.16, 0.05, 0.025, 0.20, 0.25
STOP_MULT, TAKE_MULT, EXIT_DTE = 3.0, 0.5, 21
OPEN_COST, CLOSE_COST = 2 * (5 + 1.00 + 0.10), 2 * (5 + 0.10)  # $ per spread contract (two legs)

# Sleeves B and C
SLIPPAGE, LEVERAGE_FEE = 0.0005, 0.0095
RSI_ENTRY, RSI_EXIT, MAX_HELD, ATR_STOP = 10, 70, 5, 2.0
MOMENTUM, VOL_SESSIONS, VOL_MAX = 63, 20, 0.25

# Combined portfolio and scoring
WEIGHTS = (0.4, 0.3, 0.3)
KILL_ON, KILL_OFF = -0.10, -0.05
FALL, BEFORE, AFTER = 0.08, 20, 63
SLEEVES = ("A1", "A2", "B1", "B2", "B1-SSO", "B2-SSO", "C1", "C2")
COMBOS = {"P": (("A1", "B1", "C1"), False), "P+K": (("A1", "B1", "C1"), True), "R": (("A2", "B2", "C2"), False), "R+K": (("A2", "B2", "C2"), True)}
RUN_DONE = CACHE / "three_sleeves_run.done"


def load() -> pd.DataFrame:
    """Adjusted OHLC of the ETFs and ^VIX, ^VIX3M, ^IRX (percent), VIXY closes on SPY's sessions, cached once."""
    if not DATA.exists():
        import yfinance as yf

        raw = yf.download([*ETFS, "^VIX", "^VIX3M", "^IRX", "VIXY"], start=DOWNLOAD_FROM, progress=False, auto_adjust=True)
        out = {s: raw["Close"][s] for s in ETFS}
        out |= {f"{s}_open": raw["Open"][s] for s in ETFS}
        out |= {"SPY_high": raw["High"]["SPY"], "SPY_low": raw["Low"]["SPY"]}
        out |= {s.lstrip("^"): raw["Close"][s] for s in ("^VIX", "^VIX3M", "^IRX", "VIXY")}
        CACHE.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(out).to_parquet(DATA)
    df = pd.read_parquet(DATA).dropna(subset=["SPY"])
    series = ["VIX", "VIX3M", "IRX", "VIXY"]
    df[series] = df[series].ffill(limit=5)
    df.index = [d.date() for d in pd.to_datetime(df.index)]
    validate_gaps(df)
    return df


def validate_gaps(df: pd.DataFrame) -> None:
    """Fail on a VIX, VIX3M or IRX hole (longer than the 5-session fill) in the run: NaN must not read as CALM."""
    inside = df[df.index >= START][["VIX", "VIX3M", "IRX"]]
    holes = inside[inside.isna().any(axis=1)]
    if len(holes):
        raise ValueError(f"gap after {holes.index[0]}")


def regime(vix: float, vix3m: float) -> str:
    """The paper's three states; STRESS is checked first."""
    ratio = vix / vix3m
    if ratio > 1 or vix > 30:
        return "STRESS"
    if vix < 18 and ratio < 0.9:
        return "CALM"
    return "ELEVATED"


def _cdf(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def bs(spot: float, strike: float, sigma: float, years: float, rate: float, call: bool = False) -> tuple[float, float]:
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


def vol(spot: float, strike: float, vix: float, k_atm: float, skew: float) -> float:
    """Skewed IV: k_atm x VIX at the money, skew per unit of ln(K / S), floored at FLOOR x the ATM IV."""
    atm = k_atm * vix / 100
    return max(FLOOR * atm, atm + skew * math.log(strike / spot))


def put_strike(delta: float, spot: float, vix: float, years: float, rate: float, k_atm: float, skew: float) -> float:
    """The put strike whose model delta equals `delta` (a put's delta falls as the strike rises), by bisection."""
    lo, hi = 0.2 * spot, 2.0 * spot
    for _ in range(60):
        mid = (lo + hi) / 2
        if bs(spot, mid, vol(spot, mid, vix, k_atm, skew), years, rate)[1] > delta:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def spread_width(spot: float) -> int:
    """Spread width in points: 1.5% of spot, at least 1."""
    return max(1, round(0.015 * spot))


def spread_mid(spot: float, short_k: float, width: float, vix: float, years: float, rate: float, k_atm: float, skew: float) -> tuple[float, float]:
    """(mid, delta) of the long-premium view of a short put spread: short put minus the put `width` below it."""
    long_k = short_k - width
    short = bs(spot, short_k, vol(spot, short_k, vix, k_atm, skew), years, rate)
    long_ = bs(spot, long_k, vol(spot, long_k, vix, k_atm, skew), years, rate)
    return min(max(short[0] - long_[0], 0.0), float(width)), short[1] - long_[1]


def expiry_for(today: date) -> date:
    """The Friday closest to 38 calendar days out, within 30 to 45."""
    fridays = [today + timedelta(d) for d in range(EXPIRY_MIN, EXPIRY_MAX + 1) if (today + timedelta(d)).weekday() == 4]
    return min(fridays, key=lambda d: abs((d - today).days - EXPIRY_TARGET))


def real_expiry(friday: date, sessions: set[date]) -> date:
    """The listed expiry: the Thursday before when a Friday that is inside the data was no session."""
    if friday not in sessions and friday <= max(sessions):
        return friday - timedelta(1)
    return friday


def drive(gen) -> tuple[pd.DataFrame, dict]:
    """Run one sleeve alone at full size: its per-session return and exposure, and its trade counts."""
    rows = [next(gen)]
    while True:
        try:
            rows.append(gen.send(1.0))
        except StopIteration as done:
            frame = pd.DataFrame([r[1:] for r in rows], index=[r[0] for r in rows], columns=["ret", "exposure"])
            return frame, done.value


def run_sessions(df: pd.DataFrame, start: date = START) -> list[int]:
    """Positions in `df` of the sessions a sleeve trades; earlier rows only feed the lookbacks."""
    return [i for i, d in enumerate(df.index) if d >= start]


def sleeve_a(df: pd.DataFrame, variant: str, k_atm: float, skew: float, prices=None, grid: bool = False, start: date = START):
    """SPY put credit spreads (A1 paper, A2 also in STRESS once VIX is off its 5-day high).

    A generator yielding (date, return, SPY-equivalent exposure) per session and receiving the size scale that
    applies to that session's close decisions; returns the trade counts. `prices(day, short_k, long_k, expiry,
    entry)` replaces model spread values (None: no usable bar); `grid` rounds strikes to $1.
    """
    spy, vix, ratio_base, irx = df.SPY.to_numpy(), df.VIX.to_numpy(), df.VIX3M.to_numpy(), df.IRX.to_numpy()
    low, high = df.VIX.rolling(252, min_periods=2).min(), df.VIX.rolling(252, min_periods=2).max()
    rank = ((df.VIX - low) / (high - low)).fillna(0.0).to_numpy()
    vix_high5 = df.VIX.rolling(5, min_periods=1).max().to_numpy()
    days = list(df.index)
    cash, prev_equity, open_spreads = CAPITAL, CAPITAL, []
    counts = dict.fromkeys(("opened", "stop", "take", "dte", "skipped"), 0) | {"max_open_risk": 0.0}
    sessions = run_sessions(df, start)
    for n_session, i in enumerate(sessions):
        day, spot, rate = days[i], spy[i], irx[i] / 100
        if n_session:
            cash *= 1 + irx[sessions[n_session - 1]] / 100 / 252
        liability, delta_dollars, remaining = 0.0, 0.0, []
        for sp in open_spreads:
            years = (sp["expiry"] - day).days / 365
            mid, delta = spread_mid(spot, sp["short_k"], sp["width"], vix[i], years, rate, k_atm, skew)
            if prices is not None:
                real = prices(day, sp["short_k"], sp["short_k"] - sp["width"], sp["expiry"], False)
                mid = sp["last"] if real is None else min(max(real, 0.0), sp["width"])
            sp["last"] = mid
            delta_dollars += -sp["n"] * 100 * delta * spot  # held during this session, even if it exits at the close
            reason = "stop" if mid >= STOP_MULT * sp["sold"] else "take" if mid <= TAKE_MULT * sp["sold"] else "dte" if (sp["expiry"] - day).days <= EXIT_DTE else None
            if reason:
                cash -= sp["n"] * (100 * mid + CLOSE_COST)
                counts[reason] += 1
                continue
            remaining.append(sp)
            liability += sp["n"] * 100 * mid
        open_spreads = remaining
        equity = cash - liability
        scale = yield day, equity / prev_equity - 1, delta_dollars / equity
        prev_equity = equity

        new_week = i == 0 or days[i - 1].isocalendar()[:2] != day.isocalendar()[:2]
        if not new_week or i == 0:
            continue
        state, risk = regime(vix[i - 1], ratio_base[i - 1]), None
        if state == "ELEVATED" or (state == "STRESS" and variant == "A2" and vix[i - 1] < vix_high5[i - 1]):
            risk = RISK_FULL
        elif state == "CALM" and rank[i - 1] >= IV_RANK_MIN:
            risk = RISK_CALM
        if risk is None:
            continue
        expiry = expiry_for(day)
        if grid:
            expiry = real_expiry(expiry, set(days))
        years = (expiry - day).days / 365
        width = spread_width(spot)
        short_k = put_strike(SHORT_DELTA, spot, vix[i], years, rate, k_atm, skew)
        if grid:
            short_k = round(short_k)
        sold = spread_mid(spot, short_k, width, vix[i], years, rate, k_atm, skew)[0]
        if prices is not None:
            sold = prices(day, short_k, short_k - width, expiry, True)
        if sold is None or not 0 < sold < width:
            counts["skipped"] += 1
            continue
        open_risk = sum((sp["width"] - sp["sold"]) * 100 * sp["n"] for sp in open_spreads)
        budget = min(equity * risk * scale, equity * RISK_CAP * scale - open_risk)
        if budget <= 0:
            continue
        contracts = budget / ((width - sold) * 100)
        cash += contracts * (100 * sold - OPEN_COST)
        open_spreads.append({"short_k": short_k, "width": width, "expiry": expiry, "n": contracts, "sold": sold, "last": sold})
        counts["opened"] += 1
        counts["max_open_risk"] = max(counts["max_open_risk"], (open_risk + budget) / equity)
    return counts


def rsi2(close: pd.Series) -> pd.Series:
    """RSI(2), Wilder smoothing (exponential averages of gains and losses, alpha 1/2)."""
    change = close.diff()
    gain = change.clip(lower=0).ewm(alpha=0.5, adjust=False).mean()
    loss = (-change.clip(upper=0)).ewm(alpha=0.5, adjust=False).mean()
    return 100 - 100 / (1 + gain / loss)


def atr14(df: pd.DataFrame) -> pd.Series:
    """SPY's 14-session average true range, Wilder smoothing."""
    prev = df.SPY.shift()
    true_range = pd.concat([df.SPY_high - df.SPY_low, (df.SPY_high - prev).abs(), (df.SPY_low - prev).abs()], axis=1).max(axis=1)
    return true_range.ewm(alpha=1 / 14, adjust=False).mean()


def two_x(r: float, irx: float) -> float:
    """A synthetic 2x daily return: twice the asset, less financing and fee on the borrowed unit."""
    return 2 * r - (irx / 100 + LEVERAGE_FEE) / 252


def held_return(prev_close: float, open_: float, close: float, old_w: float, new_w: float, cash_r: float, cost: float = SLIPPAGE) -> float:
    """One session with a fill at the open: the old weight earns overnight, the new weight the day, the rest cash."""
    if old_w == new_w:
        return new_w * (close / prev_close - 1) + (1 - new_w) * cash_r
    moved = (1 + old_w * (open_ / prev_close - 1)) * (1 + new_w * (close / open_ - 1)) - 1
    return moved + (1 - new_w) * cash_r - cost * abs(new_w - old_w)


def sleeve_b(df: pd.DataFrame, variant: str):
    """RSI(2) dip buying (B1 with the RSP trend filter, B2 without; `-SSO` holds SSO). Same protocol as `sleeve_a`."""
    asset = "SSO" if variant.endswith("SSO") else "SPY"
    rsp_filter = variant.startswith("B1")
    rsi, atr = rsi2(df.SPY).to_numpy(), atr14(df).to_numpy()
    rsp_sma = df.RSP.rolling(200).mean().to_numpy()
    vix, vix3m, irx = df.VIX.to_numpy(), df.VIX3M.to_numpy(), df.IRX.to_numpy()
    vix_high5 = df.VIX.rolling(5, min_periods=1).max().to_numpy()
    spy, rsp, close, open_ = df.SPY.to_numpy(), df.RSP.to_numpy(), df[asset].to_numpy(), df[f"{asset}_open"].to_numpy()
    spy_open, days = df.SPY_open.to_numpy(), list(df.index)
    leverage = 2 if asset == "SSO" else 1
    counts = dict.fromkeys(("trades", "rsi_exit", "time_exit", "stop_exit"), 0)
    sessions = run_sessions(df)
    weight, target, entry, held, stop_level = 0.0, 0.0, False, 0, 0.0
    for k, i in enumerate(sessions):
        ret = 0.0
        if k:
            prev = sessions[k - 1]
            ret = held_return(close[prev], open_[i], close[i], weight, target, irx[prev] / 100 / 252)
            if entry and weight == 0 and target > 0:
                counts["trades"] += 1
                held, stop_level = 0, spy_open[i] - ATR_STOP * atr[prev]
            weight = target
        if weight > 0:
            held += 1
        scale = yield days[i], ret, weight * leverage

        exiting = False
        if weight > 0:
            reason = "rsi_exit" if rsi[i] > RSI_EXIT else "time_exit" if held >= MAX_HELD else "stop_exit" if spy[i] <= stop_level else None
            if reason:
                counts[reason] += 1
                entry, exiting = False, True
        if not entry and not exiting and weight == 0 and rsi[i] < RSI_ENTRY:
            stressed = regime(vix[i], vix3m[i]) == "STRESS"
            if (not rsp_filter or rsp[i] > rsp_sma[i]) and (not stressed or vix[i] < vix_high5[i]):
                entry = True
        target = scale if entry else 0.0
    return counts


def sleeve_c(df: pd.DataFrame, variant: str):
    """The stronger of QQQ and RSP behind a trend gate, 2x in CALM (C1 vol gate, C2 not-STRESS gate)."""
    names = ("QQQ", "RSP")
    momentum = {n: (df[n] / df[n].shift(MOMENTUM) - 1).to_numpy() for n in names}
    sma = {n: df[n].rolling(200).mean().to_numpy() for n in names}
    vol20 = {n: (df[n].pct_change().rolling(VOL_SESSIONS).std() * math.sqrt(252)).to_numpy() for n in names}
    close = {n: df[n].to_numpy() for n in names}
    open_ = {n: df[f"{n}_open"].to_numpy() for n in names}
    vix, vix3m, irx = df.VIX.to_numpy(), df.VIX3M.to_numpy(), df.IRX.to_numpy()
    days, sessions = list(df.index), run_sessions(df)
    counts = {"switches": 0}
    cash_pos = (None, 1, 0.0)  # (asset, leverage, weight)
    held, target = cash_pos, cash_pos
    for k, i in enumerate(sessions):
        ret = 0.0
        if k:
            prev = sessions[k - 1]
            cash_r = irx[prev] / 100 / 252
            if target == held:
                name, lev, w = held
                if name is None:
                    ret = cash_r
                else:
                    move = close[name][i] / close[name][prev] - 1
                    ret = w * (two_x(move, irx[prev]) if lev == 2 else move) + (1 - w) * cash_r
            else:
                (old, old_lev, old_w), (new, new_lev, new_w) = held, target
                overnight = old_w * old_lev * (open_[old][i] / close[old][prev] - 1) if old else 0.0
                day_move = new_w * new_lev * (close[new][i] / open_[new][i] - 1) if new else 0.0
                fee = new_w * (irx[prev] / 100 + LEVERAGE_FEE) / 252 if new_lev == 2 else 0.0
                turnover = abs(new_w - old_w) if (old, old_lev) == (new, new_lev) else old_w + new_w
                ret = (1 + overnight) * (1 + day_move) - 1 + (1 - new_w) * cash_r - fee - SLIPPAGE * turnover
                counts["switches"] += 1
                held = target
        name, lev, w = held
        scale = yield days[i], ret, w * lev

        leader = "QQQ" if momentum["QQQ"][i] >= momentum["RSP"][i] else "RSP"
        state = regime(vix[i], vix3m[i])
        gate = vol20[leader][i] < VOL_MAX if variant == "C1" else state != "STRESS"
        if close[leader][i] > sma[leader][i] and gate:
            target = (leader, 2 if state == "CALM" else 1, scale)
        else:
            target = cash_pos
    return counts


def sleeve(df: pd.DataFrame, name: str, k_atm: float, skew: float):
    """The generator of one named sleeve row."""
    if name.startswith("A"):
        return sleeve_a(df, name, k_atm, skew)
    return sleeve_b(df, name) if name.startswith("B") else sleeve_c(df, name)


def kill_states(equity: pd.Series) -> pd.Series:
    """Per close, whether the kill switch is on: from -10% below the running high until back above -5%."""
    on, states = False, []
    for drawdown in equity / equity.cummax() - 1:
        on = drawdown <= KILL_ON if not on else drawdown <= KILL_OFF
        states.append(bool(on))
    return pd.Series(states, index=equity.index)


def combined(df: pd.DataFrame, variants: tuple[str, str, str], kill: bool, k_atm: float, skew: float) -> pd.DataFrame:
    """40/30/30 of three sleeves run in lockstep, reset monthly; with `kill`, every sleeve halves after -10%."""
    gens = [sleeve(df, v, k_atm, skew) for v in variants]
    rows = [next(g) for g in gens]
    values, total, high, half, previous_month, out = list(WEIGHTS), 1.0, 1.0, False, None, []
    while True:
        day = rows[0][0]
        if previous_month is not None and day.month != previous_month:
            moved = [abs(w * sum(values) - v) for w, v in zip(WEIGHTS, values, strict=True)]
            equity = sum(values) - SLIPPAGE * (moved[1] + moved[2])
            values = [w * equity for w in WEIGHTS]
        previous_month = day.month
        values = [v * (1 + row[1]) for v, row in zip(values, rows, strict=True)]
        now = sum(values)
        exposure = sum(v * row[2] for v, row in zip(values, rows, strict=True)) / now
        out.append((day, now / total - 1, exposure, half))
        total, high = now, max(high, now)
        if kill:
            drawdown = total / high - 1
            half = drawdown <= KILL_ON if not half else drawdown <= KILL_OFF
        scale = 0.5 if half else 1.0
        try:
            rows = [g.send(scale) for g in gens]
        except StopIteration:
            break
    frame = pd.DataFrame([r[1:] for r in out], index=[r[0] for r in out], columns=["ret", "exposure", "half"])
    return frame


def metrics(r: pd.Series) -> dict[str, float]:
    """Total, CAGR, max DD, Sharpe (no risk-free) and worst calendar year of a daily return series."""
    level = (1 + r).cumprod()
    years = (r.index[-1] - r.index[0]).days / 365.25
    yearly = (1 + r).groupby([d.year for d in r.index]).prod() - 1
    return {
        "total": level.iloc[-1] - 1,
        "cagr": level.iloc[-1] ** (1 / years) - 1,
        "mdd": (level / level.cummax().clip(lower=1) - 1).min(),
        "sharpe": r.mean() / r.std() * np.sqrt(252),
        "worst_year": yearly.min(),
        "worst_year_at": int(yearly.idxmin()),
    }


def a_line(row: pd.DataFrame, spy_ret: pd.Series, cash_ret: pd.Series) -> pd.Series:
    """The constant SPY / T-bill mix with the row's average SPY-equivalent exposure."""
    w = row.exposure.mean()
    return w * spy_ret + (1 - w) * cash_ret


def windows(spy: pd.Series) -> list[dict]:
    """The 8% SPY falls, each widened to 20 sessions before its peak and 63 after its low, overlaps merged."""
    days = list(spy.index)
    spans = []
    for episode in zigzag(days, list(spy.to_numpy()), FALL):
        start, end = max(days.index(episode.peak) - BEFORE, 0), min(days.index(episode.trough) + AFTER, len(days) - 1)
        if spans and start <= spans[-1][1]:
            spans[-1] = [spans[-1][0], max(end, spans[-1][1]), spans[-1][2]]
        else:
            spans.append([start, end, days.index(episode.peak)])
    out = []
    for start, end, peak in spans:
        trough = start + int(np.argmin(spy.to_numpy()[start : end + 1]))
        out.append({"start": days[start], "peak": days[peak], "trough": days[trough], "end": days[end], "scored": trough + AFTER < len(days)})
    return out


def _span(ret: pd.Series, first: date, last: date) -> tuple[float, float]:
    """(compound return, max drawdown) over the sessions after `first` up to `last`, from a start level of 1."""
    level = (1 + ret[(ret.index > first) & (ret.index <= last)]).cumprod()
    return float(level.iloc[-1] - 1), float((level / level.cummax().clip(lower=1) - 1).min())


def score(ret: pd.Series, spy_ret: pd.Series, wins: list[dict]) -> dict:
    """Per window: return, drawdown and rebound capture vs SPY; the windows won and the calm-period return."""
    days = list(ret.index)
    per_window, won, rebounds = [], 0, []
    inside = pd.Series(False, index=ret.index)
    for w in wins:
        inside[(inside.index > w["start"]) & (inside.index <= w["end"])] = True
        r, mdd = _span(ret, w["start"], w["end"])
        spy_r, spy_mdd = _span(spy_ret, w["start"], w["end"])
        rebound = None
        if w["scored"]:
            after = days[days.index(w["trough"]) + AFTER]
            spy_after = _span(spy_ret, w["trough"], after)[0]
            rebound = _span(ret, w["trough"], after)[0] / spy_after if spy_after > 0 else float("nan")
            rebounds.append(rebound)
            won += r > spy_r and mdd > spy_mdd
        per_window.append({"window": w, "ret": r, "mdd": mdd, "spy_ret": spy_r, "spy_mdd": spy_mdd, "rebound": rebound})
    scored = sum(w["scored"] for w in wins)
    return {
        "windows": per_window,
        "won": int(won),
        "needed": math.ceil(2 / 3 * scored),
        "scored": scored,
        "median_rebound": float(np.nanmedian(rebounds)) if rebounds else float("nan"),
        "calm": float((1 + ret[~inside]).prod() - 1),
        "spy_calm": float((1 + spy_ret[~inside]).prod() - 1),
    }


def go(result: dict, total: float, a_total: float) -> bool:
    """The bar: enough windows won, median rebound capture at least half, and more return than the A line."""
    return result["won"] >= result["needed"] and result["median_rebound"] >= 0.5 and total > a_total


def regime_report(df: pd.DataFrame, wins: list[dict]) -> dict:
    """The paper's regime beside the framework's regime and `market_fall`, per window, and the 'enough' verdict."""
    days = list(df.index)
    first_vix3m = df.VIX3M.first_valid_index()
    base = df.loc[first_vix3m:]
    sessions = list(base.index)
    states = [regime(v, v3) for v, v3 in zip(base.VIX, base.VIX3M, strict=True)]
    paper = pd.Series([s == "STRESS" for s in states], index=sessions)
    readings = regime_by_session(sessions, list(base.SPY), list(base.VIX), list(base.VIX3M))
    # the reading of session j uses closes up to j - 1: shifted back one session to compare at the same close
    framework = pd.Series({sessions[j - 1]: readings[sessions[j]].regime == -1 for j in range(1, len(sessions)) if sessions[j] in readings})
    first_vixy = base.index.get_loc(base.VIXY.first_valid_index())
    vix, vix3m, vixy = base.VIX.to_numpy(), base.VIX3M.to_numpy(), base.VIXY.to_numpy()
    fall = pd.Series({sessions[j]: in_market_fall(vix[j - 249 : j + 1], vix3m[j - 249 : j + 1], vixy[j - 249 : j + 1]) for j in range(first_vixy + 250, len(sessions))})
    signals = {"paper STRESS": paper, "framework bearish": framework, "market_fall": fall}

    spy = df.SPY
    table = []
    for w in wins:
        row = {"peak": w["peak"], "trough": w["trough"]}
        peak_i, trough_i, end_i = days.index(w["peak"]), days.index(w["trough"]), days.index(w["end"])
        for name, flag in signals.items():
            if w["peak"] not in flag.index or w["end"] not in flag.index:
                row[name] = None
                continue
            on = [i for i in range(peak_i + 1, trough_i + 1) if flag.get(days[i], False)]
            after = [i for i in range(trough_i, end_i + 1) if flag.get(days[i], False)]
            row[name] = {
                "first": on[0] - peak_i if on else trough_i - peak_i + 1,
                "first_spy": spy.iloc[on[0]] / spy.iloc[peak_i] - 1 if on else None,
                "never": not on,
                "last": after[-1] - trough_i if after else 0,
                "last_spy": spy.iloc[after[-1]] / spy.iloc[trough_i] - 1 if after else 0.0,
            }
        table.append(row)
    both = [r for r in table if all(r[name] for name in signals)]
    medians = {name: {k: float(np.median([r[name][k] for r in both])) for k in ("first", "last")} for name in signals} if both else {}
    enough = bool(both) and medians["paper STRESS"]["first"] <= medians["framework bearish"]["first"] and medians["paper STRESS"]["last"] <= medians["framework bearish"]["last"]
    run = [s for s in sessions if s >= START]
    run_states = [states[sessions.index(s)] for s in run]
    flips = sum(a != b for a, b in zip(run_states[:-1], run_states[1:], strict=True))
    return {
        "shares": {s: run_states.count(s) / len(run_states) for s in ("CALM", "ELEVATED", "STRESS")},
        "flips_per_year": flips / ((run[-1] - run[0]).days / 365.25),
        "table": table,
        "compared": len(both),
        "medians": medians,
        "enough": enough,
    }


def _pct(x: float | None) -> str:
    return "n/a" if x is None or x != x else f"{x * 100:+.1f}%"


def run_mode() -> None:
    """Every row on 2008 to the last session, once: full period, windows, GO per row, regime report."""
    if RUN_DONE.exists():
        sys.exit(f"already run ({RUN_DONE}); the rules are frozen")
    if K_ATM is None or SKEW is None:
        sys.exit("run `anchor` first and set K_ATM and SKEW")
    df = load()
    rows, counts = {}, {}
    for name in SLEEVES:
        rows[name], counts[name] = drive(sleeve(df, name, K_ATM, SKEW))
    for name, (variants, kill) in COMBOS.items():
        rows[name] = combined(df, variants, kill, K_ATM, SKEW)
    index = rows["A1"].index
    spy_ret = df.SPY.pct_change().reindex(index)
    spy_ret.iloc[0] = 0.0
    cash_ret = (df.IRX.shift(1) / 100 / 252).reindex(index)
    cash_ret.iloc[0] = 0.0
    spy = df.SPY.reindex(index)
    wins = windows(spy)
    last = index[-1]
    report = regime_report(df, wins)
    lines = {name: a_line(r, spy_ret, cash_ret) for name, r in rows.items()}
    RUN_DONE.parent.mkdir(parents=True, exist_ok=True)
    RUN_DONE.write_text(f"run through {last}\n")  # before any result is shown: the rules are frozen from here
    print(f"run {index[0]} -> {last}: {len(wins)} windows, {sum(w['scored'] for w in wins)} scored; K_ATM {K_ATM} SKEW {SKEW}")

    results = {}
    print("\n== full period ==")
    print(f"{'row':10}{'total':>10}{'CAGR':>8}{'maxDD':>8}{'Sharpe':>8}{'worst yr':>16}{'expo':>7}{'A total':>10}{'A maxDD':>9}")
    for name, ret in [("SPY", spy_ret), ("T-bills", cash_ret)] + [(n, r.ret) for n, r in rows.items()]:
        m = metrics(ret)
        extra = ""
        if name in rows:
            line = metrics(lines[name])
            results[name] = {"score": score(ret, spy_ret, wins), "m": m, "a": line}
            extra = f"{rows[name].exposure.mean():>7.2f}{_pct(line['total']):>10}{_pct(line['mdd']):>9}"
        print(f"{name:10}{_pct(m['total']):>10}{_pct(m['cagr']):>8}{_pct(m['mdd']):>8}{m['sharpe']:>8.2f}{_pct(m['worst_year']) + ' (' + str(m['worst_year_at']) + ')':>16}{extra}")

    print("\n== bar ==")
    for name, r in results.items():
        s = r["score"]
        verdict = go(s, r["m"]["total"], r["a"]["total"])
        line = f"{name:10} won {s['won']}/{s['scored']} (need {s['needed']}), median rebound {s['median_rebound']:.0%}"
        line += f", vs A line {_pct(r['m']['total'] - r['a']['total'])}, calm {_pct(s['calm'])} (SPY {_pct(s['spy_calm'])})"
        print(f"{line} -> {'GO' if verdict else 'NO'}")

    print("\n== windows: return / max DD inside, rebound capture 63 sessions after the low ==")
    for j, w in enumerate(wins):
        first = results["A1"]["score"]["windows"][j]
        print(f"\n{w['start']} .. {w['end']} (peak {w['peak']}, low {w['trough']}){'' if w['scored'] else ' NOT SCORED'}: SPY {_pct(first['spy_ret'])} / {_pct(first['spy_mdd'])}")
        for name, r in results.items():
            x = r["score"]["windows"][j]
            capture = "n/a" if x["rebound"] is None else f"{x['rebound']:.0%}"
            print(f"  {name:10}{_pct(x['ret']):>9}{_pct(x['mdd']):>9}{capture:>8}{'  won' if w['scored'] and x['ret'] > x['spy_ret'] and x['mdd'] > x['spy_mdd'] else ''}")

    print("\n== trade counts ==")
    for name, c in counts.items():
        print(f"{name:10}{c}")
    for name in ("P+K", "R+K"):
        print(f"{name:10}sessions at half size: {int(rows[name].half.sum())} of {len(rows[name])}")

    print("\n== regime ==")
    print({k: f"{v:.0%}" for k, v in report["shares"].items()}, f"flips per year {report['flips_per_year']:.1f}")
    for row in report["table"]:
        cells = []
        for name in ("paper STRESS", "framework bearish", "market_fall"):
            x = row[name]
            cells.append(f"{name}: n/a" if x is None else f"{name}: in +{x['first']}s ({'never' if x['never'] else _pct(x['first_spy'])}), out +{x['last']}s ({_pct(x['last_spy'])})")
        print(f"peak {row['peak']} low {row['trough']} | " + " | ".join(cells))
    print(f"compared windows: {report['compared']}; medians (sessions): {report['medians']}")
    print(f"paper regime enough: {'YES' if report['enough'] else 'NO'}")


def implied_vol(price: float, spot: float, strike: float, years: float, rate: float) -> float:
    """The volatility at which a put is worth `price`, by bisection (a put's value rises with volatility)."""
    lo, hi = 0.01, 3.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if bs(spot, strike, mid, years, rate)[0] < price:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def option_client():
    """Alpaca's option data client on the `ALPACA_DATA_API_*` credentials."""
    from alpaca.data.historical.option import OptionHistoricalDataClient

    credentials = AlpacaCredentials.for_data()
    return OptionHistoricalDataClient(credentials.api_key, credentials.api_secret)


def fit_smile(mids: dict[float, float], spot: float, vix: float, rate: float, years: float) -> tuple[float, float, float, float]:
    """(K_ATM, SKEW, ATM IV, RMSE): a line of the puts' implied vols in log-moneyness."""
    strikes = np.array(sorted(mids))
    ivs = np.array([implied_vol(mids[k], spot, k, years, rate) for k in strikes])
    skew, intercept = np.polyfit(np.log(strikes / spot), ivs, 1)
    rmse = float(np.sqrt(np.mean((intercept + skew * np.log(strikes / spot) - ivs) ** 2)))
    return float(intercept / (vix / 100)), float(skew), float(intercept), rmse


def alpaca_mids(spot: float, expiry: date) -> dict[float, float]:
    """Bid/ask mids of the OPRA SPY put chain from 80% of spot to spot."""
    from alpaca.data.enums import OptionsFeed
    from alpaca.data.requests import OptionChainRequest

    request = OptionChainRequest(
        underlying_symbol="SPY",
        feed=OptionsFeed.OPRA,
        type="put",
        expiration_date=expiry,
        strike_price_gte=0.8 * spot,
        strike_price_lte=spot,
    )
    mids = {}
    for symbol, snapshot in option_client().get_option_chain(request).items():
        quote = snapshot.latest_quote
        if quote and quote.bid_price > 0 and quote.ask_price > 0:
            mids[int(symbol[-8:]) / 1000] = (quote.bid_price + quote.ask_price) / 2
    return mids


def csv_mids(path: Path) -> dict[float, float]:
    """Bid/ask mids from a saved quote file (columns strike, bid, ask; `#` lines are notes)."""
    quotes = pd.read_csv(path, comment="#")
    return {float(r.strike): (r.bid + r.ask) / 2 for r in quotes.itertuples() if r.bid > 0 and r.ask > 0}


def anchor_mode(quotes: Path | None = None, expiry: date | None = None) -> None:
    """Fit K_ATM and SKEW to one SPY put chain (a quote file, else Alpaca's OPRA feed) and print the fit error."""
    df = load()
    session = df.index[-1]
    spot, vix, rate = float(df.SPY.iloc[-1]), float(df.VIX.iloc[-1]), float(df.IRX.iloc[-1]) / 100
    expiry = expiry or expiry_for(session)
    mids = csv_mids(quotes) if quotes else alpaca_mids(spot, expiry)
    if len(mids) < 10:
        sys.exit(f"only {len(mids)} usable quotes in the {expiry} chain")
    years = (expiry - session).days / 365
    k_atm, skew, atm_iv, rmse = fit_smile(mids, spot, vix, rate, years)
    strikes = np.array(sorted(mids))
    print(f"session {session} (SPY {spot:.2f}, VIX {vix:.2f}, IRX {rate:.4f}), expiry {expiry}, {len(strikes)} puts {strikes[0]:.0f}-{strikes[-1]:.0f}, quotes from {quotes or 'Alpaca OPRA'}")
    print(f"K_ATM = {k_atm:.4f}  SKEW = {skew:.4f}  (ATM IV {atm_iv:.4f}, RMSE {rmse * 100:.2f} vol points)")
    target = put_strike(SHORT_DELTA, spot, vix, years, rate, k_atm, skew)
    listed = float(strikes[np.argmin(abs(strikes - target))])
    model = bs(spot, listed, vol(spot, listed, vix, k_atm, skew), years, rate)[0]
    print(f"16-delta put {listed:.0f}: model {model:.2f}, mid {mids[listed]:.2f}")


REAL_START, CREDIT_GATE = date(2024, 2, 1), 0.80
OPTION_CACHE = CACHE / "three_sleeves_options"


def occ(expiry: date, strike: float) -> str:
    """The OCC symbol of a SPY put."""
    return f"SPY{expiry:%y%m%d}P{round(strike * 1000):08d}"


def option_bars(symbols: list[str], start: date, end: date) -> dict[str, pd.Series]:
    """Daily bar closes per option contract by session date, cached per contract; a contract without bars is empty."""
    from alpaca.data.models import BarSet
    from alpaca.data.requests import OptionBarsRequest
    from alpaca.data.timeframe import TimeFrame

    out, missing = {}, []
    for symbol in symbols:
        path = OPTION_CACHE / f"{symbol}_{start}_{end}.pkl"
        if path.exists():
            out[symbol] = pd.read_pickle(path)
        else:
            missing.append(symbol)
    if missing:
        eastern = ZoneInfo("America/New_York")
        request = OptionBarsRequest(
            symbol_or_symbols=missing,
            timeframe=TimeFrame.Day,
            start=datetime.combine(start, time.min, tzinfo=eastern),
            end=datetime.combine(end, time.max, tzinfo=eastern),
        )
        result = option_client().get_option_bars(request)
        assert isinstance(result, BarSet)
        OPTION_CACHE.mkdir(parents=True, exist_ok=True)
        for symbol in missing:
            bars = result.data.get(symbol, [])
            out[symbol] = pd.Series({b.timestamp.astimezone(eastern).date(): float(b.close) for b in bars}, dtype=float)
            out[symbol].to_pickle(OPTION_CACHE / f"{symbol}_{start}_{end}.pkl")
    return out


def real_prices(lookup):
    """`sleeve_a`'s `prices` from `lookup(symbol) -> closes`: None at entry unless both legs traded that day."""

    def prices(day: date, short_k: float, long_k: float, expiry: date, entry: bool) -> float | None:
        legs = []
        for strike in (short_k, long_k):
            closes = lookup(occ(expiry, strike))
            seen = closes[closes.index <= day] if len(closes) else closes
            if not len(seen) or (entry and seen.index[-1] != day):
                return None
            legs.append(float(seen.iloc[-1]))
        return legs[0] - legs[1]

    return prices


def model_twin(df: pd.DataFrame, market, k_atm: float, skew: float):
    """Model-price `prices` that refuses the entries `market` could not trade, so both runs hold the same ones."""

    def prices(day: date, short_k: float, long_k: float, expiry: date, entry: bool) -> float | None:
        if entry:
            traded = market(day, short_k, long_k, expiry, True)
            if traded is None or not 0 < traded < short_k - long_k:
                return None
        i = df.index.get_loc(day)
        years, rate = (expiry - day).days / 365, df.IRX.iloc[i] / 100
        return spread_mid(df.SPY.iloc[i], short_k, short_k - long_k, df.VIX.iloc[i], years, rate, k_atm, skew)[0]

    return prices


def credit_ratios(entries: list[dict]) -> pd.DataFrame:
    """Real / model credit (and the regime) of the entries a spread could be opened on."""
    rows = [{"ratio": e["real"] / e["model"], "state": e["state"]} for e in entries if e["real"] is not None and 0 < e["real"] < e["width"]]
    return pd.DataFrame(rows, columns=["ratio", "state"])


def real_mode() -> None:
    """A1 and A2 from 2024-02 on real option bar closes vs the same rounded contracts at model prices."""
    if K_ATM is None or SKEW is None:
        sys.exit("run `anchor` first and set K_ATM and SKEW")
    df = load()
    last = df.index[-1]
    cache: dict[str, pd.Series] = {}

    def lookup(symbol: str) -> pd.Series:
        if symbol not in cache:
            cache.update(option_bars([symbol], REAL_START - timedelta(60), last))
        return cache[symbol]

    market = real_prices(lookup)
    entries: dict[tuple, dict] = {}

    def recorded(day: date, short_k: float, long_k: float, expiry: date, entry: bool) -> float | None:
        value = market(day, short_k, long_k, expiry, entry)
        if entry:
            i = df.index.get_loc(day)
            years, rate = (expiry - day).days / 365, df.IRX.iloc[i] / 100
            model = spread_mid(df.SPY.iloc[i], short_k, short_k - long_k, df.VIX.iloc[i], years, rate, K_ATM, SKEW)[0]
            state = regime(df.VIX.iloc[i - 1], df.VIX3M.iloc[i - 1])
            entries[(day, short_k, long_k, expiry)] = {"real": value, "model": model, "width": short_k - long_k, "state": state}
        return value

    for variant in ("A1", "A2"):
        print(f"\n== {variant} from {REAL_START} to {last} ==")
        for label, prices in (("real", recorded), ("model", model_twin(df, market, K_ATM, SKEW))):
            out, counts = drive(sleeve_a(df, variant, K_ATM, SKEW, prices=prices, grid=True, start=REAL_START))
            m = metrics(out.ret)
            print(f"{label:6} total {_pct(m['total'])}, max DD {_pct(m['mdd'])}, Sharpe {m['sharpe']:.2f}, {counts}")

    ratios = credit_ratios(list(entries.values()))
    if not len(ratios):
        sys.exit(f"no entry could be priced ({len(entries)} attempted): the real-bar gate cannot be judged")
    print(f"\n== entry credit real / model ({len(ratios)} of {len(entries)} attempted entries priced) ==")
    for name, group in [("all", ratios)] + list(ratios.groupby("state")):
        quartiles = group.ratio.quantile([0.25, 0.5, 0.75])
        print(f"{name:9} n={len(group):3}  q25 {quartiles[0.25]:.2f}  median {quartiles[0.5]:.2f}  q75 {quartiles[0.75]:.2f}")
    median = float(ratios.ratio.median())
    gate = "GO rows with Sleeve A are GO, unconfirmed" if median < CREDIT_GATE else "gate passed"
    print(f"median real/model credit {median:.2f} (gate {CREDIT_GATE}): {gate}")


def check_frame(spy: list[float], vix: float | list[float] = 20.0, vix3m: float | list[float] = 23.0) -> pd.DataFrame:
    """A synthetic daily frame: every ETF follows `spy`, opens equal the previous close, IRX is 4%."""
    n = len(spy)
    sessions = [d.date() for d in pd.bdate_range("2019-01-02", periods=n)]
    close = pd.Series(spy, index=sessions, dtype=float)
    opens = close.shift(1).fillna(close.iloc[0])
    df = pd.DataFrame(index=sessions)
    for name in ("SPY", "QQQ", "RSP", "SSO"):
        df[name], df[f"{name}_open"] = close, opens
    df["SPY_high"], df["SPY_low"] = np.maximum(close, opens), np.minimum(close, opens)
    df["VIX"], df["VIX3M"], df["IRX"], df["VIXY"] = vix, vix3m, 4.0, 20.0
    return df


def check_regime() -> None:
    """The three states and the STRESS-first order."""
    assert regime(25, 24) == "STRESS" and regime(31, 35) == "STRESS"
    assert regime(15, 17.5) == "CALM"
    assert regime(17, 18) == "ELEVATED" and regime(22, 25) == "ELEVATED"


def check_spread() -> None:
    """Spread value within [0, width], falling as spot rises; the strike search hits delta -0.16."""
    years, rate, k_atm, skew = 38 / 365, 0.04, 0.9, -1.0
    for spot in range(400, 801, 50):
        short_k = put_strike(-0.16, spot, 20, years, rate, k_atm, skew)
        width = spread_width(spot)
        value, _ = spread_mid(spot, short_k, width, 20, years, rate, k_atm, skew)
        higher, _ = spread_mid(spot * 1.05, short_k, width, 20, years, rate, k_atm, skew)
        assert 0 <= value <= width and higher < value, (spot, value, higher)
        delta = bs(spot, short_k, vol(spot, short_k, 20, k_atm, skew), years, rate)[1]
        assert abs(delta + 0.16) < 1e-3, delta
    assert spread_width(30) == 1


def check_expiry() -> None:
    """The expiry is the Friday nearest 38 days, inside 30 to 45."""
    today = date(2026, 11, 27)
    expiry = expiry_for(today)
    days = (expiry - today).days
    assert expiry.weekday() == 4 and 30 <= days <= 45
    assert all(abs(days - 38) <= abs(d - 38) for d in range(30, 46) if (today + timedelta(d)).weekday() == 4)


def check_gap() -> None:
    """A 5-session VIX3M hole is filled; a 6-session one raises."""
    df = check_frame([100.0] * 40)
    df.iloc[10:15, df.columns.get_loc("VIX3M")] = np.nan
    validate_gaps(df.ffill(limit=5))
    df = check_frame([100.0] * 40)
    df.iloc[10:16, df.columns.get_loc("VIX3M")] = np.nan
    try:
        validate_gaps(df.ffill(limit=5))
    except ValueError:
        return
    raise AssertionError("a 6-session VIX3M gap must raise")


def check_sleeve_a() -> None:
    """Take-profit on a calm tape, nothing in STRESS (A1 = T-bills), the stop on a slide, and no look-ahead."""
    calm = check_frame([500.0 * 1.002**i for i in range(300)])
    out, counts = drive(sleeve_a(calm, "A1", 0.9, -1.0))
    assert counts["take"] > 0 and counts["stop"] == 0, counts
    assert 0 < counts["max_open_risk"] <= 0.2 + 1e-9, counts
    assert out.exposure.max() > 0

    stressed = check_frame([500.0] * 300, vix=40.0, vix3m=35.0)
    out, counts = drive(sleeve_a(stressed, "A1", 0.9, -1.0))
    assert counts["opened"] == 0
    total = (1 + out.ret).prod() - 1
    assert abs(total - ((1 + 0.04 / 252) ** 299 - 1)) < 1e-12, total
    assert drive(sleeve_a(stressed, "A2", 0.9, -1.0))[1]["opened"] == 0  # VIX never below its 5-day high

    slide = [500.0] * 12 + [500.0 * 0.985**i for i in range(1, 21)] + [370.0] * 20
    assert drive(sleeve_a(check_frame(slide), "A1", 0.9, -1.0))[1]["stop"] >= 1

    altered = calm.copy()
    altered.iloc[201:, altered.columns.get_loc("SPY")] *= 2
    first = drive(sleeve_a(calm, "A1", 0.9, -1.0))[0].ret.iloc[:201]
    second = drive(sleeve_a(altered, "A1", 0.9, -1.0))[0].ret.iloc[:201]
    assert (first == second).all()


def check_real_expiry() -> None:
    """A Friday holiday moves the expiry to the Thursday; a future Friday beyond the data stays."""
    sessions = {date(2025, 4, 17), date(2025, 4, 21)}
    assert real_expiry(date(2025, 4, 18), sessions) == date(2025, 4, 17)
    assert real_expiry(date(2025, 4, 25), sessions) == date(2025, 4, 25)


def check_held_return() -> None:
    """The overnight move is the old holding's, the day move the new one's, and a trade costs 5 bps a side."""
    assert abs(held_return(100, 102, 101, 1, 0, 0, cost=0) - 0.02) < 1e-12
    assert abs(held_return(100, 102, 103, 0, 1, 0, cost=0) - (103 / 102 - 1)) < 1e-12
    assert abs(held_return(100, 100, 100, 0, 1, 0) + 0.0005) < 1e-12
    assert abs(two_x(0.01, 0.0) - (0.02 - 0.0095 / 252)) < 1e-15


def dip_path(after: list[float]) -> list[float]:
    """260 sessions up 0.5% a day, two 2% down days (RSI(2) < 10 at the second close), then the given daily returns."""
    prices = [100.0 * 1.005**i for i in range(260)]
    for r in [-0.02] * 2 + after:
        prices.append(prices[-1] * (1 + r))
    return prices


def check_sleeve_b() -> None:
    """Entry on a deep RSI(2) dip, each exit rule, and B1's RSP filter."""
    for after, rule in (([0.04] * 10, "rsi_exit"), ([-0.03] * 10, "stop_exit"), ([0.0] * 10, "time_exit")):
        out, counts = drive(sleeve_b(check_frame(dip_path(after)), "B2"))
        assert counts["trades"] >= 1 and counts[rule] >= 1, (rule, counts)
        assert out.exposure.max() == 1.0
    weak = check_frame(dip_path([0.04] * 10))
    weak["RSP"] = [100.0 * 0.999**i for i in range(len(weak))]
    weak["RSP_open"] = weak["RSP"]
    assert drive(sleeve_b(weak, "B1"))[1]["trades"] == 0
    assert drive(sleeve_b(weak, "B2"))[1]["trades"] >= 1
    assert drive(sleeve_b(check_frame(dip_path([0.04] * 10)), "B2-SSO"))[0].exposure.max() == 2.0


def trend_path(daily_noise: float) -> list[float]:
    """300 sessions drifting up 0.1% a day with alternating noise."""
    price, out = 100.0, []
    for i in range(300):
        price *= 1 + 0.001 + (daily_noise if i % 2 else -daily_noise)
        out.append(price)
    return out


def check_sleeve_c() -> None:
    """2x only in CALM, the vol gate keeps C1 out in a noisy trend while C2 holds."""
    calm = drive(sleeve_c(check_frame(trend_path(0.0063), 15.0, 18.0), "C1"))[0]
    elevated = drive(sleeve_c(check_frame(trend_path(0.0063), 25.0, 28.0), "C1"))[0]
    assert calm.exposure.iloc[-1] == 2.0 and elevated.exposure.iloc[-1] == 1.0
    noisy = check_frame(trend_path(0.025), 25.0, 28.0)
    assert drive(sleeve_c(noisy, "C1"))[0].exposure.iloc[-1] == 0.0
    assert drive(sleeve_c(noisy, "C2"))[0].exposure.iloc[-1] == 1.0
    stressed = drive(sleeve_c(check_frame(trend_path(0.0063), 40.0, 35.0), "C2"))[0]
    assert abs((1 + stressed.ret).prod() - (1 + 0.04 / 252) ** 299) < 1e-12


def check_kill_switch() -> None:
    """On at -10% from the high, off only once the drawdown is back under 5%."""
    equity = pd.Series([100, 90.1, 89.9, 91, 94, 95.1])
    assert list(kill_states(equity)) == [False, False, True, True, True, False]


def falls_path(tail: int) -> pd.Series:
    """Two 10% falls 30 sessions apart, then `tail` flat sessions."""
    drop, up = [100 - 2 * i for i in range(1, 6)], [90 + 2 * i for i in range(1, 6)]
    values = [100.0] * 100 + drop + up + [100.0] * 20 + drop + up + [100.0] * tail
    return check_frame(values).SPY


def check_windows_and_score() -> None:
    """Close falls merge into one window; an unfinished one is reported, not scored; a SPY copy never wins."""
    spy = falls_path(200)
    wins = windows(spy)
    assert len(wins) == 1 and wins[0]["scored"], wins
    rets = spy.pct_change().fillna(0)
    result = score(rets, rets, wins)
    assert result["won"] == 0 and result["median_rebound"] == 1.0 and result["needed"] == 1, result

    short = falls_path(10)
    wins = windows(short)
    assert not wins[0]["scored"]
    rets = short.pct_change().fillna(0)
    assert score(rets, rets, wins)["needed"] == 0


def check_combined_never_trading() -> None:
    """With no sleeve ever trading, the combined portfolio is T-bills."""
    flat = check_frame([500.0] * 300, vix=40.0, vix3m=35.0)
    for kill in (False, True):
        out = combined(flat, ("A1", "B1", "C1"), kill, 0.9, -1.0)
        assert abs((1 + out.ret).prod() - (1 + 0.04 / 252) ** 299) < 1e-9


def check_run_smoke() -> None:
    """`run_mode` end to end on 1300 synthetic sessions with falls: it must not crash after the guard-free rows."""
    n = 1300
    rng = np.random.default_rng(1)
    path = 300 * np.cumprod(1 + rng.normal(0.0005, 0.012, n))
    path[600:625] *= np.linspace(1, 0.82, 25)
    path[625:] *= 0.82
    vix = np.clip(18 + rng.normal(0, 3, n).cumsum() % 20, 12, 45)
    frame = check_frame(list(path), list(vix), list(vix * rng.uniform(0.95, 1.15, n)))
    saved = {k: globals()[k] for k in ("load", "K_ATM", "SKEW", "RUN_DONE")}
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()) as out:
        globals().update(load=lambda: frame, K_ATM=0.9, SKEW=-1.0, RUN_DONE=Path(tmp) / "done")
        try:
            run_mode()
            assert globals()["RUN_DONE"].exists()
        finally:
            globals().update(saved)
    text = out.getvalue()
    assert "== bar ==" in text and "paper regime enough" in text and "R+K" in text


def check_implied_vol() -> None:
    """The solver recovers the volatility that priced a put."""
    years = 38 / 365
    assert abs(implied_vol(bs(600, 570, 0.22, years, 0.04)[0], 600, 570, years, 0.04) - 0.22) < 1e-6


def check_real_prices() -> None:
    """OCC symbols; an entry with a leg missing is skipped; a mark carries each leg's previous close."""
    expiry = date(2025, 4, 17)
    assert occ(expiry, 520.0) == "SPY250417P00520000"
    first, second = date(2025, 3, 10), date(2025, 3, 11)
    bars = {occ(expiry, 500): pd.Series({first: 3.0, second: 3.5}), occ(expiry, 490): pd.Series({first: 2.0})}
    prices = real_prices(lambda symbol: bars.get(symbol, pd.Series(dtype=float)))
    assert prices(first, 500, 490, expiry, True) == 1.0
    assert prices(second, 500, 490, expiry, True) is None
    assert prices(second, 500, 490, expiry, False) == 1.5
    assert prices(date(2025, 3, 7), 500, 490, expiry, False) is None
    calm = check_frame([500.0 * 1.002**i for i in range(60)])
    counts = drive(sleeve_a(calm, "A1", 0.9, -1.0, prices=lambda *_: None, grid=True))[1]
    assert counts["opened"] == 0 and counts["skipped"] > 0, counts
    late = drive(sleeve_a(calm, "A1", 0.9, -1.0, start=calm.index[30]))[0]
    assert late.index[0] == calm.index[30]


def check_fit_smile() -> None:
    """Quotes priced by the model give its K_ATM and SKEW back."""
    years = 34 / 365
    mids = {k: bs(728.0, k, vol(728.0, k, 20.0, 0.9, -0.8), years, 0.04)[0] for k in range(600, 726, 5)}
    k_atm, skew, _, rmse = fit_smile(mids, 728.0, 20.0, 0.04, years)
    assert abs(k_atm - 0.9) < 1e-4 and abs(skew + 0.8) < 1e-3 and rmse < 1e-4, (k_atm, skew, rmse)


def check_exposure_counts_held_sessions() -> None:
    """A spread counts in every session it is held through, the exit session included, as B and C weights do."""
    calm = check_frame([500.0] * 40)
    opened = []

    def prices(day: date, short_k: float, long_k: float, expiry: date, entry: bool) -> float | None:
        if entry:
            if opened:
                return None
            opened.append(day)
            return 1.0
        return 0.4 if day >= calm.index[calm.index.get_loc(opened[0]) + 5] else 1.0

    out, counts = drive(sleeve_a(calm, "A1", 0.9, -1.0, prices=prices))
    entry = calm.index.get_loc(opened[0])
    assert counts["take"] == 1 and list(out.index[out.exposure > 0]) == list(calm.index[entry + 1 : entry + 6]), out.exposure[out.exposure > 0]


def check_model_twin_and_ratios() -> None:
    """The model run takes only the entries the real run could take; the credit ratios use the same entries."""
    calm = check_frame([500.0] * 40)
    day, expiry = calm.index[10], calm.index[10] + timedelta(38)
    model = spread_mid(500.0, 480.0, 8, 20.0, (expiry - day).days / 365, 0.04, 0.9, -1.0)[0]
    for market_value, expected in ((None, None), (9.0, None), (0.0, None), (1.0, model)):
        twin = model_twin(calm, lambda *_, v=market_value: v, 0.9, -1.0)
        assert twin(day, 480.0, 472.0, expiry, True) == expected, market_value
    assert model_twin(calm, lambda *_: None, 0.9, -1.0)(day, 480.0, 472.0, expiry, False) == model
    entries = [{"real": r, "model": 2.0, "width": 8, "state": "CALM"} for r in (None, 9.0, -0.1, 1.0)]
    assert list(credit_ratios(entries).ratio) == [0.5]
    assert len(credit_ratios([])) == 0


def check_run_guard_before_output() -> None:
    """A crash in the last report must leave nothing printed, so `run` cannot be repeated after seeing results."""
    frame = check_frame([300.0 * 1.0003**i for i in range(700)])
    saved = {k: globals()[k] for k in ("load", "K_ATM", "SKEW", "RUN_DONE", "regime_report")}

    def broken(*_):
        raise RuntimeError("boom")

    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()) as out:
        globals().update(load=lambda: frame, K_ATM=0.9, SKEW=-1.0, RUN_DONE=Path(tmp) / "done", regime_report=broken)
        try:
            run_mode()
        except RuntimeError:
            pass
        finally:
            globals().update(saved)
    assert out.getvalue() == "", out.getvalue()[:300]


def check() -> None:
    """Every self-check, no network."""
    check_regime()
    check_spread()
    check_expiry()
    check_gap()
    check_sleeve_a()
    check_real_expiry()
    check_held_return()
    check_sleeve_b()
    check_sleeve_c()
    check_kill_switch()
    check_windows_and_score()
    check_combined_never_trading()
    check_run_smoke()
    check_implied_vol()
    check_real_prices()
    check_fit_smile()
    check_exposure_counts_held_sessions()
    check_model_twin_and_ratios()
    check_run_guard_before_output()
    print("check ok")


def main() -> None:
    """Dispatch the mode."""
    mode = sys.argv[1] if len(sys.argv) > 1 else "check"
    if mode == "check":
        check()
    elif mode == "anchor":
        quotes = Path(sys.argv[2]) if len(sys.argv) > 2 else None
        anchor_mode(quotes, date.fromisoformat(sys.argv[3]) if len(sys.argv) > 3 else None)
    elif mode == "real":
        real_mode()
    elif mode == "run":
        run_mode()
    else:
        sys.exit(f"unknown mode {mode}")


if __name__ == "__main__":
    main()
