"""Spike: three VIX-regime sleeves (SPY put credit spreads, RSI(2) dips, QQQ/RSP trend), alone and combined.

Design (rules fixed before running): docs/superpowers/specs/2026-11-29-vix-three-sleeves-spike-design.md

Run:
  uv run python scripts/regime/vix_three_sleeves_spike.py check   # self-checks on synthetic series (no network)
  uv run python scripts/regime/vix_three_sleeves_spike.py anchor  # K_ATM / SKEW from one SPY put chain (Alpaca)
  uv run python scripts/regime/vix_three_sleeves_spike.py run     # 2008 -> last session, once
  uv run python scripts/regime/vix_three_sleeves_spike.py real    # Sleeve A on real option bars from 2024 (Alpaca)
"""

import math
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
CACHE = REPO / "cache" / "regime"
DATA = CACHE / "three_sleeves_yahoo.parquet"
START, DOWNLOAD_FROM = date(2008, 1, 2), "2006-01-01"

# Option model (K_ATM and SKEW are set from the `anchor` mode's SPY chain, before `run`)
K_ATM: float | None = None
SKEW: float | None = None
Q, FLOOR = 0.013, 0.5
EXPIRY_TARGET, EXPIRY_MIN, EXPIRY_MAX = 38, 30, 45
ETFS = ("SPY", "QQQ", "RSP", "SSO")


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


def check() -> None:
    """Every self-check, no network."""
    check_regime()
    check_spread()
    check_expiry()
    check_gap()
    print("check ok")


def main() -> None:
    """Dispatch the mode."""
    mode = sys.argv[1] if len(sys.argv) > 1 else "check"
    if mode == "check":
        check()
    else:
        sys.exit(f"unknown mode {mode}")


if __name__ == "__main__":
    main()
