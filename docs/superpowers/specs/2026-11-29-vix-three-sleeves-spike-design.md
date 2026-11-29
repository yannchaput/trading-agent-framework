# Spike: three sleeves switched by a VIX regime (premium, dip, trend) on jumpy markets

Date: 2026-11-29. Status: **closed, NO** (run once 2026-11-30; no row passes the bar). Type: research spike (one throwaway script, modelled option
prices checked against real Alpaca option bars from 2024, no production code). Branch: `research/vix-three-sleeves`
(local, from `main`).

## Intent and why

An outside write-up proposed one strategy for today's market (VIX elevated after a stress spike, selling concentrated
in AI/semis, SPY sitting on its 200-day average): three sleeves sized by a three-state VIX regime.

- **A, premium (40%)**: SPY put credit spreads.
- **B, mean reversion (30%)**: RSI(2) dip buying on SPY.
- **C, trend (30%)**: QQQ or RSP, whichever leads, behind a 200-day and a volatility gate.

The user wants it tested before any build: is it the better strategy in jumpy VIX periods, meaning **more return and
less drawdown than SPY**, with a plus if it also earns in calm periods? **The key concern is not missing the rebound
after a fall.** If it works, the calm leg may later be replaced by a more profitable strategy, then the strategy is
built on the framework, paper-traded two weeks on Alpaca (paper accounts trade options), and hosted on the user's
Tastytrade margin account. Option support in the framework is useful for the future either way, but it is a separate
project, designed only after this study.

## Goals, non-goals, anti-goals

- Goal: one table that ranks each sleeve alone (paper rule and a rebound version) and the combined portfolio against
  SPY on every SPY fall of 8% or more since 2008, including the 63 sessions after each low, plus calm-period and
  full-period numbers.
- Goal: an answer, with numbers, on whether the paper's VIX regime is good enough or the framework's own regime is
  needed (timing of each against SPY's peaks and lows).
- Goal: a measure of how far Sleeve A's modelled prices can be trusted, from real SPY option bars 2024-2026.
- Non-goals: no production code, no option support in `entities/` or the brokers, no strategy class, no account-size
  granularity (fractional contracts and shares), no intraday data.
- Anti-goals: changing any threshold, rule, cost or variant after seeing `run` output; adding variants after the run;
  calling a row a winner without its A line (below); presenting the result as out-of-sample evidence.

## Constraints and what is already known

- **Every window is seen.** Both VIX holdouts (2008-2015 and 2025-2026) were spent by earlier spikes
  (`vix-false-alarm-filters`, `vix-jump-model`), so this study is evidence on seen data only, and `run` executes once
  with rules fixed by this document.
- Already rejected, not re-tested: the paper's CALM put-spread hedge overlay (paid hedges lost return every time,
  `vix_put_spread_spike.py`).
- Known rebound risk, measured during the design: the paper's Sleeve C gate (above the 200-day and 20-day vol < 25%)
  first re-entered after the 2020-03-23 low on 2020-05-26 for SPY (+34% missed), 2020-07-15 for RSP (+48%) and
  2020-05-20 for QQQ (+36%).
- No new dependency. Yahoo for prices (as every regime spike), Alpaca only for option data.

## Approaches considered

- **A. Study first, modelled option prices, checked on real bars (picked).** One script prices Sleeve A by
  Black-Scholes on VIX with skew (as `qqq_csp_spike.py`), B and C on real ETF prices, the whole 2008-2026 span; then
  Sleeve A is replayed on real Alpaca option bars 2024-2026 to measure the model's error. Fast, covers every crisis.
- B. Option support first, then the real backtester: most faithful fills, but Alpaca option history starts 2024
  (no 2018, 2020, 2022) and weeks of broker work come before knowing if Sleeve A earns anything.
- C. Study, option support and strategy in one design: fastest to paper trading if it works, but the study could still
  say NO after the broker work.

The user picked A.

## Data

Yahoo daily bars from 2006-01-01 to the last session, cached once in `cache/regime/three_sleeves_yahoo.parquet`
(git-ignored): adjusted open and close (`auto_adjust=True`) of SPY, QQQ, RSP, SSO; adjusted high/low of SPY (ATR);
closes of `^VIX`, `^VIX3M`, `^IRX` (13-week T-bill, percent) and VIXY (info rows only). Sessions are SPY's; index
series forward-filled at most 5 sessions. The run starts on **2008-01-02** (VIX3M starts 2007-12-04; every 200- and
252-session lookback has history by then) and ends on the last session in the data (2026-11-27 today).

## Regime (the paper's, computed in the script)

On each session's close: `ratio = VIX / VIX3M`.

- **STRESS** if `ratio > 1` or `VIX > 30` (checked first);
- **CALM** if `VIX < 18` and `ratio < 0.9`;
- **ELEVATED** otherwise.

No hysteresis, as the paper. The regime of close t gates trades decided at close t (fills next open, or Sleeve A's
spreads at close t + 1, see below), so nothing trades on a close it has not seen. The shared `strategy.regime` is not
changed.

**Regime report (info, answers "is our detector enough"):** flips per year and share of sessions per state; and, for
each scored window, the first STRESS session after SPY's peak (sessions after the peak, SPY's fall by then) and the
last STRESS session after SPY's low (sessions after the low, SPY's gain from the low by then). The same two timings
for the framework's regime (`core/regime.regime_by_session`, bearish) and `strategy.market_fall`
(`utils/helpers.in_market_fall`, from 2011 when VIXY exists), side by side. The framework's regime needs 503 closes
(VIX3M from 2007-12), so windows before its first reading show n/a for it and the comparison uses the windows where
all three have readings. Rule (my call, fixed now): the paper's regime is **enough** if, on those windows, its median
first-STRESS comes no later than the framework's first bearish session, and its median last-STRESS after the low comes
no later than the framework's last bearish session; otherwise the record says which of the two is earlier and by how
many sessions.

## Option pricing (Sleeve A)

Black-Scholes, European, rate `IRX(t) / 100`, dividend yield 1.3% (SPY; adjusted closes already include dividends:
stated small double count), years = calendar days / 365. Skewed IV:

`atm = K_ATM x VIX(t) / 100`, `iv = max(0.5 x atm, atm + SKEW x ln(K / S))`.

**Anchor (mode `anchor`, run once before `run`, then the two numbers are written into the script as constants):**
the Alpaca OPRA SPY put chain on the expiry nearest 38 calendar days, the snapshot's quotes from the latest completed
session (2026-11-27 if run before Monday's open), priced with that session's VIX, SPY and IRX closes; the session date
is printed and recorded, and the mode stops if the snapshot's feed is not OPRA; IVs solved from
put mids with this pricer for strikes from 0.80 x spot to spot; linear fit in log-moneyness gives `K_ATM` and `SKEW`;
print the fit's RMSE and the 16-delta put's model vs mid price.

Strike for a target delta by bisection on the skewed IV (as `qqq_csp_spike.strike_for`). Strikes are continuous in
`run`, rounded to the $1 grid in `real`.

## Costs and execution

- **Sleeve A**, per contract, per leg: half spread $0.05 per share on every open and every early close, Tastytrade
  commission $1.00 on opens and $0 on closes, clearing/regulatory $0.10 on opens and closes. A spread opened costs
  `2 x (5 + 1.00 + 0.10)` per spread contract and closing costs `2 x (5 + 0.10)`.
- **Sleeves B and C**: 5 bps per side (the framework's backtest slippage), no commission.
- Fills: B and C decide at close t and fill at the open of t + 1; the overnight move belongs to the old holding, the
  day move to the new one. Sleeve A decides new spreads on close t from the regime of close t - 1 and opens them at
  close t's model price; exits are checked and filled at each close on that close's mark (shortcut: a gap through the
  stop fills at the close, never between).
- Cash not in a position earns `IRX(t-1) / 100 / 252` per session. Sleeve A's collateral (the max loss of open
  spreads) stays in the sleeve's cash and keeps earning (shortcut: live, it sits in SGOV/SHV in a margin account).
- Fractional contracts and shares.

## Sleeves (budgets are in sleeve terms; each sleeve alone runs on a whole $100k account)

### A, SPY put credit spreads (put side only; the iron condor's call side loses in the sharp rallies the user wants)

- Each week, on the first session of the week, if allowed: sell the put of delta -0.16 and buy the put `W` below it,
  `W = max(1, round(0.015 x SPY))` points, on the Friday expiry nearest 38 calendar days within 30-45 days (shortcut:
  weekly Friday expiries assumed from 2008, when only monthlies and quarterlies were listed).
- Size: max loss per spread `(W - credit) x 100 x n` = 5% of the sleeve's equity in ELEVATED; 2.5% in CALM, and only if
  VIX's 252-session rank `(VIX - min) / (max - min)` is at least 25%. Total max loss of open spreads <= 20% of the
  sleeve's equity (= 8% of the combined account at 40%); a new spread is cut to the room left, skipped at none.
- **A1 (paper)**: no new spread in STRESS.
- **A2 (rebound)**: in STRESS, a new spread is allowed when VIX(t - 1) is below the highest VIX close of the 5 sessions
  ending t - 1, at the ELEVATED size.
- Exits at each close, first match wins: (1) stop: spread mid >= 3 x the mid it was sold at (loss = 2 x the credit);
  (2) take profit: spread mid <= 0.5 x the mid it was sold at; (3) 21 calendar days or fewer to expiry.
- Marked daily at the model mid. Delta exposure = `-n x 100 x (delta_short - delta_long) x S / sleeve equity`.

### B, RSI(2) dip buying

- RSI(2) with Wilder smoothing (as `voltarget_dip_spike.rsi2`), ATR(14) of SPY (Wilder).
- Entry signal at close t, none held: RSI(2) of SPY < 10, and:
  - **B1 (paper)**: RSP close > its SMA200; in STRESS also VIX(t) below the highest VIX close of the 5 sessions ending t;
  - **B2 (rebound)**: no RSP filter; in STRESS the same VIX condition.
- Buy at the next open with the whole sleeve: SPY, or SSO in the `-SSO` rows (B1-SSO, B2-SSO).
- Exit signal at close, first match: RSI(2) > 70; 5 sessions held; SPY close <= SPY entry fill - 2 x ATR(14) at entry
  (the stop reads SPY even when SSO is held: shortcut). Sell at the next open. No re-entry on the exit session itself.

### C, trend that follows leadership

- At each close: leader = QQQ or RSP, whichever has the higher 63-session total return.
- **C1 (paper)**: hold the leader if its close > its SMA200 and its 20-session realized vol (annualized close-to-close)
  < 25%, else cash.
- **C2 (rebound)**: same, with the vol gate replaced by "regime is not STRESS".
- Leverage 2x only in CALM: a synthetic daily 2x of the leader, `2 x r - (IRX/100 + 0.0095) / 252` per session
  (no 2x RSP fund exists). Trades only when the target (asset or leverage) changes; fills next open.

## Combined portfolio

Sleeves start at 40% A / 30% B / 30% C and are rebalanced to those weights at the first session of each month
(at the open, 5 bps on the money moved between B and C; A's share is cash moved, no option trade).

- **P**: A1 + B1 + C1. **R**: A2 + B2 + C2.
- **+K** rows (P+K, R+K): kill switch. When the combined equity is 10% or more below its running high, every sleeve
  runs at half size (A: half its loss budgets; B and C: half the sleeve in the asset, half in cash), until the
  drawdown is back under 5% (my call; the paper does not say when it ends). Mechanics (my call): the drawdown is
  measured at close t and acts from t + 1; B and C resize to half (or back to full) at the next open; Sleeve A sizes
  new spreads on the halved budgets and leaves open spreads to their own exits.

## Rows and reference rows

Sleeves alone: A1, A2, B1, B2, B1-SSO, B2-SSO, C1, C2. Combined: P, P+K, R, R+K. Reference: SPY buy and hold
(adjusted close), T-bills, and for every row its **A line**: constant `w` SPY + `(1 - w)` T-bills, `w` = the row's
average SPY-equivalent exposure over the run (A: model delta exposure; B, C: weight in the asset x leverage, QQQ and
RSP counted as 1), daily, no cost.

## Windows and scoring

- **Falls**: `core/regime_scorecard.zigzag` on SPY closes over the run, threshold 0.08 (29 falls 2008-2026 on today's
  data). Each fall's window runs from 20 sessions before its peak to 63 sessions after its trough, clipped to the run;
  overlapping windows are merged (about 16); a merged window's trough is its lowest SPY close.
- **Scored** windows are those whose trough + 63 sessions is in the data; the current fall (peak 2026-10-06) is
  reported but not scored.
- Per window and row: total return and max drawdown inside the window, vs SPY's; **rebound capture** = the row's
  return from the trough's close to 63 sessions later divided by SPY's over the same sessions.
- **GO for a row**: it beats SPY on both return and max drawdown in at least two-thirds of the scored windows
  (rounded up), its median rebound capture is >= 50%, and its full-period total return beats its A line's (user's
  decision). Among GO rows, the better strategy wins more windows, then
  has the higher full-period return.
- **Calm bonus (reported, not in the bar)**: compound return over all sessions outside every window, row vs SPY.
- **Full period (reported)**: total, CAGR, max DD, Sharpe (daily, no risk-free), worst calendar year, average exposure,
  vs SPY and the A line.

## Real-bar check (mode `real`, Sleeve A only)

- From the first session in 2024-02 where Alpaca serves both legs' daily bars to the last session: rerun A1 and A2 as
  sleeves alone, with the same rules, gates and model-chosen strikes rounded to the $1 grid, the real Friday expiry
  (shifted to the Thursday on a holiday), and prices = each contract's daily bar close from Alpaca (OPRA, trade-based
  closes; a missing bar uses that contract's previous close; an entry with no bar for a leg is skipped and counted).
- Same run on model prices for the same rounded contracts, side by side.
- Reported: per entry, real credit / model credit (median and quartiles, by regime); sleeve total, max DD and Sharpe,
  real vs model; skipped entries.
- Credentials: `AlpacaCredentials.for_data()` from the environment (the user picks the env file at run time). Bars
  cached under `cache/regime/three_sleeves_options/` (git-ignored).
- Bar closes are last trades, not mids: noisy for single days, fine for medians; stated in the record.
- **Gate (user's decision):** if the median real / model credit over all entries is below 0.80, every GO row that
  contains Sleeve A (A1, A2, P, P+K, R, R+K) is recorded as **GO, unconfirmed** (the model flatters the premium). The
  verdict is written only after `real` has run.

## Script and modes

`scripts/regime/vix_three_sleeves_spike.py`, run with `uv run python scripts/regime/vix_three_sleeves_spike.py <mode>`:

- `check` (no network): put spread value stays within `[0, W]` and is monotone in spot; a never-trading row equals
  T-bills; causality (changing data after session k leaves every row's equity up to k unchanged); a synthetic dip
  triggers B and exits on each of its three rules; the regime table on hand-made VIX/VIX3M pairs; the 2x synthetic
  return formula.
- `anchor` (network: Alpaca chain): prints `K_ATM`, `SKEW`, RMSE, 16-delta check; the numbers are then typed into the
  script and committed before `run`.
- `run` (Yahoo, once): every row, windows, scoring, regime report. Guard file `cache/regime/three_sleeves_run.done`
  stops a second run.
- `real` (Alpaca bars): the real-bar check.

Raw output to `logs/`; the record goes to `docs/superpowers/replays/2026-11-29-vix-three-sleeves.md` with the
verdict. `docs/` is excluded from git locally: spec and record are force-added. No Python code blocks in either
(CI formats them).

## Known biases

- All data seen before (see Constraints); the paper's rules were written in Nov 2026 with these crises known.
- Modelled option prices from one anchor day for 2008-2026 (VIX-to-SPY-IV ratio and skew moved over time); the
  real-bar check covers 2024-2026 only.
- Daily closes only: stops fill at the close, intraday gaps through a short strike are not seen.
- Weekly expiries assumed before they existed; fractional contracts (one real 10-point spread at 2% of an account
  needs about $42k of equity).

## Left to the builder

Code layout, helper names, reuse of `qqq_csp_spike.py` / `voltarget_dip_spike.py` functions (copy or import),
the exact output format of tables, how `check` builds its synthetic series.

## Results and verdict (2026-11-30): NO

Record: `docs/superpowers/replays/2026-11-29-vix-three-sleeves.md`. Of 14 scored fall windows no row wins more than 5
(needs 10) and no row's median rebound capture exceeds 35% (needs 50%). SPY +607%, max DD -52%; best full-period rows
B2-SSO +268% (DD -23%) and C1 +229% (DD -34%); Sleeve A -85% (A1; +55% even at zero cost, below its A line +59%);
the combined portfolios all lose money. Real option bars (19 of 58 entries priced): median real/model credit 0.83,
gate passed. Paper VIX regime vs the framework's: one median session later into a fall (not "enough" by the fixed
rule); `market_fall` is much earlier in but late out.
