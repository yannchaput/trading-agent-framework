# Spike: vol-scaled core + RSI(2) dip-buy overlay on QQQ

Date: 2026-11-28. Status: **closed, GO on the bar (dev and held-out PASS), with large caveats; held-out spent**. Type: research spike (one throwaway script, no
production code). Branch: `research/voltarget-dip-qqq` (local only).

## Intent

Re-entry after a fall is the open problem: every on/off exit tested so far (`vix-exit-rule`, `vix-staged-exposure`,
`vix-false-alarm-filters`) was late or whipsawed. This spike tests an **always-invested** rule whose exposure rises
by itself as volatility fades (no exit signal to time), plus a forced full exposure on short-term panic (RSI(2) dip).

## Goals, non-goals, anti-goals

- Goal: more total return than a static blend at the same average weight, with a smaller max drawdown than QQQ
  buy-and-hold, and dip trades that make money after costs.
- Non-goals: no strategy integration, no leverage, no other asset than QQQ, no production code.
- Anti-goals: changing any parameter (15% target, 20-session vol, 10-point band, RSI(2) < 10 / > 70, 5 sessions,
  5 bps) after seeing `dev`; running the held-out window more than once, or at all if `dev` fails.

## Data

- Yahoo daily adjusted closes (`auto_adjust=True`) of QQQ from 1999-03-10 and SHV, and `^IRX` (13-week T-bill rate,
  percent). Downloaded once and cached in `cache/regime/voltarget_dip_yahoo.parquet` (git-ignored) so `dev` and `test`
  read the same data.
- Cash return of session t: SHV close-to-close where SHV has a close at t and t-1; before that (SHV starts 2007-01),
  `^IRX(t-1) / 100 / 252` (the rate known at the previous close, forward-filled over missing days). So all of the
  held-out and 2006-01..2007-01 of dev use the T-bill proxy.

## Rule (fixed before running)

All signals use closes up to t; the weight decided at the close of t is held over session t+1 (earns QQQ's
close(t) -> close(t+1) return, i.e. execution at the signal close, as a market-on-close order would). Weight `w`
is the QQQ share, rest cash, `w` in [0, 1].

- **vt**: `min(1, 0.15 / vol20_t)`, `vol20` = standard deviation of the last 20 daily QQQ close-to-close returns x
  sqrt(252). The core weight `c` starts at vt on the first session and is re-set to vt only when
  `|vt_t - c| >= 0.10`.
- **Dip**: RSI(2) on closes, Wilder smoothing (exponential average of gains and of losses, alpha 1/2, `adjust=False`).
  At each close: if a dip is on, count its sessions; it goes off when RSI(2) > 70 or once it has been held 5
  sessions. Then, if no dip is on (including one that just went off) and RSI(2) < 10, a new dip goes on.
- **Weight**: `w_t = max(c_t, 1 if dip on at close t else 0)`.
- **Portfolio**: return of session t+1 = `w_t x r_QQQ + (1 - w_t) x r_cash - 0.0005 x |w_t - w_(t-1)|` (5 bps per
  side on the traded amount; the first weight is charged from 0). Weight drift inside the holding period is ignored.

## Reference rows

- QQQ buy-and-hold (`w = 1`).
- **A line**: static blend at the rule's average weight over the window, `w` constant (no turnover, only the entry
  cost).
- vt alone (`w = c`).
- dip alone (`w = 1` while a dip is on, else 0).
- Info row (not judged): the rule with one more session lag (weight from close t held over t+2), since a 2-day
  signal is sensitive to execution.

## Windows

- **dev**: 2006-01-03 to the last session in the data. Already seen in a SPY version of the rule (see bias).
- **held-out**: 1999-03-10 data start; the window starts at the first session with a 20-session vol (after the
  20-session warm-up) and ends 2005-12-30. Never used by any earlier research in this repo. Run **once**, only if dev
  passes, nothing changed in between. Indicators are computed on the whole series (causal), then sliced.

## Bar (the same on both windows)

(a) total return > the A line's; (b) max drawdown smaller (less deep) than QQQ buy-and-hold's; (c) mean return of the
dip trades after costs > 0. A dip trade = QQQ compounded return from the signal close to the exit close, minus 10 bps
(round trip), measured on dip alone (the dip state does not depend on the core). **GO needs all three on dev and then
on held-out.**

## Reported

Per row: total, CAGR, max DD, Sharpe (daily, no risk-free, x sqrt(252)), Calmar (CAGR / |max DD|), worst calendar
year, average weight, turnover per year (sum |change in w| / years). Dip: trade count, win rate, mean trade. Falls:
each QQQ fall >= 15% (`core/regime_scorecard.zigzag`, threshold 0.15, troughs inside the window with 63 sessions
after them): return over the 63 sessions after the trough, rule vs buy-and-hold.

## Known bias

The parameters are Connors' published RSI(2) defaults and a 15% vol target chosen before running, but the idea was
picked after an SPY 2006-2026 check (+693% vs SPY +662%, max DD -35% vs -55%). Dev is therefore not clean evidence;
the held-out window is.

## Constraints

- Script `scripts/regime/voltarget_dip_spike.py`, modes `check` (0-weight run = cash, 1-weight run = buy-and-hold,
  lag asserted, RSI on a known series, band and dip state machine), `dev` (writes `cache/regime/voltarget_dip_dev.pass`
  only on a pass), `test` (refuses without that file, or if `cache/regime/voltarget_dip_test.done` exists; writes it).
- Run: `uv run python scripts/regime/voltarget_dip_spike.py <mode>`. Raw output to `logs/` (git-ignored).
- `docs/` is excluded from git locally (`.git/info/exclude`, since 9f98e6c0); the brief asked to commit spec and
  record, so they are force-added on this local research branch only.

## Results and verdict (2026-11-29): GO on the bar, caveats below

Record: `docs/superpowers/replays/2026-11-28-voltarget-dip-qqq.md`. Nothing changed between dev and held-out (script
frozen at 67ef2ef8).

| Window | Rule | A line | QQQ | vt alone | dip alone | Rule max DD | QQQ max DD | Dip trades (mean) | Bar |
|---|---|---|---|---|---|---|---|---|---|
| dev 2006-01-03 to 2026-11-27 | +1362.8% | +1224.8% | +1746.5% | +1233.9% | +170.7% | -34.4% | -53.4% | 255 (+0.31%) | PASS |
| held-out 1999-04-08 to 2005-12-30 | +46.8% | -3.3% | -26.2% | +21.6% | +99.6% | -52.7% | -83.0% | 103 (+0.62%) | PASS |

- The core cuts the drawdown, the dip adds the return; on held-out the dip alone beats the combined rule.
- The re-entry problem is not solved: the rule trails buy-and-hold over the 63 sessions after 21 of 26 fall troughs.
- Bar (b) is weak on held-out (-52.7% passes against -83.0%). One more session of lag costs 88 points on dev.
