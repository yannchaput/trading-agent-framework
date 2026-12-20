# Spike: QQQ cash-secured puts (the wheel) as a paid re-entry after falls

Date: 2026-11-28. Status: **closed, NO on dev** (G and U fail (a); the 2016-2026 test window is unused). Type: research spike (one throwaway script, modelled
option prices, no production code). Branch: `research/qqq-cash-secured-puts` (local only, from `main`).

## Intent

Getting back in after a fall is the open problem. Selling a put pays you to place a buy order below the market;
assignment is the re-entry, at a discount. A bounce helps this trade (unlike the bear call spreads, which died on
bounces). Main risk: a long grind down (2000-02, 2008, 2022), where the account is assigned and then holds falling
shares.

## Goals, non-goals, anti-goals

- Goal: an always-defined QQQ book that beats a delta-matched static blend, with a smaller drawdown than QQQ and few
  losing years.
- Non-goals: no production code, no real option history, no margin, no strategy integration.
- Anti-goals: changing a delta, the 50% take-profit, the expiry rule, the VXN gate, the IV anchor or a cost after
  seeing `dev`; running `test` more than once, or for a variant that failed `dev`.

## Data

Yahoo daily closes, cached once in `cache/regime/qqq_csp_yahoo.parquet` (git-ignored): QQQ adjusted (`auto_adjust`),
`^VXN` (from 2001-01-23), `^IRX` (13-week T-bill, percent). Sessions are QQQ's; VXN and IRX forward-filled (at most
5 sessions). QQQ adjusted closes already include dividends, and the pricer also uses a 0.6% dividend yield (stated
double count, small).

## Pricing (anchored before the run on one real snapshot)

Black-Scholes (European, rate `r = IRX(t) / 100`, dividend yield `q = 0.006`, years = calendar days / 365).
Volatility of an option with strike K on day t, spot S:

`atm = 0.866 x VXN(t) / 100`, `iv = max(0.5 x atm, atm - 0.634 x ln(K / S))`.

Anchor: Alpaca OPRA QQQ chain, puts expiring 2027-01-15, quotes of 2026-11-27 (half-day close; QQQ 650.99, ^VXN
33.34, ^IRX 4.153%, 49 days). IVs solved from the 30 put mids (strikes 520-665) with this pricer; a linear fit in
log-moneyness gives ATM IV 0.2886 (= 0.866 x VXN) and slope -0.634, RMSE 0.25 vol points. Check against the snapshot:
the 610 put (near 0.25 delta) models at 13.27 vs a mid of 13.20. Calls use the same line (the snapshot's call IVs also
fall with strike, 0.277 at 650 to 0.227 at 720): the 690 / 695 calls (near 0.30 delta) model at 10.74 / 9.12 against
mids of 10.08 / 8.46, i.e. modelled call premiums are about 7% generous. The 0.5 x ATM floor only binds on far OTM
calls in calm markets. **Stress row (info only)**: every IV x 0.85.

## Costs and execution

Per contract: $0.05 half spread per share on each open and each early close ($5), $1 commission on opens, $0.10
regulatory on opens and closes. Expiry and assignment cost nothing. All decisions and fills at the session's close
from data up to that close. Early assignment ignored. An option settles at the close of the first session on or
after its expiry date (a holiday Friday settles the next session: shortcut). Fractional contracts allowed. A short
option is marked at its model mid.

## Rule (the wheel, fixed now)

Each session close, in order:

1. Cash earns `IRX(t-1) / 100 / 252` over the session.
2. Open option at or past expiry: put with QQQ < K -> assigned (buy `100 x n` shares at K); call with QQQ > K ->
   called away (sell all shares at K); else it expires worthless.
3. Open option before expiry: if its mid <= 50% of the mid it was sold at, buy it back (mid + costs).
4. No open option:
   - no shares: sell the put of delta -0.25 (strike solved exactly, continuous, on the skewed IV) on the nearest
     third-Friday expiry at least 30 calendar days away, `n = cash / (100 x K)` (cash before the credit);
     **variant G** only when `VXN(t) >= 1.2 x` the median of its last 252 sessions (else stay in cash);
     **variant U** always;
   - shares: sell `n = shares / 100` calls of delta 0.30, same expiry rule, in both variants.
5. Account = cash + shares x QQQ - open short option x mid x 100 x n.

Delta exposure per session = (shares + short-option position delta) x QQQ / account, from the model deltas.

## Reference rows

QQQ buy-and-hold; **A line** per variant: constant `w` QQQ + `(1 - w)` T-bills, `w` = the variant's average delta
exposure over the window, daily, no cost; T-bills (cash at `IRX / 252`).

## Windows

- **dev**: the first session with 252 VXN sessions behind it (about 2002-01) to 2015-12-31, both variants (U starts
  the same day as G). 2001-2005 overlaps the QQQ dip spike's spent window: used once for the dip rule, never for
  options.
- **test**: 2016-01-04 to the last session in the data, **once**, only for the variant(s) that passed dev, nothing
  changed in between. Guard: `cache/regime/qqq_csp_dev.pass` (names the passing variants) and
  `cache/regime/qqq_csp_test.done`.

## Bar (per variant, the same on both windows)

(a) total return > its A line's; (b) max drawdown smaller (less deep) than QQQ buy-and-hold's; (c) at most 3 losing
calendar years on dev and at most 2 on test (a partial first or last year counts). **GO needs all three on dev and
then on test.**

## Reported

Per row: total, CAGR, max DD, Sharpe (daily, no risk-free), worst year, average delta exposure. Per variant: puts
sold / assigned / closed at 50%, calls sold / called away / closed at 50%, P&L per calendar year (with QQQ's), and
at each QQQ fall >= 15% (`core/regime_scorecard.zigzag`, 0.15) with its trough inside the window and 63 sessions
after it: exposure at the trough and the return over the 63 sessions, variant vs buy-and-hold (re-entry check).
Real account size for one contract: 100 x the 0.25-delta strike on the last session.

## Known biases

- Modelled prices, not real option history; one snapshot anchors IV for 25 years (VXN-to-option IV ratio and skew
  surely moved), and calls are modelled about 7% rich.
- The idea was chosen after the SPY/QQQ dip results.
- Fractional contracts: a real account needs the size above per contract.

## Constraints

- Script `scripts/regime/qqq_csp_spike.py`, modes `check` (put-call parity, a deep ITM put assigned, a never-trading
  run = T-bills, causality: changing prices after day k leaves the account up to k unchanged), `dev`, `test`.
  No new dependency. Run: `uv run python scripts/regime/qqq_csp_spike.py <mode>`; raw output to `logs/`.
- `docs/` is excluded from git locally; spec and record are force-added on this local branch.

## Results and verdict (2026-11-29): NO on dev, test not run

Record: `docs/superpowers/replays/2026-11-28-qqq-cash-secured-puts.md`. Dev 2002-01-28 to 2015-12-31, script at
3124b876.

| Variant | Total | A line (same avg delta) | Max DD | QQQ max DD | Losing years | Avg delta | Bar |
|---|---|---|---|---|---|---|---|
| G (VXN-gated) | +27.2% | +34.8% (9%) | -33.6% | -53.4% | 1 | 9% | FAIL (a) |
| U (always) | +28.6% | +90.6% (39%) | -40.8% | -53.4% | 2 | 39% | FAIL (a) |

QQQ buy-and-hold +215.4%, T-bills +19.5%. At IV x 0.85 (info): G +10.2%, U -18.0%. The wheel keeps most of the
downside (2008: U -31.7%) and gives away the rebounds through the calls; assignment comes before the bottom. One real
contract today needs about $60,700 (0.25-delta strike ~607 on the 2026-11-27 snapshot).
