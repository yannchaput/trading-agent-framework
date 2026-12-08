# fdsl: a lower volatility cap to enter 2x than to leave it (design)

> **Superseded.** The optional settings described here were turned into fixed rules (commit 09f7507c): a 1x fund bought under its EMA100 has no stop, a sleeve enters 2x under 20% volatility and keeps it under 25%, `buyback_days` is always 7. Kept as a record of the experiment.

## Why

With no stop at 1x under the EMA100 (setting `stop_atr_below_ema=0`, "B"), the decade return rose to +763.1% against W1's
+684.2%, but the worst drop was -38.5% (W1 -37.1%) and the second half +199.6% (W1 +203.6%). In 2022 the sleeves flipped
1x/2x each time volatility crossed 25% near the EMA, buying 2x just before falls. The user wants to know whether a gap
between the entry and exit caps keeps B's return with a drop no deeper than W1's.

## Approach (approved)

- One setting, `vol_x2_entry`, off by default (None: the single `vol_x2` cap of today).
- A sleeve at 2x the session before stays at 2x while the close is above its EMA100 and volatility is under `vol_x2` (25%).
  Any other sleeve (1x, never planned, or stopped after a 1x buy) moves to 2x only under `vol_x2_entry`.
- "The session before" is the sleeve's saved `tier` (a stopped sleeve keeps it), passed to `read_tier` as `previous`.
- Not changed: the 25% exit cap, the EMA side (no band), anything else.

## Test

- Unit: `read_tier` with previous 2 uses `vol_x2`, with previous 1 or None uses `vol_x2_entry`; the strategy passes the
  saved tier.
- Decade minute backtests 2016-01-01 to 2026-10-05, on top of B (`stop_atr_below_ema=0`): `vol_x2_entry=0.22` and `0.20`,
  started 40 s apart with a per-run state file. Judged against W1 (+684.2%, -37.1%, halves +156.8% / +203.6%) and B.
