# fallout_defensive_swing_leveraged: readable logs

Approved by the user, 2026-12-05.

**Why:** the log can't be read without knowing the code: `STOPPED cash 0 -> want cash`, and every order reads `submitted sell`.

**Goal:** each order says why it was sent; each sleeve line says where the sleeve stands and what happens next.
**Non-goals:** no change to trading, state, parameters or other strategies.

## Approaches

- **Log where the strategy sends the order, remember its purpose for the fills (picked).** The purpose is known there.
- Guess it in the broker callbacks from the order type: stop exits, switch sales and entries are all limit orders, so it guesses wrong.

## Sleeve line (once per session)

`[sleeve] tier + indicators | status -> next action`

```
[spy] tier 2 (high) = 2x SSO (close 569.28, EMA100 566.81, ADX 22.6, MACD down) | STOPPED: sold at 44.46 on 2025-01-10, awaiting buy-back -> limit buy SSO at 44.01
[qqq] tier 1 (normal) = 1x QQQ (...) | INVESTED: 9.46 QQQ, stop 498.10 -> keep, place today's stop
[qqq] tier 2 (high) = 2x QLD (...) | INVESTED: 9.46 QQQ, signal now wants QLD -> sell QQQ, then buy QLD
[spy] tier 0 (weak) = SHV (...) | PARKED: 55.10 SHV -> keep
[spy] tier 3 (overperforming) = 3x UPRO (...) | NO POSITION -> buy UPRO
```

Tier labels: 0 weak, 1 normal, 2 high, 3 overperforming. The multiplier is the tier.

## Order lines

Purposes: `ENTRY BUY`, `SWITCH SELL`, `STOP ORDER`, `STOP EXIT` (price already at or under the stop), `BUY-BACK`.

```
[spy] BUY-BACK sent: buy 106.60 SSO, limit 44.01
[qqq] STOP EXIT sent: sell 9.46 QQQ, limit 496.60 (price already under stop 498.10)
[spy] STOP ORDER sent: sell 106.60 SSO if price falls to 42.10
[qqq] STOP EXIT filled: sell 9.46 QQQ at 496.85
```

Partial fills repeat the purpose. Quantities show 2 decimals. The purpose is kept in memory only: after a restart, a fill of an earlier order shows without it.

## Left to the builder

Wording of cases not sampled above (same pattern).
