# bull_bear: averaged bull and bear ratings, a judge replay

Date: 2026-11-28. Status: **FAILED, not kept** (see Outcome). The rule was fixed before any replay result.

## Outcome (2026-11-28)

Cancelled by the user at 64 of 109 reviews (through 2025-11-18): not worth the GPU electricity for so uncertain a
result. The frozen rule was never applied to the full run; marking the test failed is the user's decision. Interim
numbers when stopped, with all three tests failing:

| Horizon | d (averaged - singles) | Rerun noise | Student t | Newey-West(3) t |
|---|---|---|---|---|
| 20 sessions (gate) | -0.29% | -0.05% | -1.06 | -1.07 |
| 5 sessions | -0.14% | -0.19% | -1.80 | - |

20-session `in` returns: 5.10% and 5.16% (single arms), 4.84% (averaged). The three runs agreed on 71% of bull and 72%
of bear ratings, almost never gave one stock both low and high, and the averaged book differed from a single arm's by
under one stock per review. A weak hint that averaging does worse, not proof. About 550 s per review.

## Intent

Make bull_bear pick better stocks by reducing the noise of a single bull and bear pass. Today each review runs the bull
once and the bear once; their low/medium/high ratings are noisy (same inputs rerun change about 7% of the judge's
verdicts). The 2026-11-16 study found the bull's conviction is the best predictor of forward returns among candidates,
and that summing three bull ratings (from three separate 2Y runs) predicted better than one: rank correlation +0.102 vs
+0.079 at 20 sessions (t 3.4). This replay tests whether averaging three bull and three bear passes, then handing the
judge the averaged labels, improves the judge's book. The decision is taken on this replay alone, not on paper trading.

## Goals, non-goals, anti-goals

- Goal: a KEEP / DROP verdict on averaged ratings, from a rule fixed in this document before any result exists.
- Non-goals: no strategy change in this work (a KEEP leads to a separate spec that runs the bull and bear three times in
  `graph.py`); no 5Y replay; no change to any prompt.
- Anti-goals: the judge never sees a number (the user's rule: LLMs are poor with numbers; code averages, the judge gets
  a label); no peeking at results before the rule is frozen; no replay longer than about a day of GPU time.

## Constraints

- Source run: `logs/bull_bear/backtesting/2026-11-14_075902_backtesting` (2Y, 2024-09-03..2026-09-29, 109 reviews, none
  abandoned, `research_news` on). It predates the Benzinga archive drop (11-15..11-17), so its research notes carry real
  news. Runs from 11-17 on have almost no pre-2026-04 news (11-17) or GDELT titles only (11-26), and 11-27 is news-off.
- The researcher is not rerun: every arm uses the logged fact sheets and notes from `backtest.log` (`parse_log` of
  `scripts/replays/bull_bear_bear_balance.py`, checked: 109 bull, bear and judge contexts parse, fact sheets carry today's
  fundamentals fields). Previous verdicts are the logged ones (no verdict chain across reviews), as in every earlier replay.
- Prompts and agent settings are today's (`prompts.py`, `BullBearParams`), on the LLM server the env file points at.
- Caveat: the 11-14 run is one of the three 2Y runs the averaging evidence came from. The replay draws fresh bull, bear
  and judge outputs, so it is not the same data, but the window is not unseen.

## Approaches considered

- A. Three bull and bear runs, one judge that sees the combined ratings. **Picked by the user**, with the change that
  code averages the ratings and converts the mean back to a label, so the judge's prompt and inputs keep their form.
- B. Three full debates (bull, bear, judge), stock in if 2 of 3 judges say in. No prompt change, but about 3x the cost,
  and it votes on the judge instead of feeding it the stronger signal (the bull's conviction).
- C. Book from summed bull ratings, no judge. Simplest, but drops the judge, which the user wants to keep as the final
  decision-maker.

## Design

Script `scripts/replays/bull_bear_averaged_ratings.py`, built like `scripts/replays/bull_bear_anonymized.py` (reuses
`bull_bear_bear_balance.py` for `parse_log`, `_server_up`, `_load_env`; same `_Debate.stage` retry logic; resumable
results file; `run` then `score` subcommands).

Per review, three arms, sharing runs to save GPU time:

| Arm | Bull and bear | Judge |
|---|---|---|
| `single-1` | bull run 1, bear run 1 | judge on them, as today |
| `single-2` | bull run 2, bear run 2 | judge on them, as today (the rerun-noise arm) |
| `averaged` | runs 1, 2 and a third run 3 | judge on the averaged labels |

Averaging (code, per stock, bull and bear apart): low = 1, medium = 2, high = 3; mean of the three; label low if
mean < 1.5, high if mean > 2.5, else medium (with three runs the mean is never exactly 1.5 or 2.5, so no tie rule).
The judge gets, per stock, the averaged label in the usual `conviction` / `risk` field, and one `argument` per side
(and the bear's `concern`), taken from the run whose rating is nearest the mean, ties to the earliest run (1, 2, 3).
Shortcut: on a low/high split (e.g. 1, 1, 3 -> medium) no run matches the label, so the argument comes from a run rated
one level away; counted and reported.

A review counts only if every stage of every arm completed (bull and bear runs 1-3, three judges). More than 5 failed
reviews voids the replay (109 reviews; the anonymized replay allowed 3 of 35).

## The rule (frozen 2026-11-28)

Per review and arm, A = mean forward return of the judge's `in` stocks, from the open of the first session after the
review to the open 20 sessions later (`batch/agent_scores.forward_returns`, Yahoo opens). Arms share the candidates, so
raw and excess-over-candidates differences are the same. d = A(averaged) - mean(A(single-1), A(single-2));
noise = A(single-1) - A(single-2).

KEEP if all three hold, else DROP:
1. mean(d) > 0;
2. Newey-West t of d >= 1 (3 lags: weekly reviews, 20-session returns; the user chose 1 over 2 on 2026-11-28, since
   109 reviews may not give a modest real gain t >= 2; same bar as the paper judge rule);
3. mean(d) > |mean(noise)| (beyond rerun noise).

Reported, not gating: the same at 5 sessions; a compounded 5-session book per arm; in-count per arm; verdict agreement
between arms; the bull's high - low and the bear's low - high spreads for averaged labels vs single runs; label
distribution (single vs averaged); split-case count.

## Cost

Measured on the anonymized replay: median 163 s per arm-review (one bull, bear and judge, news-off notes). Here per
review: two single arms (about 330 s), one more bull and bear run and one judge (about 160 s): about 8 minutes, about
15 hours for 109 reviews (news notes are longer: estimate, to be read from the first reviews).

## Outputs

Results `docs/superpowers/replays/data/averaged_ratings_results.jsonl` and report
`docs/superpowers/replays/2026-11-28-bull-bear-averaged-ratings.md` in the main checkout (`docs/` is local only; this
spec is force-added). A small test file `scripts/replays/test_bull_bear_averaged_ratings.py` covers the averaging and
argument choice (pure functions).

## Left to the builder

Code layout inside the script, log lines, report formatting.
