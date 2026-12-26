# release_rank: ratings replay (short design)

Source idea: `docs/studies/Next agentic equity strategy release_rank.pdf`. Branch `research/release-rank`.

## Intent

Find out whether release_rank picks better stocks than bull_bear. Both live on momentum and fundamentals, and only one
should stay. This is a replay: no strategy, no orders, no trading code.

**Not goals:** building the strategy, changing bull_bear, proving an absolute yearly return.
**Failure would be:** choosing a winner on luck, or changing the rules after seeing results.

## Approaches

| | Trade-off |
|---|---|
| **A. Replay the ratings, build only if they win (picked by the user)** | Cheap; simplified trading, so a win still needs full backtests |
| B. Build the strategy, backtest both | Most realistic; all the code up front, 2-3 runs per strategy because of run-to-run noise |
| C. Give bull_bear the release as evidence | No twin strategy; does not test scores and code replacing the judge |

## What is replayed

- **Weeks:** the 118 reviews from 2024-09-03 to 2026-12-01 of the bull_bear runs `2026-12-23_004740` and
  `2026-12-25_173734` (same model as the replay, delisted stocks included).
- **Shortlists:** the momentum top 30 of each week (point-in-time list, today's filters), and each run's own debated stocks.
- **Release:** the newest 8-K with item 2.02 accepted before Tuesday 12:00 ET, at most 120 days old. Company ids are those
  of the time. A stock without one is left out and counted (about 18% of the top 30 on cached filings, mostly foreign).
- **Size:** about 654 distinct releases, each scored once and reused until the next one. Five calls each, about 3,300 calls.

## Agents (per release)

1. **Reader:** reads the release and returns dated facts. No opinion.
2. **Three raters**, separately, from the reader's facts: demand and guidance; cash and financing; competitive edge.
3. **Skeptic:** sees the release, the facts and the three labels. It may lower a label, never raise it, and must quote the
   release. Code checks that the quote is in the text; otherwise the label stays.

No tools except submit, no news, no prices. Agents never see a number for a label, nor whether a stock is held.

**Labels** (user's choice: five levels, not the sector_pods scale). Code maps them to 1-5:

| Label | Demand and guidance | Cash and financing | Competitive edge |
|---|---|---|---|
| poor | demand falling, or guidance cut | cash need in sight, or heavy dilution or debt | losing customers, share or pricing |
| weak | slowing, or guidance soft | burning cash, or debt rising | margins, pricing or retention slipping |
| mixed | good and bad balance out, or not stated | the same | the same |
| good | growing, guidance kept or raised slightly | funds itself, sound balance sheet | margins, pricing, retention or share improving |
| excellent | speeding up, guidance clearly raised | strong and rising cash generation | several of these clearly improving together |

**Score** = sum of the three labels after the skeptic (3-15). Ties go to the better momentum rank.

## Books compared

Same rules for all: equal weights of 9.8%, the rest in SHV, traded at the next session's open, 10 bp per side.

1. **release_rank, top 30:** 10 best scores, each held until it falls below rank 15 by score.
2. **release_rank, bull_bear's shortlist:** the same rule on the debated stocks.
3. **bull_bear:** the logged book of each of the two runs, averaged.
4. **Momentum top 10:** no agents, same holding rule.
5. **Random 10 of the scored top 30:** 1,000 draws, to show what luck gives.

Book 1 against 2 separates the agents' effect from the wider list's.

## Decision, fixed before any result

**Go on** only if book 1 meets all three:

1. **No worse than bull_bear:** it returns more, and its largest fall is not deeper.
2. **Better than chance:** it beats at least 2 in 3 of the 1,000 random books from the same top 30.
3. **The labels point the right way:** over all the scored top-30 stocks, the mean weekly rank correlation between score and
   return over the next 20 sessions is above zero.

Otherwise **stop: bull_bear stays**. A tie is a stop. Book 2 and the momentum top 10 are reported, not judged: a second book
would give luck a second chance.

Changed by the user on 2026-12-26, before any agent result. The first rule asked for t >= 1 on the weekly gap to bull_bear
(about +204% where bull_bear made +100%) and for more than the momentum top 10: too high for a small edge, now that both
strategies may be kept, on two brokers.

A pass does not replace bull_bear and does not prove an edge. It only allows the next steps: the same replay on 2020-01 to
2021-05 (where dropping the judge hurt), then the strategy and 2-3 full backtests against bull_bear.

**Reported, not decisive:** correlation of the scores with 5- and 20-session returns next to the bull's on the same stocks
(the PDF asked for 0.08 with t >= 2); results without the skeptic; results by release age; results by half.

If the scores rank stocks better than the bull but the books fail, approach C becomes the next idea to discuss.

## Safeguards

- **Pilot first:** 20 releases, spread over the window, to measure time and read the answers. If one label takes more than
  70% of a rater's answers, the prompt is fixed then, before any return is computed. The full run starts only if it fits in
  about a day.
- **Frozen after the pilot:** prompts and rules.
- **Failures:** one forced retry, then the release is unscored. More than 5% unscored voids the replay.
- **Resumable:** one result line per release, so a stopped run continues.
- **GPU:** starts only when the running 10-year bull_bear backtest has finished.

## Known limits

- **Model memory:** Qwen4 came out in December 2026 with no published cutoff, so it may know these weeks. Both sides use it,
  which helps the comparison, but absolute returns prove nothing.
- Weights are reset every week, and cooldowns and trade bands are not simulated, for bull_bear's book either.
- The window is one period, already studied many times.
- **Wrong or empty documents:** about 25 of the 792 releases (3%) are not a full earnings release (an appointment, a date
  announcement, a link to a shareholder letter). Left as they are: they mostly get "mixed", so they rarely enter the book, but
  they can hide an older, real release.

**Prompts frozen on 2026-12-27** after two pilots on the same 20 releases, version `964dfab3adf2`, before any return was
computed. After the first, the edge rater looks at margins, pricing, retention and share (it gave "good" to 85%), and the
skeptic's quote must fit the topic and change the whole picture (it had cut a label in 14 of 20 releases).

## Left to the builder

One script, `scripts/replays/release_rank.py`, with small tests for the quote check, the score, the holding rule and the
release date cut-off. It reuses the SEC release reader, the agent manager, the shared momentum scoring and the bull_bear
scoring helpers. `scripts/bull_bear/rank_only_stress.py` has the book simulator but no longer imports (`download_batch` is
gone), so the plan repairs that import or moves the simulator. Data and report are committed on the branch, under `docs/superpowers/replays/`.
