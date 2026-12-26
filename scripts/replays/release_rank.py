"""Replay: do five agents reading earnings releases pick better stocks than bull_bear?

Not a repo command; kept for the record. Spec `docs/superpowers/specs/2026-12-26-release-rank-replay-design.md`, which fixes
the decision rule before any result. Commands, from the repository root: `uv run python scripts/replays/release_rank.py
prepare`, then `run --pilot`, `run` and `score`.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence

LABELS = ("poor", "weak", "mixed", "good", "excellent")  # worst to best; only code turns them into 1-5
RATERS = ("demand", "cash", "edge")
MIN_QUOTE_CHARS = 20  # a shorter quote is found in any release and proves nothing
_PLAIN = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-"})


# --- the rules (pure) ----------------------------------------------------------------------------


def _plain(text: str) -> str:
    return " ".join(text.translate(_PLAIN).casefold().split())


def quote_found(quote: str, release: str) -> bool:
    """Whether the release says the quote, whatever its spacing, case, curly quotes and dashes."""
    plain = _plain(quote)
    return len(plain) >= MIN_QUOTE_CHARS and plain in _plain(release)


def after_skeptic(ratings: Mapping[str, str], cuts: Sequence[Mapping[str, str]], release: str) -> tuple[dict[str, str], int]:
    """The labels after the skeptic's cuts, and how many cuts were refused (not lower, or a quote the release lacks)."""
    labels, refused = dict(ratings), 0
    for cut in cuts:
        rater, label = cut["rater"], cut["label"]
        if LABELS.index(label) < LABELS.index(labels[rater]) and quote_found(cut["quote"], release):
            labels[rater] = label
        else:
            refused += 1
    return labels, refused


def total(labels: Mapping[str, str]) -> int:
    """The score of a release: the three labels as 1-5, added (3-15)."""
    return sum(LABELS.index(labels[rater]) + 1 for rater in RATERS)


def pick(scores: Mapping[str, float], order: Sequence[str], held: Collection[str], size: int = 10, keep: int = 15) -> list[str]:
    """The book: holdings still ranked `keep` or better by score stay, then the best of the others, `size` in all.

    `order` is the momentum order, best first, and breaks ties. A stock without a score is not eligible.
    """
    ranked = sorted((symbol for symbol in order if symbol in scores), key=lambda symbol: -scores[symbol])  # stable: ties keep `order`
    kept = [symbol for symbol in ranked[:keep] if symbol in held][:size]
    new = [symbol for symbol in ranked if symbol not in kept][: size - len(kept)]
    chosen = {*kept, *new}
    return [symbol for symbol in ranked if symbol in chosen]
