"""The rules in code: labels to a score, the check of the skeptic's quotes, and the choice of the book (pure).

No agent ever sees a number: they give labels, and only this module turns them into 1-5.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping, Sequence

LABELS = ("poor", "weak", "mixed", "good", "excellent")  # worst to best
RATERS = ("demand", "cash", "edge")
MIN_QUOTE_CHARS = 20  # a shorter quote is found in any release and proves nothing

_INVISIBLE = str.maketrans(dict.fromkeys("\u00ad\u200b\u200c\u200d\u2060\ufeff"))  # soft hyphen and zero-width characters
_PLAIN = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', **dict.fromkeys("\u2010\u2011\u2012\u2013\u2014\u2015\u2212", "-")})


def clean(text: str) -> str:
    """The text without invisible characters, and every odd space a plain one; line breaks stay."""
    return re.sub(r"[^\S\n]+", " ", text.translate(_INVISIBLE))


def _comparable(text: str) -> str:
    """The text without spaces, case, curly quotes or long dashes: a release turned from HTML has "$ 3.1" and "Inc ."."""
    return "".join(clean(text).translate(_PLAIN).casefold().split())


def quote_found(quote: str, release: str) -> bool:
    """Whether the release says the quote, whatever its spacing, case, quotes and dashes."""
    return len(quote.strip()) >= MIN_QUOTE_CHARS and _comparable(quote) in _comparable(release)


def after_skeptic(ratings: Mapping[str, str], cuts: Sequence[Mapping[str, str]], release: str) -> dict[str, str]:
    """The labels after the skeptic's cuts; a cut that is not lower, or whose quote the release lacks, is ignored."""
    labels = dict(ratings)
    for cut in cuts:
        rater, label = cut["rater"], cut["label"]
        is_lower = LABELS.index(label) < LABELS.index(labels[rater])
        if is_lower and quote_found(cut["quote"], release):
            labels[rater] = label
    return labels


def total(labels: Mapping[str, str]) -> int:
    """The score of a release: its three labels as 1-5, added (3-15)."""
    return sum(LABELS.index(labels[rater]) + 1 for rater in RATERS)


def pick(scores: Mapping[str, int], order: Sequence[str], held: Collection[str], size: int, keep: int) -> list[str]:
    """The `size` stocks to hold: the holdings still ranked `keep` or better by score, then the best of the others.

    `order` is the momentum order, best first: it breaks ties. A stock without a score is never picked.
    """
    scored = [symbol for symbol in order if symbol in scores]
    ranked = sorted(scored, key=lambda symbol: -scores[symbol])  # a stable sort: ties stay in momentum order
    staying = [symbol for symbol in ranked[:keep] if symbol in held][:size]
    others = [symbol for symbol in ranked if symbol not in staying]
    chosen = {*staying, *others[: size - len(staying)]}
    return [symbol for symbol in ranked if symbol in chosen]


def build_book(scores: Mapping[str, int], order: Sequence[str], held: Collection[str], unscored: Collection[str], size: int, keep: int) -> list[str]:
    """The stocks to hold after a review.

    A holding whose release could not be read or scored (`unscored`) keeps its place: an outage must not sell it.
    """
    on_hold = [symbol for symbol in order if symbol in held and symbol in unscored][:size]
    return on_hold + pick(scores, order, held, size - len(on_hold), keep)
