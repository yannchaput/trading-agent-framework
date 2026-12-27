"""The rules in code: labels to scores, the skeptic's quotes, and which stocks enter the book."""

from __future__ import annotations

from trading_agent_strategies.release_rank.scoring import after_skeptic, build_book, pick, quote_found, total

RELEASE = "Net revenue fell 12% to $3.1 billion. We expect full-year margins to decline."


def test_the_three_labels_are_added_as_1_to_5() -> None:
    assert total({"demand": "poor", "cash": "poor", "edge": "poor"}) == 3
    assert total({"demand": "excellent", "cash": "good", "edge": "mixed"}) == 12


def test_a_quote_is_found_whatever_its_spacing_and_case_but_a_short_one_proves_nothing() -> None:
    assert quote_found("we expect  FULL-YEAR margins to decline", RELEASE)
    assert not quote_found("we expect margins to collapse next year", RELEASE)
    assert not quote_found("Net revenue", RELEASE)


def test_the_skeptic_can_only_lower_a_label_and_only_with_a_real_quote() -> None:
    ratings = {"demand": "good", "cash": "mixed", "edge": "good"}
    quote = "We expect full-year margins to decline"
    cuts = [
        {"rater": "edge", "label": "weak", "quote": quote},
        {"rater": "cash", "label": "good", "quote": quote},  # raises the label
        {"rater": "demand", "label": "poor", "quote": "a sentence that the release never says"},
    ]

    assert after_skeptic(ratings, cuts, RELEASE) == {"demand": "good", "cash": "mixed", "edge": "weak"}


def test_the_best_scores_are_picked_and_momentum_breaks_ties() -> None:
    assert pick({"A": 9, "B": 12, "C": 9, "D": 5}, order=["A", "B", "C", "D"], held=(), size=3, keep=4) == ["B", "A", "C"]


def test_a_holding_stays_until_it_falls_below_the_keep_rank() -> None:
    scores = {"A": 15, "B": 14, "C": 13, "D": 12}

    assert pick(scores, order=list("ABCD"), held={"C"}, size=2, keep=3) == ["A", "C"]
    assert pick(scores, order=list("ABCD"), held={"D"}, size=2, keep=3) == ["A", "B"]


def test_a_holding_whose_release_could_not_be_scored_keeps_its_place() -> None:
    book = build_book({"A": 15, "B": 14, "C": 13}, order=["A", "B", "C", "X", "Y"], held={"X"}, unscored={"X", "Y"}, size=2, keep=3)

    assert book == ["X", "A"]  # X is held: an outage must not sell it; Y is not held: it is only left out
