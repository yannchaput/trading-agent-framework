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
    assert pick({"A": 9, "B": 12, "C": 9, "D": 5}, order=["A", "B", "C", "D"], held=(), size=3, min_gain=2) == ["B", "A", "C"]


def test_a_holding_is_replaced_only_by_a_stock_at_least_two_points_better() -> None:
    assert pick({"NEW": 12, "OLD": 11}, order=["NEW", "OLD"], held={"OLD"}, size=1, min_gain=2) == ["OLD"]
    assert pick({"NEW": 13, "OLD": 11}, order=["OLD", "NEW"], held={"OLD"}, size=1, min_gain=2) == ["NEW"]


def test_the_weakest_holding_leaves_first() -> None:
    scores = {"NEW": 14, "A": 12, "B": 11, "C": 13}

    assert set(pick(scores, order=["NEW", "A", "B", "C"], held={"A", "B", "C"}, size=3, min_gain=2)) == {"NEW", "A", "C"}


def test_a_holding_whose_release_could_not_be_scored_keeps_its_place() -> None:
    book = build_book({"A": 15, "B": 14, "C": 13}, order=["A", "B", "C", "X", "Y"], held={"X"}, unscored={"X", "Y"}, size=2, min_gain=2)

    assert book == ["X", "A"]  # X is held: an outage must not sell it; Y is not held: it is only left out
