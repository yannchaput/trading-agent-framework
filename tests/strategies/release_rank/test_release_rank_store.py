"""What release_rank keeps on disk: its last review."""

from __future__ import annotations

from pathlib import Path

from trading_agent_strategies.release_rank.store import ReleaseRankState, StateStore


def test_the_state_comes_back_and_a_broken_one_is_empty(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "state.json")
    labels = {"demand": "good", "cash": "mixed", "edge": "weak"}
    state = ReleaseRankState(last_completed="2026-10-06", abandoned_streak=2, ratings={"AAA": {"accession": "acc-1", "labels": labels}})

    store.save(state)
    assert store.load() == state

    good = store.path.read_text()
    for broken in (good.replace('"2026-10-06"', "5"), good.replace('"mixed"', '"great"'), good.replace('"accession"', '"other"')):
        store.path.write_text(broken)
        assert store.load() == ReleaseRankState()


def test_a_backtest_starts_from_an_empty_state(tmp_path: Path) -> None:
    StateStore(tmp_path / "state.json").save(ReleaseRankState(abandoned_streak=2))

    assert StateStore(tmp_path / "state.json", fresh=True).load() == ReleaseRankState()
