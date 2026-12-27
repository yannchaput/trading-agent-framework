"""What release_rank keeps: the last review, and the scores of releases already read."""

from __future__ import annotations

from pathlib import Path

from trading_agent_strategies.release_rank.store import ReleaseRankState, ScoreStore, StateStore

LABELS = {"demand": "good", "cash": "mixed", "edge": "weak"}


def test_the_state_comes_back_and_a_broken_one_is_empty(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "state.json")
    state = ReleaseRankState(last_completed="2026-10-06", abandoned_streak=2)

    store.save(state)
    assert store.load() == state

    store.path.write_text('{"version": 1, "last_completed": 5, "abandoned_streak": 0}')
    assert store.load() == ReleaseRankState()


def test_a_backtest_starts_from_an_empty_state(tmp_path: Path) -> None:
    StateStore(tmp_path / "state.json").save(ReleaseRankState(abandoned_streak=2))

    assert StateStore(tmp_path / "state.json", fresh=True).load() == ReleaseRankState()


def test_a_score_is_found_again_by_a_later_run(tmp_path: Path) -> None:
    path = tmp_path / "scores.jsonl"
    ScoreStore(path, model="qwen", prompts="v1").add("acc-1", {"labels": LABELS})

    assert ScoreStore(path, model="qwen", prompts="v1").labels("acc-1") == LABELS
    assert ScoreStore(path, model="qwen", prompts="v1").labels("acc-2") is None


def test_a_score_of_another_model_or_of_other_prompts_is_not_reused(tmp_path: Path) -> None:
    path = tmp_path / "scores.jsonl"
    ScoreStore(path, model="qwen", prompts="v1").add("acc-1", {"labels": LABELS})

    assert ScoreStore(path, model="other", prompts="v1").labels("acc-1") is None
    assert ScoreStore(path, model="qwen", prompts="v2").labels("acc-1") is None


def test_a_half_written_line_is_skipped(tmp_path: Path) -> None:
    path = tmp_path / "scores.jsonl"
    ScoreStore(path, model="qwen", prompts="v1").add("acc-1", {"labels": LABELS})
    with path.open("a") as file:
        file.write('{"accession": "acc-2", "mod\n[]\n{"accession": "acc-3", "model": "qwen", "prompt_version": "v1", "labels": {"demand": "great"}}\n')

    store = ScoreStore(path, model="qwen", prompts="v1")

    assert store.labels("acc-1") == LABELS
    assert store.labels("acc-2") is None and store.labels("acc-3") is None
