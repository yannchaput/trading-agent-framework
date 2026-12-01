from pathlib import Path

import pytest

from trading_agent_framework.config import find_project_root
from trading_agent_strategies.common.batch_us_stock_universe import default_output_dir


def test_default_output_dir_is_data_universe_under_the_repo_root() -> None:
    assert default_output_dir() == find_project_root() / "data" / "universe"
    assert (default_output_dir().parent.parent / "pyproject.toml").is_file()


def test_default_output_dir_follows_the_working_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path.resolve()
    (root / "pyproject.toml").write_text("")
    monkeypatch.chdir(root)

    assert default_output_dir() == root / "data" / "universe"
