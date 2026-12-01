"""Every package of the core and of the strategies distribution exposes `__version__ = get_version(<its distribution name>)`.

The check is static (the `__init__.py` source is parsed, never imported) so it also covers packages that need an
optional dependency, such as the dashboard.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
# package root -> the distribution name its `__init__.py` files pass to `get_version`
PACKAGE_DISTRIBUTIONS = {
    REPO_ROOT / "src" / "trading_agent_framework": "trading_agent_framework",
    REPO_ROOT / "packages" / "strategies" / "src" / "trading_agent_strategies": "trading-agent-strategies",
}
INIT_FILES = sorted(path for root in PACKAGE_DISTRIBUTIONS for path in root.rglob("__init__.py") if "__pycache__" not in path.parts)


def _root_of(path: Path) -> Path:
    return next(root for root in PACKAGE_DISTRIBUTIONS if root in path.parents)


def _is_the_version_assignment(node: ast.stmt, distribution: str) -> bool:
    """`__version__ = get_version("<distribution>")`, exactly."""
    if not (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "__version__"):
        return False
    call = node.value
    return (
        isinstance(call, ast.Call)
        and isinstance(call.func, ast.Name)
        and call.func.id == "get_version"
        and len(call.args) == 1
        and isinstance(call.args[0], ast.Constant)
        and call.args[0].value == distribution
        and not call.keywords
    )


def _imports_get_version(tree: ast.Module) -> bool:
    return any(isinstance(node, ast.ImportFrom) and any(alias.name == "get_version" and alias.asname is None for alias in node.names) for node in ast.walk(tree))


def test_every_package_directory_has_an_init_file() -> None:
    """A directory of modules without `__init__.py` would be a namespace package that this test (and the version) cannot see."""
    missing = [
        directory.relative_to(root.parent).as_posix()
        for root in PACKAGE_DISTRIBUTIONS
        for directory in sorted(root.rglob("*"))
        if directory.is_dir() and "__pycache__" not in directory.parts and any(directory.glob("*.py")) and not (directory / "__init__.py").exists()
    ]
    assert missing == []


@pytest.mark.parametrize("init_file", INIT_FILES, ids=lambda path: path.relative_to(_root_of(path).parent).parent.as_posix())
def test_the_package_defines_its_version(init_file: Path) -> None:
    distribution = PACKAGE_DISTRIBUTIONS[_root_of(init_file)]
    tree = ast.parse(init_file.read_text(encoding="utf-8"))

    assert any(_is_the_version_assignment(node, distribution) for node in tree.body), f'{init_file} lacks __version__ = get_version("{distribution}")'
    assert _imports_get_version(tree), f"{init_file} does not import get_version"
