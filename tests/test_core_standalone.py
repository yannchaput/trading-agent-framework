import subprocess
import sys

CODE = """
import sys
import trading_agent_framework.main
import trading_agent_framework.utils.strategy_factory
print(",".join(sorted(name for name in sys.modules if name.startswith("trading_agent_strategies"))))
"""


def test_importing_the_core_does_not_import_the_strategies_package() -> None:
    result = subprocess.run([sys.executable, "-c", CODE], capture_output=True, text=True, check=True)

    assert result.stdout.strip() == ""
