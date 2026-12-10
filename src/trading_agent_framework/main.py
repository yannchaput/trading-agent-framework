"""Command-line entry point: `agent [--window WINDOW | --start DATE --end DATE] [--janus | --standalone] <strategy> <live|paper|backtesting>`."""

import argparse
import logging
from datetime import datetime

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.text import Text

import trading_agent_framework as tr
from trading_agent_framework.backtesting.placeholder import PlaceholderBroker
from trading_agent_framework.backtesting.time_window import PredefinedWindow
from trading_agent_framework.brokers.base import Broker
from trading_agent_framework.brokers.factory import build_broker
from trading_agent_framework.brokers.janus.setup import supervise
from trading_agent_framework.config import find_project_root, load_strategy_env
from trading_agent_framework.config.env import BrokerKind, BrokerSettings, TradingMode
from trading_agent_framework.utils.clock import MARKET_TZ
from trading_agent_framework.utils.errors import BrokerError, ConfigurationError
from trading_agent_framework.utils.strategy_factory import NO_STRATEGIES_MESSAGE, available_strategies, build_strategy


def _refuse_tastytrade_sandbox() -> None:
    """Strategies never run against the Tastytrade sandbox: it clears trades and positions every 24 hours."""
    settings = BrokerSettings.from_env()
    if settings.kind is BrokerKind.TASTYTRADE and settings.is_paper:
        raise ConfigurationError(
            "BROKER=tastytrade with BROKER_API_IS_PAPER=true is the Tastytrade sandbox, which clears trades and positions "
            "every 24 hours: forward-test on Alpaca paper (BROKER=alpaca) and use BROKER=tastytrade with "
            "BROKER_API_IS_PAPER=false for live trading only"
        )


def _market_midnight(text: str) -> datetime:
    """Parse a `YYYY-MM-DD` argument into midnight in the market timezone, the form `PredefinedWindow` dates take."""
    try:
        return datetime.strptime(text, "%Y-%m-%d").replace(tzinfo=MARKET_TZ)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{text!r} is not a YYYY-MM-DD date") from exc


def _run_strategy(
    console: Console,
    trading_mode: TradingMode,
    strategy: str,
    window: PredefinedWindow | tuple[datetime, datetime] | None = None,
    janus: bool = False,
) -> None:
    """Load and run the selected strategy.

    Args:
        console (Console): the standard output
        trading_mode (TradingMode): the trading mode.
        strategy (str): the name of the strategy to run
        window (PredefinedWindow | tuple[datetime, datetime] | None): backtest window, or explicit (start, end), replacing the strategy's default;
            only valid in backtesting mode.
        janus (bool): run under the Janus portfolio manager; only valid in live and paper mode.

    Returns:
        None
    """
    if window is not None and trading_mode is not TradingMode.BACKTESTING:
        console.print(f"--window, --start and --end only apply in backtesting mode, not {trading_mode.value}", style="bold red")
        raise SystemExit(1)
    if janus and trading_mode is TradingMode.BACKTESTING:
        console.print("--janus applies to live and paper only", style="bold red")
        raise SystemExit(1)
    console.print(f"Running strategy: [bold cyan2]{strategy}[/bold cyan2] in [bold dark_red]{trading_mode.value}[/bold dark_red] mode")

    project_root = find_project_root()
    # Get environment file
    load_strategy_env(strategy, trading_mode.value, project_root)
    if trading_mode is TradingMode.BACKTESTING:
        broker: Broker = PlaceholderBroker(strategy)
    else:
        try:
            if not janus:  # under Janus the broker comes from the Janus config's Alpaca keys, not the strategy's BROKER
                _refuse_tastytrade_sandbox()
            broker = supervise(lambda env: build_broker(strategy, env=env), strategy, trading_mode, janus, project_root)
        except (ConfigurationError, BrokerError) as exc:
            console.print(str(exc), style="bold red")
            raise SystemExit(1) from exc
    built = build_strategy(strategy, broker, trading_mode, window)
    if built is None:
        return

    # run strategy according to the trading mode
    built.run_strategy()


def main() -> None:
    """Main entry point of the program.

    It checks the command-line arguments for the strategy name and trading mode, validates them, and then runs the selected strategy.
    """
    # Temporary bootstrap logger: root has no handlers until setup_strategy_logging
    # runs (inside Strategy.run_strategy), so early config-loading logs (e.g.
    # load_strategy_env, build_strategy) would otherwise be dropped.
    logging.basicConfig(level=logging.INFO)

    console = Console()
    panel_text = Text()
    panel_text.append("🤖 Yann trading bot 🤖", style="bold green")
    panel_text.append(f"\nversion: {tr.__version__}")
    panel_text.justify = "center"
    banner = Panel(
        panel_text,
        title="",
        border_style="cyan",
        expand=False,
        box=box.SQUARE,
        padding=(1, 3),
    )
    console.print(banner, "\n")

    strategies = available_strategies()
    if not strategies:
        console.print(f"Error: {NO_STRATEGIES_MESSAGE}", style="bold red")
        raise SystemExit(1)

    def print_available_strategies():
        """Print the installed strategies, found through the entry points."""
        for name in sorted(strategies):
            console.print(f"  - {name}", style="white")

    def print_available_trading_modes():
        """Print the available trading modes from the TradingMode enum."""
        for mode in TradingMode:
            console.print(f"  - {mode.value}", style="magenta")

    parser = argparse.ArgumentParser(prog="agent")
    parser.add_argument("strategy", nargs="?")
    parser.add_argument("trading_mode", nargs="?")
    parser.add_argument("--window", choices=[window.value for window in PredefinedWindow], help="backtest window replacing the strategy's default (backtesting only)")
    parser.add_argument("--start", type=_market_midnight, metavar="YYYY-MM-DD", help="first day of the backtest, replacing the strategy's default (needs --end; backtesting only)")
    parser.add_argument("--end", type=_market_midnight, metavar="YYYY-MM-DD", help="last day of the backtest, replacing the strategy's default (needs --start; backtesting only)")
    run_mode = parser.add_mutually_exclusive_group()
    run_mode.add_argument("--janus", action="store_true", help="run under the Janus portfolio manager (live/paper, Alpaca)")
    run_mode.add_argument("--standalone", action="store_true", help="run alone on the strategy's own account (default)")
    args = parser.parse_intermixed_args()
    if (args.start is None) != (args.end is None):
        parser.error("--start and --end go together")
    if args.start is not None and args.window is not None:
        parser.error("--start/--end and --window are exclusive")
    if args.start is not None and args.start >= args.end:
        parser.error("--start must be before --end")
    window = (args.start, args.end) if args.start is not None else PredefinedWindow(args.window) if args.window else None

    # Check if the strategy and the trading mode are provided as command-line arguments
    if args.strategy is None or args.trading_mode is None:
        # The "[" need to be escaped in the console to avoid being interpreted as optional arguments by the shell
        # The closing bracket does not need to be escaped because it is not interpreted as an optional argument by the shell.
        console.print("Usage: agent \\[--window window] \\[--janus|--standalone] \\[strategy_name] \\[trading_mode]", style="bold red")
        console.print("Available strategies:", style="bold white")
        print_available_strategies()
        console.print("Available trading modes:", style="bold magenta")
        print_available_trading_modes()
        raise SystemExit(1)

    # Check if the provided strategy name is valid
    strategy = args.strategy
    if strategy not in strategies:
        console.print(f"Invalid strategy name: {strategy}", style="bold red")
        console.print("Available strategies:", style="bold yellow")
        print_available_strategies()
        raise SystemExit(1)

    # check if the provided trading mode is valid
    trading_mode = args.trading_mode
    if trading_mode not in [mode.value for mode in TradingMode]:
        console.print(f"Invalid trading mode: {trading_mode}", style="bold red")
        console.print("Available trading modes:", style="bold yellow")
        print_available_trading_modes()
        raise SystemExit(1)

    # Get the trading mode from the command-line argument and convert it to the TradingMode enum
    enum_mode = TradingMode(trading_mode)
    _run_strategy(console, enum_mode, strategy, window, args.janus)


if __name__ == "__main__":
    main()
