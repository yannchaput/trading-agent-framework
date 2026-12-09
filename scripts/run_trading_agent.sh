#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

echo "Script directory: $SCRIPT_DIR"
echo "Project directory: $PROJECT_DIR"

# Show help if no arguments are provided
if [ $# -eq 0 ] || [ "$1" = "--help" ]; then
    uv run python -m trading_agent_framework.main --help
    exit 0
fi

if [ $# -lt 2 ]; then
    echo "illegal number of parameters"
    echo "Usage: <command> [strategy_name] [backtest|paper|live] [--janus|--standalone] [extra_args...]"
    exit 1

fi
STRATEGY="${1:-bull_bear}"
MODE_INPUT="${2:-backtest}"
shift 2                    # drop the first two arguments
EXTRA_ARGS=()
EXTRA_ARGS=("$@")

case "$MODE_INPUT" in
    backtest|backtesting)   
        MODE="backtesting" ;;
    paper|paper_trading)    
        MODE="paper" ;;
    live|live_trading)      
        MODE="live" ;;
    *)
        echo "Usage: <command> [strategy_name] [backtest|paper|live] [--janus|--standalone] [extra_args...]"
        echo "Unknown trading mode: $MODE_INPUT"
        exit 1
        ;;
esac

OUTPUT_FILE="./logs/agent_${STRATEGY}_$MODE.log"
echo "Script output will be logged in $OUTPUT_FILE"

# Make sure we're in the project directory to run the command
cd "$PROJECT_DIR"
echo "We are in the project directory: $(pwd)"

# Make sure the core and strategies packages (editable, from source) are installed
uv sync --all-packages --extra dashboard

echo "Running $STRATEGY in $MODE mode..."
EXTRA_QUOTED=""
if [ ${#EXTRA_ARGS[@]} -gt 0 ]; then
    printf -v EXTRA_QUOTED ' %q' "${EXTRA_ARGS[@]}"
fi
# Run under a pseudo-terminal (`script`) so ANSI colors (rich + Lumibot's
# termcolor-based log_message) are preserved; a pipe via `tee` would make both
# libraries strip them. We send the typescript to /dev/null and pipe script's
# stdout through tee instead, so the log file stays free of script's own
# "Script started/done" header/footer. `-e` + `pipefail` propagate the child's
# exit code.
script -qefc "uv run python -m trading_agent_framework.main \"$STRATEGY\" \"$MODE\"$EXTRA_QUOTED" /dev/null | tee "$OUTPUT_FILE"
