#!/usr/bin/env bash
set -euo pipefail

echo "### Running strategy dashboard ###"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

echo "Script directory: $SCRIPT_DIR"
echo "Project directory: $PROJECT_DIR"

# Make sure we're in the project directory to run the command
cd "$PROJECT_DIR"
echo "We are in the project directory: $(pwd)"

# --all-packages keeps the strategies package (a plain sync would remove it)
uv sync --quiet --all-packages --extra dashboard
uv run python -m trading_agent_framework.dashboard.cli
