#!/usr/bin/env bash
set -euo pipefail
# Job control: each background run gets its own process group and does not ignore Ctrl+C.
set -m

SUBSCRIPT="run_trading_agent.sh"
STRATEGIES=("bull_bear live" "fallout_defensive_swing live" "bull_bear paper" "sector_pods paper")

log() {
    echo "[$(date '+%F %T')] $*"
}

run_strategy() {
    local status=0
    log "START $1 $2"
    bash "./scripts/$SUBSCRIPT" "$1" "$2" || status=$?
    log "END $1 $2 (exit code $status)"
    return "$status"
}

pids=()
# Ctrl+C or kill must stop the agents too, not only this launcher.
# `script` runs each agent in its own pseudo-terminal session: interrupt that session, as Ctrl+C
# would, so the agent shuts down cleanly. Killing `script` would kill the agent abruptly.
stop_all() {
    trap '' INT TERM
    log "Stopping all strategies..."
    for pid in "${pids[@]}"; do
        if script_pid=$(pgrep -g "$pid" -x script); then
            kill -INT -- "-$(pgrep -P "$script_pid")" 2>/dev/null || true
        else
            kill -INT -- "-$pid" 2>/dev/null || true # agent not started yet
        fi
    done
    wait
    exit 130
}
trap stop_all INT TERM

for strategy in "${STRATEGIES[@]}"; do
    read -r STRATEGY_NAME MODE <<< "$strategy"
    run_strategy "$STRATEGY_NAME" "$MODE" < /dev/null &
    pids+=("$!")
done

failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=$((failed + 1))
done

if [ "$failed" -gt 0 ]; then
    log "$failed of ${#STRATEGIES[@]} strategies failed."
    exit 1
fi
log "All strategies executed successfully."
