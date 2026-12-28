#!/usr/bin/env bash
# Launches every strategy in STRATEGIES at once, each through run_trading_agent.sh,
# then waits for all of them and reports how many failed.
set -euo pipefail
# Job control: each background run gets its own process group and does not ignore Ctrl+C.
set -m

SUBSCRIPT="run_trading_agent.sh"
# One "<strategy> <mode> [janus|standalone]" entry per agent (default standalone); read back with `read -r` below.
STRATEGIES=("bull_bear live janus" "sector_pods live" "fallout_defensive_swing_leveraged live janus" "cross_momentum live janus" "sector_pods paper"
"fallout_defensive_swing_leveraged paper" "release_rank paper")

# Timestamped line on stdout, so the interleaved output of parallel agents stays readable.
log() {
    echo "[$(date '+%F %T')] $*"
}

# Runs one agent and logs its exit code. `|| status=$?` keeps `set -e` from aborting
# the launcher when an agent fails, so the other agents keep running.
run_strategy() {
    local status=0
    log "START $1 $2 $3"
    # Run the agent in a child bash, passing strategy ($1), mode ($2) and run mode ($3, as --janus or
    # --standalone). On failure, keep its exit code in `status` instead of letting `set -e` stop the launcher.
    bash "./scripts/$SUBSCRIPT" "$1" "$2" "--$3" || status=$?
    log "END $1 $2 $3 (exit code $status)"
    return "$status"
}

# PIDs of the background runs; with job control on, each PID is also its process group ID.
pids=()
# Ctrl+C or kill must stop the agents too, not only this launcher.
# `script` runs each agent in its own pseudo-terminal session: interrupt that session, as Ctrl+C
# would, so the agent shuts down cleanly. Killing `script` would kill the agent abruptly.
stop_all() {
    # Ignore further Ctrl+C/kill while shutting down, so the cleanup is not cut short.
    trap '' INT TERM
    log "Stopping all strategies..."
    for pid in "${pids[@]}"; do
        # Find the `script` process in this run's group. If it exists, send SIGINT to the
        # process group of its child (the agent's shell). Otherwise, send it to the run's
        # own group, which covers an agent that has not started yet.
        if script_pid=$(pgrep -g "$pid" -x script); then
            kill -INT -- "-$(pgrep -P "$script_pid")" 2>/dev/null || true
        else
            kill -INT -- "-$pid" 2>/dev/null || true # agent not started yet
        fi
    done
    # Wait for the agents to exit cleanly, then exit with 130 (the usual "stopped by Ctrl+C" code).
    wait
    exit 130
}
trap stop_all INT TERM

# Start every strategy in the background. `< /dev/null` stops each agent from reading the
# launcher's terminal input.
for strategy in "${STRATEGIES[@]}"; do
    read -r STRATEGY_NAME MODE RUN_MODE <<< "$strategy"
    RUN_MODE=${RUN_MODE:-standalone}
    run_strategy "$STRATEGY_NAME" "$MODE" "$RUN_MODE" < /dev/null &
    pids+=("$!")
done

# Wait for each run and count the ones that exited non-zero.
failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=$((failed + 1))
done

# Exit 1 if any agent failed, so the caller (a cron job or a person) can tell.
if [ "$failed" -gt 0 ]; then
    log "$failed of ${#STRATEGIES[@]} strategies failed."
    exit 1
fi
log "All strategies executed successfully."
