#!/usr/bin/env bash
set -m  # enable job control so background children get their own process group
# Auto-restarting ingest wrapper. Native crashes (MLX/Metal/ONNX segfaults)
# can't be caught in Python, so we restart at the shell level. The ingest
# pipeline skips already-completed episodes via the DB, so each restart
# picks up where it left off.
#
# Usage: scripts/ingest-loop.sh <media_dir>

set -u

MEDIA_DIR="${1:-$HOME/Media/Malcolm}"
LOG_FILE="/tmp/malcom.log"
MAX_RESTARTS=50
restarts=0
child_pid=""

cd "$(dirname "$0")/.."

# Forward signals to the child so Ctrl+C actually stops the run instead of
# just killing the wrapper.
_forward_and_exit() {
    local sig=$1
    echo "=== ingest-loop: received $sig, forwarding to child $child_pid ===" | tee -a "$LOG_FILE" >&2
    if [ -n "$child_pid" ]; then
        # Send to the whole process group (negative pid) to catch uv → python → mlx workers
        kill -"$sig" "-$child_pid" 2>/dev/null || kill -"$sig" "$child_pid" 2>/dev/null
        # Give it a moment to exit cleanly, then hard-kill if still alive
        for _ in 1 2 3 4 5; do
            kill -0 "$child_pid" 2>/dev/null || break
            sleep 1
        done
        kill -9 "-$child_pid" 2>/dev/null
        kill -9 "$child_pid" 2>/dev/null
    fi
    exit 130
}
trap '_forward_and_exit INT' INT
trap '_forward_and_exit TERM' TERM

while true; do
    echo "=== ingest-loop: starting run $((restarts + 1)) at $(date) ===" | tee -a "$LOG_FILE" >&2
    # With `set -m` above, backgrounding the child gives it its own process group
    # (pgid == pid), so we can signal the whole tree via `kill -SIG -$pid`.
    # Process substitution: uv's stdout+stderr go through tee to both the log and
    # the terminal. `$!` captures uv's pid (not tee's), which is what we want for
    # signal forwarding and exit-code checking.
    #
    # - PYTHONUNBUFFERED=1: keep stderr line-buffered so progress appears live
    #   in the terminal instead of waiting for buffer flushes (the pipe into tee
    #   makes stderr block-buffered by default).
    # - </dev/null: with `set -m`, the child is in its own process group. If it
    #   touches the controlling tty (stdin), macOS sends SIGTTIN and the child
    #   gets suspended. Detaching stdin from the tty avoids that.
    PYTHONUNBUFFERED=1 uv run malcolm ingest "$MEDIA_DIR" </dev/null > >(tee -a "$LOG_FILE") 2>&1 &
    child_pid=$!
    wait "$child_pid"
    exit_code=$?
    child_pid=""

    if [ $exit_code -eq 0 ]; then
        echo "=== ingest-loop: completed successfully at $(date) ===" | tee -a "$LOG_FILE" >&2
        break
    fi

    restarts=$((restarts + 1))
    echo "=== ingest-loop: crashed with code $exit_code at $(date), restart $restarts/$MAX_RESTARTS ===" | tee -a "$LOG_FILE" >&2

    if [ $restarts -ge $MAX_RESTARTS ]; then
        echo "=== ingest-loop: max restarts reached, giving up ===" | tee -a "$LOG_FILE" >&2
        exit 1
    fi

    sleep 5
done
