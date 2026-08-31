#!/bin/bash
# process_logger.sh
OUTFILE="process_log_$(date +%Y%m%d_%H%M%S).log"
INTERVAL=60  # seconds
TARGET_PATTERN="drivers/run-all.py"
WAIT_INTERVAL=1  # how often to poll while waiting for it to start

echo "=== $(date '+%Y-%m-%d %H:%M:%S.%N') === Waiting for $TARGET_PATTERN to start..." >> "$OUTFILE"

# Phase 1: wait for the target process to appear
while ! pgrep -f "$TARGET_PATTERN" > /dev/null; do
  sleep "$WAIT_INTERVAL"
done

echo "=== $(date '+%Y-%m-%d %H:%M:%S.%N') === Detected $TARGET_PATTERN, starting logging." >> "$OUTFILE"

# Phase 2: log periodically until the target process exits
while true; do
  echo "=== $(date '+%Y-%m-%d %H:%M:%S.%N') ===" >> "$OUTFILE"
  ps -eo pid,ppid,user,%cpu,%mem,cmd --sort=-%cpu | head -30 >> "$OUTFILE"

  if ! pgrep -f "$TARGET_PATTERN" > /dev/null; then
    echo "=== $(date '+%Y-%m-%d %H:%M:%S.%N') === $TARGET_PATTERN finished, exiting." >> "$OUTFILE"
    break
  fi

  sleep "$INTERVAL"
done