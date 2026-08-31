#!/bin/bash
# process_logger.sh
OUTFILE="process_log_$(date +%Y%m%d_%H%M%S).log"
INTERVAL=60  # seconds

while true; do
  echo "=== $(date '+%Y-%m-%d %H:%M:%S.%N') ===" >> "$OUTFILE"
  ps -eo pid,ppid,user,%cpu,%mem,cmd --sort=-%cpu | head -30 >> "$OUTFILE"
  sleep "$INTERVAL"
done