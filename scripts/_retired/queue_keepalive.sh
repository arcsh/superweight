#!/usr/bin/env bash
cd "$(dirname "$0")/.."
LOG=logs/keepalive.log
while true; do
  if ! pgrep -f 'scripts/run_queue.py' >/dev/null 2>&1; then
    echo "[keepalive] $(date -u +%Y-%m-%dT%H:%M:%SZ) restarting queue" >>"$LOG"
    # don't fight sidecar if somehow back
    if pgrep -f 'scripts/p0b_sidecar.py' >/dev/null 2>&1; then
      echo "[keepalive] sidecar present — wait" >>"$LOG"
      sleep 60
      continue
    fi
    nohup caffeinate -dimsu .venv/bin/python scripts/run_queue.py --k-hours "${K_HOURS:-16}" >> logs/queue.log 2>&1 &
    echo $! > logs/queue.pid
  fi
  sleep 120
done
