#!/usr/bin/env bash
# Durable overnight: wait for p0b sidecar, then run experiment queue.
set -euo pipefail
cd "$(dirname "$0")/.."
LOG=logs/overnight_queue.log
mkdir -p logs

echo "[overnight] $(date -u +%Y-%m-%dT%H:%M:%SZ) waiter start pid=$$" | tee -a "$LOG"

# Wait for real compute PIDs only (not this script's argv).
while true; do
  busy=0
  if pgrep -f 'scripts/p0b_sidecar.py' >/dev/null 2>&1; then busy=1; fi
  if pgrep -f 'mlx_lm dynamic_quant' >/dev/null 2>&1; then busy=1; fi
  if [[ "$busy" -eq 0 ]]; then break; fi
  echo "[overnight] $(date -u +%Y-%m-%dT%H:%M:%SZ) still waiting (sidecar/dynamic_quant)" >>"$LOG"
  sleep 60
done

echo "[overnight] $(date -u +%Y-%m-%dT%H:%M:%SZ) idle — starting run_queue" | tee -a "$LOG"
export K_HOURS="${K_HOURS:-16}"
exec /usr/bin/caffeinate -dimsu .venv/bin/python scripts/run_queue.py --k-hours "$K_HOURS"
