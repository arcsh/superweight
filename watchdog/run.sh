#!/usr/bin/env bash
# Launch any command under the Mac System Health Watchdog + kill/pause guard.
# Usage: ./watchdog/run.sh python experiment.py
#        ./watchdog/run.sh --estimate-s 3600 python experiment.py
#        ./watchdog/run.sh --attach PID
#        ./watchdog/run.sh --self-check
#        ./watchdog/run.sh --monitor-only python experiment.py   # alerts only, no kill
set -eo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
PY="${WATCHDOG_PYTHON:-}"
if [[ -z "$PY" ]]; then
  if [[ -x "$ROOT/../.venv/bin/python" ]]; then
    PY="$ROOT/../.venv/bin/python"
    # so workload argv like `python script.py` resolves inside the venv
    export PATH="$ROOT/../.venv/bin:$PATH"
  else
    PY="python3"
  fi
fi

EXTRA=()
ESTIMATE_S=""
MONITOR_ONLY=0
LABEL=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --interval)
      EXTRA+=(--interval "$2"); shift 2 ;;
    --quiet)
      EXTRA+=(--quiet); shift ;;
    --out-dir)
      EXTRA+=(--out-dir "$2"); shift 2 ;;
    --estimate-s)
      ESTIMATE_S="$2"; shift 2 ;;
    --label)
      LABEL="$2"; shift 2 ;;
    --monitor-only)
      MONITOR_ONLY=1; shift ;;
    --attach)
      # Dashboard only (alerts). Hard kill/pause: --guard-attach PID
      exec "$PY" "$ROOT/monitor.py" "${EXTRA[@]}" attach "$2" ;;
    --guard-attach)
      GA_PID="$2"; shift 2
      GA=(--attach "$GA_PID")
      [[ -n "$ESTIMATE_S" ]] && GA+=(--estimate-s "$ESTIMATE_S")
      [[ -n "$LABEL" ]] && GA+=(--label "$LABEL")
      exec "$PY" "$ROOT/guard.py" "${GA[@]}" ;;
    --self-check)
      exec "$PY" "$ROOT/monitor.py" self-check ;;
    --)
      shift; break ;;
    -h|--help)
      cat <<'EOF'
Mac System Health Watchdog + Guard

  ./watchdog/run.sh <command> [args...]
  ./watchdog/run.sh --estimate-s SEC <command>...
  ./watchdog/run.sh --attach <pid>          # dashboard only
  ./watchdog/run.sh --guard-attach <pid>    # hard kill/pause on live PID
  ./watchdog/run.sh --self-check
  ./watchdog/run.sh --monitor-only <command>...

Options (before command):
  --interval SEC   Dashboard refresh (default 1.5)
  --quiet          Alerts only (monitor)
  --out-dir DIR    Report directory
  --estimate-s SEC Wall-time estimate; guard SIGTERMs at 3x
  --label NAME     Label for trips.log
  --monitor-only   Alerts-only monitor (no kill/pause guard)
EOF
      exit 0 ;;
    *)
      break ;;
  esac
done

if [[ $# -lt 1 ]]; then
  echo "usage: $0 <command> [args...]" >&2
  exit 2
fi

if [[ "$MONITOR_ONLY" -eq 1 ]]; then
  exec "$PY" "$ROOT/monitor.py" "${EXTRA[@]}" run -- "$@"
fi

# Default: hard guard (kill/pause). Optional alert monitor runs as sibling via
# WATCHDOG_WITH_MONITOR=1 if you want the dashboard too.
GUARD_ARGS=(--poll 10)
if [[ -n "$ESTIMATE_S" ]]; then
  GUARD_ARGS+=(--estimate-s "$ESTIMATE_S")
fi
if [[ -n "$LABEL" ]]; then
  GUARD_ARGS+=(--label "$LABEL")
fi

if [[ "${WATCHDOG_WITH_MONITOR:-0}" == "1" ]]; then
  # Start alert-only monitor attached after child starts — guard owns lifecycle.
  # For unattended AFK runs, guard alone is enough; monitor optional.
  exec "$PY" "$ROOT/guard.py" "${GUARD_ARGS[@]}" -- "$@"
else
  exec "$PY" "$ROOT/guard.py" "${GUARD_ARGS[@]}" -- "$@"
fi
