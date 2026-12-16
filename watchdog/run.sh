#!/usr/bin/env bash
# Launch any command under the hard kill/pause guard.
# Usage: ./watchdog/run.sh --estimate-s 3600 python experiment.py
#        ./watchdog/run.sh --attach PID
#        ./watchdog/run.sh --self-check
#        ./watchdog/run.sh --monitor-only python experiment.py   # alerts only, no kill
set -eo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
PY="${WATCHDOG_PYTHON:-}"
if [[ -z "$PY" ]]; then
  if [[ -x "$ROOT/../.venv/bin/python" ]]; then
    PY="$ROOT/../.venv/bin/python"
    export PATH="$ROOT/../.venv/bin:$PATH"
  else
    PY="python3"
  fi
fi

EXTRA=()
ESTIMATE_S=""
MONITOR_ONLY=0
LABEL=""
LIGHT=0
LOG_PATH=""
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
    --log)
      LOG_PATH="$2"; shift 2 ;;
    --light)
      LIGHT=1; shift ;;
    --monitor-only)
      MONITOR_ONLY=1; shift ;;
    --attach)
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

  ./watchdog/run.sh --estimate-s SEC <command>...
  ./watchdog/run.sh --attach <pid>          # dashboard only
  ./watchdog/run.sh --guard-attach <pid>    # hard kill/pause on live PID
  ./watchdog/run.sh --self-check
  ./watchdog/run.sh --monitor-only <command>...

Options (before command):
  --estimate-s SEC Wall-time estimate; REQUIRED for guarded jobs; SIGTERM at 3x
  --label NAME     Label for trips.log
  --log PATH       Capture child stdout/stderr (200MB rotate)
  --light          Skip job.lock (self-tests)
  --interval SEC   Dashboard refresh (monitor-only)
  --quiet          Alerts only (monitor)
  --out-dir DIR    Report directory
  --monitor-only   Alerts-only monitor (no kill/pause guard)
EOF
      exit 0 ;;
    *)
      break ;;
  esac
done

if [[ $# -lt 1 ]]; then
  echo "usage: $0 --estimate-s SEC <command> [args...]" >&2
  exit 2
fi

if [[ "$MONITOR_ONLY" -eq 1 ]]; then
  exec "$PY" "$ROOT/monitor.py" "${EXTRA[@]}" run -- "$@"
fi

# --estimate-s mandatory for hard guard (wall-time trip always applies)
if [[ -z "$ESTIMATE_S" ]]; then
  echo "guard: --estimate-s SEC is mandatory (refusing unguarded wall clock)" >&2
  exit 2
fi

GUARD_ARGS=(--poll "${WATCHDOG_POLL:-10}" --estimate-s "$ESTIMATE_S")
if [[ -n "$LABEL" ]]; then
  GUARD_ARGS+=(--label "$LABEL")
fi
if [[ -n "$LOG_PATH" ]]; then
  GUARD_ARGS+=(--log "$LOG_PATH")
fi
if [[ "$LIGHT" -eq 1 ]]; then
  GUARD_ARGS+=(--light)
fi

exec "$PY" "$ROOT/guard.py" "${GUARD_ARGS[@]}" -- "$@"
