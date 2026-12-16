#!/usr/bin/env bash
# Launch any command under the Mac System Health Watchdog.
# Usage: ./watchdog/run.sh python experiment.py
#        ./watchdog/run.sh --attach PID
#        ./watchdog/run.sh --self-check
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
while [[ $# -gt 0 ]]; do
  case "$1" in
    --interval)
      EXTRA+=(--interval "$2"); shift 2 ;;
    --quiet)
      EXTRA+=(--quiet); shift ;;
    --out-dir)
      EXTRA+=(--out-dir "$2"); shift 2 ;;
    --attach)
      exec "$PY" "$ROOT/monitor.py" "${EXTRA[@]}" attach "$2" ;;
    --self-check)
      exec "$PY" "$ROOT/monitor.py" self-check ;;
    --)
      shift; break ;;
    -h|--help)
      cat <<'EOF'
Mac System Health Watchdog

  ./watchdog/run.sh <command> [args...]
  ./watchdog/run.sh --attach <pid>
  ./watchdog/run.sh --self-check

Options (before command):
  --interval SEC   Dashboard refresh (default 1.5)
  --quiet          Alerts only
  --out-dir DIR    Report directory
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

exec "$PY" "$ROOT/monitor.py" "${EXTRA[@]}" run -- "$@"
