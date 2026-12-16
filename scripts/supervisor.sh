#!/usr/bin/env bash
# Single long-lived process tree for the experiment queue.
# Usage: scripts/supervisor.sh start|stop|status
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LOCK_DIR="$ROOT/watchdog/supervisor.lock.d"
PID_FILE="$LOCK_DIR/pid"
LOG="$ROOT/logs/supervisor.log"
PY="$ROOT/.venv/bin/python"
[[ -x "$PY" ]] || PY="python3"
K_HOURS="${K_HOURS:-14}"
export QUEUE_YAML="${QUEUE_YAML:-$ROOT/scripts/queue_v2.yaml}"
export QUEUE_PREFLIGHT_RAM_WAIT_S="${QUEUE_PREFLIGHT_RAM_WAIT_S:-120}"
mkdir -p "$ROOT/logs" "$ROOT/watchdog"

_stale_lock() {
  if [[ ! -d "$LOCK_DIR" ]]; then return 1; fi
  if [[ ! -f "$PID_FILE" ]]; then rm -rf "$LOCK_DIR"; return 1; fi
  local old
  old="$(cat "$PID_FILE" 2>/dev/null || true)"
  if [[ -z "$old" ]] || ! kill -0 "$old" 2>/dev/null; then
    rm -rf "$LOCK_DIR"
    return 1
  fi
  return 0
}

_acquire() {
  if mkdir "$LOCK_DIR" 2>/dev/null; then
    echo "$$" >"$PID_FILE"
    return 0
  fi
  if _stale_lock; then
    echo "supervisor: live instance pid=$(cat "$PID_FILE"); exit 0"
    exit 0
  fi
  if mkdir "$LOCK_DIR" 2>/dev/null; then
    echo "$$" >"$PID_FILE"
    return 0
  fi
  echo "supervisor: lock race; exit 0"
  exit 0
}

_run_loop() {
  _acquire
  trap 'rm -rf "$LOCK_DIR"' EXIT
  local launch deadline_iso thermal_critical_sleep=0
  launch="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  # deadline = now + K_HOURS (GNU/BSD date)
  if date -u -v+"${K_HOURS}H" +%Y-%m-%dT%H:%M:%SZ >/dev/null 2>&1; then
    deadline_iso="$(date -u -v+"${K_HOURS}H" +%Y-%m-%dT%H:%M:%SZ)"
  else
    deadline_iso="$(date -u -d "+${K_HOURS} hours" +%Y-%m-%dT%H:%M:%SZ)"
  fi
  echo "supervisor: launch=$launch deadline=$deadline_iso K_HOURS=$K_HOURS pid=$$" | tee -a "$LOG"
  echo "$deadline_iso" >"$ROOT/watchdog/deadline_iso"
  echo "$launch" >"$ROOT/watchdog/launch_iso"
  # Self-test mode: hold lock and sleep; never touch the real queue.
  if [[ "${SUPERVISOR_SELFTEST:-}" == "1" ]]; then
    echo "supervisor: SELFTEST mode — sleep until stop" | tee -a "$LOG"
    while true; do sleep 5; done
    return 0
  fi
  local restarts=0 window_start
  window_start="$(date +%s)"
  while true; do
    local now_epoch
    now_epoch="$(date +%s)"
    # stop when deadline passed
    local dl_epoch
    dl_epoch="$(date -u -j -f %Y-%m-%dT%H:%M:%SZ "$deadline_iso" +%s 2>/dev/null || date -u -d "$deadline_iso" +%s)"
    if (( now_epoch >= dl_epoch )); then
      echo "supervisor: deadline reached; exit" | tee -a "$LOG"
      break
    fi
    if (( now_epoch - window_start > 3600 )); then
      restarts=0
      window_start=$now_epoch
    fi
    if (( thermal_critical_sleep > 0 )); then
      echo "supervisor: thermal-critical cooldown ${thermal_critical_sleep}s" | tee -a "$LOG"
      sleep "$thermal_critical_sleep"
      thermal_critical_sleep=0
    fi
    set +e
    local rc=0
    if [[ -n "${QUEUE_ONLY:-}" ]]; then
      caffeinate -dimsu "$PY" "$ROOT/scripts/run_queue.py" --deadline "$deadline_iso" --k-hours "$K_HOURS" --only "$QUEUE_ONLY"
      rc=$?
    else
      caffeinate -dimsu "$PY" "$ROOT/scripts/run_queue.py" --deadline "$deadline_iso" --k-hours "$K_HOURS"
      rc=$?
    fi
    set -e
    echo "supervisor: run_queue rc=$rc at $(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$LOG"
    if (( rc == 0 )); then
      echo "supervisor: queue complete" | tee -a "$LOG"
      break
    fi
    if (( rc == 128 )); then
      thermal_critical_sleep=900
    fi
    restarts=$((restarts + 1))
    if (( restarts > 6 )); then
      echo "supervisor: >6 restarts/hour; sleep 1800s" | tee -a "$LOG"
      sleep 1800
      restarts=0
      window_start="$(date +%s)"
    else
      sleep 60
    fi
  done
}

cmd="${1:-}"
case "$cmd" in
  start)
    if _stale_lock; then
      echo "supervisor already running pid=$(cat "$PID_FILE")"
      exit 0
    fi
    mkdir -p "$ROOT/logs"
    # New session via Python start_new_session — survives agent shell exit.
    spid="$("$PY" "$ROOT/scripts/_supervisor_detach.py")"
    echo "supervisor started pid=$spid log=$LOG"
    sleep 2
    if [[ -f "$PID_FILE" ]]; then
      echo "lock_pid=$(cat "$PID_FILE")"
    else
      echo "WARN: lock not yet written (spid=$spid)"
      ps -p "$spid" -o pid,pgid,sess,command || true
    fi
    ;;
  _run)
    _run_loop
    ;;
  stop)
    if [[ -f "$PID_FILE" ]]; then
      spid="$(cat "$PID_FILE")"
      echo "supervisor stop pid=$spid"
      # TERM process group of supervisor
      kill -TERM "-$spid" 2>/dev/null || kill -TERM "$spid" 2>/dev/null || true
      # also TERM known children
      pkill -TERM -f "$ROOT/scripts/run_queue.py" 2>/dev/null || true
      pkill -TERM -f "$ROOT/watchdog/guard.py" 2>/dev/null || true
      sleep 3
      kill -KILL "-$spid" 2>/dev/null || kill -KILL "$spid" 2>/dev/null || true
      pkill -KILL -f "$ROOT/scripts/run_queue.py" 2>/dev/null || true
      pkill -KILL -f "$ROOT/watchdog/guard.py" 2>/dev/null || true
      # CONT any leftover T-state then KILL
      for p in $(pgrep -f "super-weight/(scripts|watchdog)" 2>/dev/null || true); do
        kill -CONT "$p" 2>/dev/null || true
        kill -TERM "$p" 2>/dev/null || true
      done
      sleep 1
      rm -rf "$LOCK_DIR"
    else
      echo "supervisor: no lock"
      pkill -TERM -f "$ROOT/scripts/run_queue.py" 2>/dev/null || true
      pkill -TERM -f "$ROOT/watchdog/guard.py" 2>/dev/null || true
    fi
    pgrep -lf 'run_queue|guard.py|supervisor.sh _run' || echo "tree empty"
    ;;
  status)
    if _stale_lock; then
      echo "running pid=$(cat "$PID_FILE")"
    else
      echo "stopped"
    fi
    ;;
  *)
    echo "usage: $0 start|stop|status" >&2
    exit 2
    ;;
esac
