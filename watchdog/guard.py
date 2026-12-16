#!/usr/bin/env python3
"""Hard safety guard for unattended ML jobs on Apple Silicon.

Polls every 10 s. SIGTERM child on memory/swap/disk/wall-time trips.
Thermal trips: SIGSTOP → cool 10 min → SIGCONT; kill after 3 consecutive.
No sudo. Logs to watchdog/trips.log.
"""

from __future__ import annotations

import argparse
import os
import re
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRIPS_LOG = HERE / "trips.log"
GB = 1024**3

_VM_PAGE = re.compile(r"^Pages\s+([^:]+):\s+(\d+)", re.M)
_SWAP = re.compile(
    r"total\s*=\s*([\d.]+)([KMGT]?)(?:iB|B)?\s+"
    r"used\s*=\s*([\d.]+)([KMGT]?)(?:iB|B)?",
    re.I,
)
_THERM_CPU = re.compile(r"CPU_Speed_Limit\s*=\s*(\d+)", re.I)
_THERM_GPU = re.compile(r"GPU_Speed_Limit\s*=\s*(\d+)", re.I)
_THERM_WARN = re.compile(r"thermal warning level", re.I)


def _unit_bytes(val: float, unit: str) -> int:
    mult = {"": 1, "K": 1024, "M": 1024**2, "G": 1024**3, "T": 1024**4}
    return int(val * mult.get(unit.upper(), 1))


def _run(cmd: list[str], timeout: float = 8.0) -> str:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        return (p.stdout or "") + "\n" + (p.stderr or "")
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return ""


def page_size() -> int:
    out = _run(["pagesize"]).strip()
    try:
        return int(out.splitlines()[0])
    except Exception:
        return 16384


def avail_ram_bytes() -> int:
    """free + inactive + purgeable from vm_stat."""
    text = _run(["vm_stat"])
    ps = page_size()
    pages = {}
    for m in _VM_PAGE.finditer(text):
        pages[m.group(1).strip().lower()] = int(m.group(2))
    free = pages.get("free", 0)
    inactive = pages.get("inactive", 0)
    purgeable = pages.get("purgeable", 0)
    return (free + inactive + purgeable) * ps


def memory_pressure_critical() -> bool:
    text = _run(["memory_pressure"])
    low = text.lower()
    if "critical" in low:
        return True
    # "System-wide memory free percentage: N%"
    m = re.search(r"memory free percentage:\s*(\d+)%", low)
    if m and int(m.group(1)) <= 5:
        return True
    return False


def swap_used_bytes() -> int:
    text = _run(["sysctl", "-n", "vm.swapusage"])
    m = _SWAP.search(text)
    if not m:
        return 0
    return _unit_bytes(float(m.group(3)), m.group(4))


def disk_free_bytes(path: str = "/") -> int:
    st = os.statvfs(path)
    return st.f_bavail * st.f_frsize


def thermal_notify_level() -> int | None:
    """Darwin thermalpressurelevel: 0 nominal, 1 moderate, 2 heavy, 3 critical."""
    try:
        import ctypes
        import ctypes.util

        lib = ctypes.CDLL(ctypes.util.find_library("c"))
        token = ctypes.c_int()
        name = b"com.apple.system.thermalpressurelevel"
        if lib.notify_register_check(name, ctypes.byref(token)) == 0:
            state = ctypes.c_uint64()
            if lib.notify_get_state(token, ctypes.byref(state)) == 0:
                return int(state.value)
    except Exception:
        pass
    return None


def thermal_trip(*, min_notify: int = 1) -> bool:
    """Trip when chip is too hot. min_notify: 1=moderate+, 2=heavy+, 3=critical only."""
    text = _run(["pmset", "-g", "therm"])
    if _THERM_WARN.search(text) and "no thermal warning" not in text.lower():
        # only trip if an actual warning level is recorded
        if re.search(r"thermal warning level\s*[:=]\s*[1-9]", text, re.I):
            return True
    for rx in (_THERM_CPU, _THERM_GPU):
        m = rx.search(text)
        if m and int(m.group(1)) < 100:
            return True
    level = thermal_notify_level()
    return level is not None and level >= min_notify


def log_trip(reason: str, action: str, extra: dict | None = None) -> None:
    ts = datetime.now(timezone.utc).isoformat()
    line = f"{ts}\taction={action}\treason={reason}"
    if extra:
        for k, v in extra.items():
            line += f"\t{k}={v}"
    TRIPS_LOG.parent.mkdir(parents=True, exist_ok=True)
    with TRIPS_LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(f"[guard] {line}", flush=True)


def signal_pg(pgid: int, sig: int) -> None:
    try:
        os.killpg(pgid, sig)
    except ProcessLookupError:
        pass


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _guard_loop(
    *,
    pgid: int,
    poll_child,  # () -> int | None
    estimate_s: float,
    poll: float,
    label: str,
    attach: bool,
    thermal_min_notify: int,
) -> int:
    t0 = time.time()
    low_mem_since: float | None = None
    swap_hist: list[tuple[float, int]] = []  # (t, used)
    thermal_streak = 0
    cooling = False
    cool_until = 0.0

    log_trip(
        "attach" if attach else "start",
        "ATTACH" if attach else "START",
        {"pid": pgid, "label": label, "estimate_s": estimate_s, "therm_min": thermal_min_notify},
    )

    try:
        while True:
            rc = poll_child()
            if rc is not None:
                log_trip("exit", "DONE", {"rc": rc, "elapsed_s": round(time.time() - t0, 1)})
                return int(rc)

            now = time.time()
            elapsed = now - t0

            # Wall time
            if estimate_s > 0 and elapsed > 3.0 * estimate_s:
                log_trip("wall_time>3x_estimate", "SIGTERM", {"elapsed_s": round(elapsed, 1)})
                signal_pg(pgid, signal.SIGTERM)
                time.sleep(30)
                if _pid_alive(pgid):
                    signal_pg(pgid, signal.SIGKILL)
                return 124

            # Disk
            free_d = disk_free_bytes()
            if free_d < 50 * GB:
                log_trip("disk_free<50GB", "SIGTERM", {"free_gb": round(free_d / GB, 2)})
                signal_pg(pgid, signal.SIGTERM)
                time.sleep(30)
                if _pid_alive(pgid):
                    signal_pg(pgid, signal.SIGKILL)
                return 125

            # Memory available
            avail = avail_ram_bytes()
            crit = memory_pressure_critical()
            if avail < 3 * GB or crit:
                if low_mem_since is None:
                    low_mem_since = now
                elif now - low_mem_since >= 30 or crit:
                    log_trip(
                        "low_mem_or_critical",
                        "SIGTERM",
                        {"avail_gb": round(avail / GB, 2), "critical": crit},
                    )
                    signal_pg(pgid, signal.SIGTERM)
                    time.sleep(30)
                    if _pid_alive(pgid):
                        signal_pg(pgid, signal.SIGKILL)
                    return 126
            else:
                low_mem_since = None

            # Swap growth rate
            su = swap_used_bytes()
            swap_hist.append((now, su))
            swap_hist = [(t, u) for t, u in swap_hist if now - t <= 300]
            if len(swap_hist) >= 2:
                oldest_t, oldest_u = swap_hist[0]
                if now - oldest_t >= 60 and (su - oldest_u) > 2 * GB:
                    log_trip(
                        "swap_growth>2GB/5min",
                        "SIGTERM",
                        {"delta_gb": round((su - oldest_u) / GB, 2)},
                    )
                    signal_pg(pgid, signal.SIGTERM)
                    time.sleep(30)
                    if _pid_alive(pgid):
                        signal_pg(pgid, signal.SIGKILL)
                    return 127

            # Thermal: pause / resume / kill
            if cooling:
                if now >= cool_until:
                    log_trip("thermal_cool_done", "SIGCONT", {"streak": thermal_streak})
                    signal_pg(pgid, signal.SIGCONT)
                    cooling = False
            elif thermal_trip(min_notify=thermal_min_notify):
                thermal_streak += 1
                if thermal_streak >= 3:
                    log_trip("thermal_3x", "SIGTERM", {"streak": thermal_streak})
                    signal_pg(pgid, signal.SIGTERM)
                    time.sleep(30)
                    if _pid_alive(pgid):
                        signal_pg(pgid, signal.SIGKILL)
                    return 128
                log_trip("thermal", "SIGSTOP_cool_10min", {"streak": thermal_streak})
                signal_pg(pgid, signal.SIGSTOP)
                cooling = True
                cool_until = now + 600
            else:
                # reset streak only if we had a clean poll after a cool cycle
                if thermal_streak and not cooling:
                    thermal_streak = 0

            time.sleep(poll)
    except KeyboardInterrupt:
        if attach:
            # Leave the foreign workload alone.
            if cooling:
                signal_pg(pgid, signal.SIGCONT)
            log_trip("keyboard_interrupt", "DETACH", {"pid": pgid})
            return 130
        log_trip("keyboard_interrupt", "SIGINT", {})
        signal_pg(pgid, signal.SIGINT)
        deadline = time.time() + 15
        while time.time() < deadline and _pid_alive(pgid):
            time.sleep(0.2)
        if _pid_alive(pgid):
            signal_pg(pgid, signal.SIGTERM)
        return 130


def main() -> int:
    ap = argparse.ArgumentParser(description="Safety guard: kill/pause child on resource trips")
    ap.add_argument("--estimate-s", type=float, default=0.0, help="Job wall-time estimate (seconds)")
    ap.add_argument("--poll", type=float, default=10.0, help="Poll interval seconds")
    ap.add_argument("--label", default="", help="Label for trip log")
    ap.add_argument(
        "--attach",
        type=int,
        default=0,
        help="Guard an already-running PID (no restart). Ctrl+C detaches.",
    )
    ap.add_argument(
        "--therm-min",
        type=int,
        default=0,
        help="Min Darwin thermal level to trip (1=moderate+, 2=heavy+, 3=critical). "
        "Default: 1 for spawn, 3 for --attach (avoid pausing a hot live job).",
    )
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="Command after --")
    args = ap.parse_args()

    if args.attach:
        pid = args.attach
        if not _pid_alive(pid):
            print(f"pid {pid} not running", file=sys.stderr)
            return 2
        try:
            pgid = os.getpgid(pid)
        except ProcessLookupError:
            print(f"pid {pid} not running", file=sys.stderr)
            return 2
        therm_min = args.therm_min if args.therm_min > 0 else 3  # ponytail: attach defaults critical-only; heavy is normal under GPU ML

        def poll_child() -> int | None:
            return None if _pid_alive(pid) else 0

        return _guard_loop(
            pgid=pgid,
            poll_child=poll_child,
            estimate_s=args.estimate_s,
            poll=args.poll,
            label=args.label or f"attach:{pid}",
            attach=True,
            thermal_min_notify=therm_min,
        )

    cmd = args.cmd
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print(
            "usage: guard.py [--estimate-s N] [--attach PID] -- <command...>",
            file=sys.stderr,
        )
        return 2

    child = subprocess.Popen(cmd, start_new_session=True)
    pgid = child.pid
    therm_min = args.therm_min if args.therm_min > 0 else 1

    return _guard_loop(
        pgid=pgid,
        poll_child=child.poll,
        estimate_s=args.estimate_s,
        poll=args.poll,
        label=args.label or " ".join(cmd[:3]),
        attach=False,
        thermal_min_notify=therm_min,
    )


if __name__ == "__main__":
    raise SystemExit(main())
