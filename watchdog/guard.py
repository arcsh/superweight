#!/usr/bin/env python3
"""Hard safety guard for unattended ML jobs on Apple Silicon.

Polls every 10 s. SIGTERM child on memory/swap/disk/wall-time trips.
Thermal (Darwin notify levels): nominal/fair → ignore; serious → SIGSTOP
until ≤fair or 5 min (max 4 pauses/hour); critical → SIGTERM (128).
Power: not on AC → SIGSTOP; battery > 10 min → TERM (129).
Heartbeat thread every 5 s (independent of sensor poll). Sensor timeout=10.
No sudo. Logs to watchdog/trips.log + results/live_status.json.
"""

from __future__ import annotations

import argparse
import os
import re
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRIPS_LOG = HERE / "trips.log"
HEARTBEAT_PATH = HERE / "heartbeat"
LOCK_PATH = HERE / "job.lock"
GB = 1024**3
LOG_CAP_BYTES = 200 * 1024 * 1024  # 200 MB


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


def _env_float(name: str, default: float) -> float:
    v = os.environ.get(name)
    if v is None or v == "":
        return default
    return float(v)


LIVE_STATUS = HERE.parent / "results" / "live_status.json"

# Darwin thermalpressurelevel: 0 nominal, 1 fair/moderate, 2 serious/heavy, 3 critical
THERMAL_NOMINAL = 0
THERMAL_FAIR = 1
THERMAL_SERIOUS = 2
THERMAL_CRITICAL = 3


def _run(cmd: list[str], timeout: float = 10.0) -> str:
    # T13: optional injected delay on a named sensor (must not stall heartbeat thread)
    try:
        slow_s = os.environ.get("WATCHDOG_SLOW_SENSOR_S", "")
        match = os.environ.get("WATCHDOG_SLOW_SENSOR_CMD", "vm_stat")
        if slow_s and match and match in " ".join(cmd):
            time.sleep(float(slow_s))
    except Exception:
        pass
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        return (p.stdout or "") + "\n" + (p.stderr or "")
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return ""


def write_live_status(**fields) -> None:
    """Merge fields into results/live_status.json (best-effort)."""
    try:
        LIVE_STATUS.parent.mkdir(parents=True, exist_ok=True)
        cur: dict = {}
        if LIVE_STATUS.exists():
            try:
                import json as _json

                cur = _json.loads(LIVE_STATUS.read_text(encoding="utf-8"))
            except Exception:
                cur = {}
        cur.update(fields)
        cur["guard_pid"] = os.getpid()
        cur["updated_utc"] = datetime.now(timezone.utc).isoformat()
        import json as _json

        LIVE_STATUS.write_text(_json.dumps(cur, indent=2) + "\n", encoding="utf-8")
    except Exception:
        pass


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


def _read_fake(name: str) -> str | None:
    """Env override, or contents of $name_FILE path (re-read each poll for tests)."""
    path = os.environ.get(f"{name}_FILE")
    if path:
        try:
            return Path(path).read_text(encoding="utf-8").strip()
        except OSError:
            return None
    v = os.environ.get(name)
    if v is not None and v != "":
        return v
    return None


def thermal_notify_level() -> int | None:
    """Darwin thermalpressurelevel: 0 nominal, 1 moderate, 2 heavy, 3 critical."""
    fake = _read_fake("WATCHDOG_FAKE_THERMAL")
    if fake is not None:
        try:
            return int(fake)
        except ValueError:
            pass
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
    fake = _read_fake("WATCHDOG_FAKE_THERMAL")
    if fake is not None:
        try:
            return int(fake) >= min_notify
        except ValueError:
            pass
    text = _run(["pmset", "-g", "therm"])
    if _THERM_WARN.search(text) and "no thermal warning" not in text.lower():
        if re.search(r"thermal warning level\s*[:=]\s*[1-9]", text, re.I):
            return True
    for rx in (_THERM_CPU, _THERM_GPU):
        m = rx.search(text)
        if m and int(m.group(1)) < 100:
            return True
    level = thermal_notify_level()
    return level is not None and level >= min_notify


def on_ac_power() -> bool | None:
    """True if AC, False if battery, None unknown. WATCHDOG_FAKE_ON_AC overrides."""
    fake = _read_fake("WATCHDOG_FAKE_ON_AC")
    if fake is not None:
        return fake.strip() in ("1", "true", "True", "yes", "AC")
    try:
        import psutil

        bat = psutil.sensors_battery()
        if bat is not None:
            return bool(bat.power_plugged)
    except Exception:
        pass
    out = _run(["pmset", "-g", "batt"])
    if not out.strip():
        return None
    if "AC Power" in out:
        return True
    if "Battery Power" in out:
        return False
    return None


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
        return
    except ProcessLookupError:
        return
    except PermissionError:
        pass
    # macOS: killpg(SIGKILL) can raise EPERM after SIGTERM; fall back per-pid
    for pid in list(_pg_pids(pgid)) or [pgid]:
        try:
            os.kill(pid, sig)
        except (ProcessLookupError, PermissionError, OSError):
            pass


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _pg_pids(pgid: int) -> list[int]:
    out = _run(["ps", "-o", "pid=", "-g", str(pgid)])
    pids = []
    for tok in out.split():
        try:
            pids.append(int(tok))
        except ValueError:
            pass
    return pids


def _reap_child(pid: int) -> None:
    """Reap zombie so ps -g goes empty."""
    for _ in range(20):
        try:
            wpid, _st = os.waitpid(pid, os.WNOHANG)
            if wpid == 0:
                time.sleep(0.05)
                continue
            return
        except ChildProcessError:
            return
        except OSError:
            return


def _kill_pg_verify(pgid: int, reason: str, exit_code: int, extra: dict | None = None) -> int:
    """TERM, wait, KILL, verify process group empty. Never raises — always returns exit_code."""
    wait_s = _env_float("WATCHDOG_TERM_WAIT_S", 30.0)
    meta = {"pgid": pgid}
    if extra:
        meta.update(extra)
    try:
        log_trip(reason, "SIGTERM", meta)
        signal_pg(pgid, signal.SIGTERM)
        time.sleep(wait_s)
        if _pg_pids(pgid) or _pid_alive(pgid):
            log_trip(reason, "SIGKILL", {"pgid": pgid})
            signal_pg(pgid, signal.SIGKILL)
            time.sleep(1)
        _reap_child(pgid)
        for pid in list(_pg_pids(pgid)):
            try:
                os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                pass
            _reap_child(pid)
        time.sleep(0.3)
        left = [p for p in _pg_pids(pgid) if _pid_alive(p)]
        if left:
            log_trip(reason, "PG_NOT_EMPTY", {"pgid": pgid, "pids": ",".join(map(str, left))})
        else:
            log_trip(reason, "PG_EMPTY", {"pgid": pgid})
    except Exception as e:
        log_trip(reason, "KILL_ERROR", {"pgid": pgid, "err": repr(e)})
    return exit_code


def write_heartbeat() -> None:
    HEARTBEAT_PATH.parent.mkdir(parents=True, exist_ok=True)
    HEARTBEAT_PATH.write_text(f"{time.time():.3f}\n", encoding="utf-8")


def _heartbeat_thread(stop: "threading.Event", interval: float = 5.0) -> None:
    """Independent of poll loop so App Nap / slow vm_stat cannot starve dead-man."""
    while not stop.wait(interval):
        try:
            write_heartbeat()
        except Exception:
            pass


def _cap_log(log_path: Path | None) -> None:
    if log_path is None or not log_path.exists():
        return
    try:
        sz = log_path.stat().st_size
        if sz > LOG_CAP_BYTES:
            # rotate: keep last ~half of cap by truncating front
            keep = LOG_CAP_BYTES // 2
            with log_path.open("rb") as f:
                f.seek(max(0, sz - keep))
                tail = f.read()
            with log_path.open("wb") as f:
                f.write(b"[guard] log rotated at 200MB cap\n")
                f.write(tail)
            log_trip("log_cap_200MB", "ROTATE", {"path": str(log_path), "was_bytes": sz})
    except OSError:
        pass


def acquire_lock(*, light: bool) -> bool:
    """Return False if another live guard holds the lock (heavy jobs only)."""
    if light:
        return True
    if LOCK_PATH.exists():
        try:
            old = int(LOCK_PATH.read_text().strip().split()[0])
        except Exception:
            old = -1
        if old > 0 and _pid_alive(old):
            log_trip("job_lock_held", "REFUSE", {"holder_pid": old})
            return False
        # stale
        try:
            LOCK_PATH.unlink(missing_ok=True)
        except OSError:
            pass
    LOCK_PATH.write_text(f"{os.getpid()}\n", encoding="utf-8")
    return True


def release_lock() -> None:
    try:
        if LOCK_PATH.exists():
            txt = LOCK_PATH.read_text().strip().split()[0]
            if int(txt) == os.getpid():
                LOCK_PATH.unlink(missing_ok=True)
    except Exception:
        pass


def _guard_loop(
    *,
    pgid: int,
    poll_child,  # () -> int | None
    estimate_s: float,
    poll: float,
    label: str,
    attach: bool,
    thermal_min_notify: int,
    log_path: Path | None,
) -> int:
    t0 = time.time()
    low_mem_since: float | None = None
    swap_hist: list[tuple[float, int]] = []
    cooling = False
    cool_until = 0.0
    serious_pause_times: list[float] = []
    batt_since: float | None = None
    power_paused = False
    job_state = "running"

    avail_min_gb = _env_float("WATCHDOG_AVAIL_MIN_GB", 3.0)
    low_mem_hold_s = _env_float("WATCHDOG_LOW_MEM_HOLD_S", 30.0)
    batt_kill_s = _env_float("WATCHDOG_BATT_KILL_S", 600.0)
    wall_mult = _env_float("WATCHDOG_WALL_MULT", 3.0)
    # serious cool: wait ≤fair or this many seconds (default 5 min; tests override)
    serious_cool_s = _env_float("WATCHDOG_THERMAL_COOL_S", 300.0)
    max_serious_per_hour = int(_env_float("WATCHDOG_MAX_SERIOUS_PER_HOUR", 4.0))

    log_trip(
        "attach" if attach else "start",
        "ATTACH" if attach else "START",
        {
            "pid": pgid,
            "label": label,
            "estimate_s": estimate_s,
            "therm_min": thermal_min_notify,
            "avail_min_gb": avail_min_gb,
        },
    )
    write_heartbeat()
    write_live_status(job=label, state="running", pid=pgid, rows_done=None, rows_total=None)
    hb_stop = threading.Event()
    hb_thr = threading.Thread(
        target=_heartbeat_thread,
        args=(hb_stop, 5.0),
        name="guard-heartbeat",
        daemon=True,
    )
    hb_thr.start()

    try:
        while True:
            write_heartbeat()
            _cap_log(log_path)

            rc = poll_child()
            if rc is not None:
                log_trip("exit", "DONE", {"rc": rc, "elapsed_s": round(time.time() - t0, 1)})
                write_live_status(state="done", pid=pgid)
                return int(rc)

            now = time.time()
            elapsed = now - t0

            # Progress-aware wall time (§0.7 C):
            # kill if (elapsed > 3×est AND (no progress OR projected finish > 2×est remaining))
            # OR elapsed > 6×est absolute cap. Slow-but-progressing jobs keep running.
            wall_abs_mult = _env_float("WATCHDOG_WALL_ABS_MULT", 6.0)
            if estimate_s > 0 and elapsed > wall_abs_mult * estimate_s:
                return _kill_pg_verify(pgid, "wall_time>6x_estimate", 124)
            if estimate_s > 0 and elapsed > wall_mult * estimate_s:
                kill_wall = True
                try:
                    import json as _json

                    if LIVE_STATUS.exists():
                        st = _json.loads(LIVE_STATUS.read_text(encoding="utf-8"))
                        rd = st.get("rows_done")
                        rt = st.get("rows_total")
                        lp = st.get("last_progress_utc")
                        state_s = str(st.get("state") or "")
                        if state_s.startswith("paused"):
                            kill_wall = False
                        else:
                            stall_s = _env_float("WATCHDOG_STALL_S", 1500.0)
                            recent = False
                            if lp:
                                try:
                                    from datetime import datetime as _dt

                                    tprog = _dt.fromisoformat(str(lp).replace("Z", "+00:00")).timestamp()
                                    recent = (now - tprog) < stall_s
                                except Exception:
                                    recent = False
                            rd_f = rt_f = 0.0
                            try:
                                if rd is not None:
                                    rd_f = float(rd)
                                if rt is not None:
                                    rt_f = float(rt)
                            except (TypeError, ValueError):
                                pass
                            rate = rd_f / max(elapsed, 1.0) if rd_f > 0 else 0.0
                            proj_rem = (
                                max(0.0, rt_f - rd_f) / rate if rate > 0 and rt_f > 0 else float("inf")
                            )
                            # est remaining: use original estimate as scale once past wall
                            est_rem = max(estimate_s * 0.5, estimate_s - elapsed)
                            progressing = recent and (rd_f > 0 or state_s in ("loading", "installing"))
                            # keep alive if progressing and projection not hopeless vs 2×est scale
                            if progressing and proj_rem <= 2.0 * est_rem:
                                kill_wall = False
                            elif progressing and (elapsed + proj_rem) <= wall_abs_mult * estimate_s:
                                # slow but will finish before absolute cap
                                kill_wall = False
                            elif progressing and rt_f <= 0:
                                # progress heartbeats without row totals — trust recent stamp
                                kill_wall = False
                except Exception:
                    pass
                if kill_wall:
                    return _kill_pg_verify(pgid, "wall_time>3x_estimate_no_progress", 124)

            # Disk
            free_d = disk_free_bytes()
            if free_d < 50 * GB:
                return _kill_pg_verify(pgid, "disk_free<50GB", 125)

            # Power / battery
            ac = on_ac_power()
            if ac is False:
                if batt_since is None:
                    batt_since = now
                    log_trip("on_battery", "SIGSTOP", {"pgid": pgid})
                    signal_pg(pgid, signal.SIGSTOP)
                    power_paused = True
                    job_state = "paused_battery"
                    write_live_status(state=job_state, pid=pgid)
                elif now - batt_since >= batt_kill_s:
                    return _kill_pg_verify(pgid, "battery>10min", 129)
            else:
                if power_paused:
                    log_trip("ac_restored", "SIGCONT", {"pgid": pgid})
                    signal_pg(pgid, signal.SIGCONT)
                    power_paused = False
                    job_state = "running"
                    write_live_status(state=job_state, pid=pgid)
                batt_since = None

            # Memory available
            avail = avail_ram_bytes()
            crit = memory_pressure_critical()
            if avail < avail_min_gb * GB or crit:
                if low_mem_since is None:
                    low_mem_since = now
                elif now - low_mem_since >= low_mem_hold_s or crit:
                    return _kill_pg_verify(
                        pgid,
                        "low_mem_or_critical",
                        126,
                    )
            else:
                low_mem_since = None

            # Swap growth rate: kill only if also low RAM / critical pressure (§0.7 C)
            su = swap_used_bytes()
            swap_hist.append((now, su))
            swap_hist = [(t, u) for t, u in swap_hist if now - t <= 300]
            if len(swap_hist) >= 2:
                oldest_t, oldest_u = swap_hist[0]
                if now - oldest_t >= 60 and (su - oldest_u) > 2 * GB:
                    swap_ram_floor_gb = _env_float("WATCHDOG_SWAP_KILL_RAM_GB", 6.0)
                    avail_now = avail_ram_bytes()
                    crit_now = memory_pressure_critical()
                    if avail_now < swap_ram_floor_gb * GB or crit_now:
                        return _kill_pg_verify(
                            pgid,
                            "swap_growth>2GB/5min_and_low_ram",
                            127,
                            {
                                "avail_gb": round(avail_now / GB, 2),
                                "swap_delta_gb": round((su - oldest_u) / GB, 2),
                            },
                        )
                    log_trip(
                        "swap_growth_ignored_healthy_ram",
                        "LOG",
                        {
                            "avail_gb": round(avail_now / GB, 2),
                            "swap_delta_gb": round((su - oldest_u) / GB, 2),
                        },
                    )

            # Thermal v3: nominal/fair ignore; serious pause≤5min; critical TERM
            # thermal_min_notify kept for attach/legacy: if >=3, only critical acts.
            if not power_paused:
                level = thermal_notify_level()
                if level is None:
                    level = THERMAL_NOMINAL
                # When attach uses therm_min=3, ignore serious pauses
                effective = level
                if thermal_min_notify >= THERMAL_CRITICAL:
                    effective = level if level >= THERMAL_CRITICAL else THERMAL_NOMINAL
                elif thermal_min_notify == THERMAL_SERIOUS:
                    # only serious+ (legacy tests that set min=2)
                    pass

                if cooling:
                    # Resume when ≤ fair OR cool window elapsed
                    if effective <= THERMAL_FAIR or now >= cool_until:
                        log_trip(
                            "thermal_serious_resume",
                            "SIGCONT",
                            {"level": effective, "cool_s": round(now - (cool_until - serious_cool_s), 1)},
                        )
                        signal_pg(pgid, signal.SIGCONT)
                        cooling = False
                        job_state = "running"
                        write_live_status(state=job_state, pid=pgid, thermal_level=effective)
                elif effective >= THERMAL_CRITICAL:
                    write_live_status(state="killed_thermal_critical", pid=pgid, thermal_level=effective)
                    return _kill_pg_verify(pgid, "thermal_critical", 128, {"level": effective})
                elif effective >= THERMAL_SERIOUS:
                    serious_pause_times = [t for t in serious_pause_times if now - t <= 3600]
                    if len(serious_pause_times) >= max_serious_per_hour:
                        log_trip(
                            "thermal_serious_cap",
                            "CONTINUE",
                            {"level": effective, "pauses_1h": len(serious_pause_times)},
                        )
                        # macOS throttling is enough; do not pause again this hour
                    else:
                        serious_pause_times.append(now)
                        log_trip(
                            "thermal_serious",
                            "SIGSTOP",
                            {
                                "level": effective,
                                "cool_s": serious_cool_s,
                                "pauses_1h": len(serious_pause_times),
                            },
                        )
                        signal_pg(pgid, signal.SIGSTOP)
                        cooling = True
                        cool_until = now + serious_cool_s
                        job_state = "paused_thermal"
                        write_live_status(state=job_state, pid=pgid, thermal_level=effective)
                else:
                    # nominal / fair: do nothing (was the false-pause bug)
                    if job_state == "paused_thermal" and not cooling:
                        job_state = "running"
                        write_live_status(state=job_state, pid=pgid, thermal_level=effective)

            time.sleep(poll)
    except KeyboardInterrupt:
        if attach:
            if cooling or power_paused:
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
    finally:
        hb_stop.set()


def main() -> int:
    ap = argparse.ArgumentParser(description="Safety guard: kill/pause child on resource trips")
    ap.add_argument("--estimate-s", type=float, default=None, help="Job wall-time estimate (seconds); required for spawn")
    ap.add_argument("--poll", type=float, default=None, help="Poll interval seconds")
    ap.add_argument("--label", default="", help="Label for trip log")
    ap.add_argument("--log", default="", help="Capture child stdout/stderr to this path (200MB cap)")
    ap.add_argument("--light", action="store_true", help="Skip job.lock (self-tests / light jobs)")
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

    poll = args.poll if args.poll is not None else _env_float("WATCHDOG_POLL", 10.0)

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
        estimate_s = float(args.estimate_s) if args.estimate_s is not None else 0.0
        therm_min = args.therm_min if args.therm_min > 0 else 3

        def poll_child() -> int | None:
            return None if _pid_alive(pid) else 0

        try:
            return _guard_loop(
                pgid=pgid,
                poll_child=poll_child,
                estimate_s=estimate_s,
                poll=poll,
                label=args.label or f"attach:{pid}",
                attach=True,
                thermal_min_notify=therm_min,
                log_path=None,
            )
        finally:
            release_lock()

    cmd = args.cmd
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print(
            "usage: guard.py --estimate-s N [--light] [--log PATH] -- <command...>",
            file=sys.stderr,
        )
        return 2

    if args.estimate_s is None or float(args.estimate_s) <= 0:
        print("guard: --estimate-s SEC is mandatory and must be > 0", file=sys.stderr)
        return 2

    light = bool(args.light) or os.environ.get("WATCHDOG_LIGHT", "") in ("1", "true", "True")
    if not acquire_lock(light=light):
        print("guard: another guarded job holds watchdog/job.lock (exit 131)", file=sys.stderr)
        return 131

    log_path: Path | None = None
    log_fh = None
    if args.log:
        log_path = Path(args.log)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_fh = open(log_path, "ab", buffering=0)

    # Export for in-process safety
    env = os.environ.copy()
    # pgid == child.pid when start_new_session=True
    # set after spawn; child inherits via env we pass — need placeholder then?
    # We set GUARD_HEARTBEAT now; GUARD_PGID after we know pid — child already started.
    # Fix: set env before spawn with a pre-chosen approach: child reads GUARD_PGID from getpgid(0)
    # Mission wants GUARD_PGID exported to the job. Use a wrapper shim:
    # Actually: with start_new_session, child's pgid == child's pid. We can pass
    # GUARD_PGID after fork via... we can't. Pass HEARTBEAT path now; pass
    # GUARD_PGID=0 and also write pgid to a file the child can read, OR use
    # a tiny shell wrapper that exports after... Simplest: export GUARD_HEARTBEAT
    # and set GUARD_PGID to the child's pid in env *before* exec by using
    # a preexec that writes — child is the session leader so os.getpgrp() works
    # inside child. Still export GUARD_PGID from guard for clarity via a
    # small bootstrap:
    env["GUARD_HEARTBEAT"] = str(HEARTBEAT_PATH)
    env["GUARD_LOCK"] = str(LOCK_PATH)
    env["GUARD_PID"] = str(os.getpid())  # dead-man: alive guard ⇒ keep running
    # Child session leader: GUARD_PGID will equal getpid() in the child.
    bootstrap = (
        "import os,sys;\n"
        "os.environ['GUARD_PGID']=str(os.getpgrp());\n"
        "os.execvpe(sys.argv[1], sys.argv[1:], os.environ)\n"
    )
    wrap_cmd = [sys.executable, "-c", bootstrap, *cmd]

    try:
        child = subprocess.Popen(
            wrap_cmd,
            start_new_session=True,
            env=env,
            stdout=log_fh if log_fh else None,
            stderr=log_fh if log_fh else None,
        )
        pgid = child.pid  # session leader
        # Record for external observers
        (HERE / "last_pgid").write_text(f"{pgid}\n", encoding="utf-8")
        write_heartbeat()
        therm_min = args.therm_min if args.therm_min > 0 else 1

        rc = _guard_loop(
            pgid=pgid,
            poll_child=child.poll,
            estimate_s=float(args.estimate_s),
            poll=poll,
            label=args.label or " ".join(cmd[:3]),
            attach=False,
            thermal_min_notify=therm_min,
            log_path=log_path,
        )
        return rc
    finally:
        if log_fh is not None:
            try:
                log_fh.close()
            except Exception:
                pass
        release_lock()


if __name__ == "__main__":
    raise SystemExit(main())
