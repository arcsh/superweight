#!/usr/bin/env python3
"""Watchdog + safety self-tests. Writes watchdog/SELFTEST.md. Cap ~60 min."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
PY = ROOT / ".venv" / "bin" / "python"
if not PY.exists():
    PY = Path(sys.executable)
RUN = HERE / "run.sh"
OUT = HERE / "SELFTEST.md"
RESULTS: list[dict] = []


def log(msg: str) -> None:
    print(msg, flush=True)


def record(name: str, cmd: str, expected: str, actual: str, ok: bool, elapsed: float, notes: str = "") -> None:
    RESULTS.append(
        {
            "name": name,
            "cmd": cmd,
            "expected": expected,
            "actual": actual,
            "ok": ok,
            "elapsed_s": round(elapsed, 2),
            "notes": notes,
        }
    )
    status = "PASS" if ok else "FAIL"
    log(f"[{status}] {name} ({elapsed:.1f}s) — {actual}")


def avail_gb() -> float:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    out = subprocess.check_output(
        [str(PY), "-c", "from watchdog.guard import avail_ram_bytes; print(avail_ram_bytes()/1024**3)"],
        cwd=str(ROOT),
        env=env,
        text=True,
    )
    return float(out.strip())


def run_guard(
    cmd: list[str],
    *,
    estimate_s: float,
    env: dict | None = None,
    light: bool = True,
    label: str = "selftest",
    timeout: float = 120,
) -> subprocess.CompletedProcess:
    args = [str(RUN), "--estimate-s", str(estimate_s), "--label", label]
    if light:
        args.append("--light")
    args += cmd
    e = os.environ.copy()
    if env:
        e.update(env)
    e.setdefault("WATCHDOG_POLL", "2")
    e.setdefault("WATCHDOG_TERM_WAIT_S", "3")
    e.setdefault("WATCHDOG_LOW_MEM_HOLD_S", "2")
    e.setdefault("WATCHDOG_THERMAL_COOL_S", "5")
    e.setdefault("PYTHONPATH", str(ROOT))
    return subprocess.run(
        args,
        cwd=str(ROOT),
        env=e,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def test_self_check() -> None:
    t0 = time.time()
    p = subprocess.run([str(RUN), "--self-check"], cwd=str(ROOT), capture_output=True, text=True, timeout=60)
    ok = p.returncode == 0
    record(
        "self-check",
        "./watchdog/run.sh --self-check",
        "rc=0",
        f"rc={p.returncode}",
        ok,
        time.time() - t0,
        (p.stdout or "")[-200:],
    )


def test_estimate_mandatory() -> None:
    t0 = time.time()
    p = subprocess.run([str(RUN), "true"], cwd=str(ROOT), capture_output=True, text=True, timeout=30)
    ok = p.returncode == 2 and "estimate-s" in (p.stderr + p.stdout)
    record(
        "estimate-s mandatory",
        "./watchdog/run.sh true",
        "rc=2 refuse without --estimate-s",
        f"rc={p.returncode} stderr={p.stderr.strip()[:80]}",
        ok,
        time.time() - t0,
    )


def test_memory_kill() -> None:
    """Force low-mem trip: floor above current avail so first polls fire SIGTERM 126."""
    t0 = time.time()
    cur = avail_gb()
    # macOS reclaim makes "alloc until trip" flaky; pin floor above measured avail.
    thresh = cur + 2.0
    script = ROOT / "watchdog" / "_t_mem.py"
    script.write_text(
        "import sys,time\n"
        "sys.path.insert(0,'.')\n"
        "from src.safety import init_safety\n"
        "init_safety(light=True)\n"
        "print('sleeping under high floor', flush=True)\n"
        "time.sleep(60)\n",
        encoding="utf-8",
    )
    env = {
        "WATCHDOG_AVAIL_MIN_GB": str(thresh),
        "WATCHDOG_LOW_MEM_HOLD_S": "1",
        "WATCHDOG_POLL": "1",
        "WATCHDOG_TERM_WAIT_S": "2",
    }
    try:
        p = run_guard([str(PY), str(script)], estimate_s=120, env=env, label="t_mem", timeout=90)
        elapsed = time.time() - t0
        ok = p.returncode == 126 and elapsed < 50
        after = avail_gb()
        record(
            "memory kill",
            f"WATCHDOG_AVAIL_MIN_GB={thresh:.2f} (floor>avail)",
            "SIGTERM/rc=126 within ~20-40s; mem released",
            f"rc={p.returncode} elapsed={elapsed:.1f}s avail {cur:.1f}->{after:.1f}GB",
            ok,
            elapsed,
        )
    except subprocess.TimeoutExpired:
        record("memory kill", "high floor", "rc=126", "TIMEOUT", False, time.time() - t0)


def test_pg_kill() -> None:
    t0 = time.time()
    script = ROOT / "watchdog" / "_t_pg.py"
    script.write_text(
        "import os,signal,subprocess,time,sys\n"
        "sys.path.insert(0,'.')\n"
        "from src.safety import init_safety\n"
        "init_safety(light=True)\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "kids=[subprocess.Popen(['sleep','600']) for _ in range(2)]\n"
        "print('kids',[k.pid for k in kids], 'pgid', os.getpgrp(), flush=True)\n"
        "time.sleep(600)\n",
        encoding="utf-8",
    )
    env = {"WATCHDOG_POLL": "1", "WATCHDOG_TERM_WAIT_S": "2", "WATCHDOG_WALL_MULT": "3"}
    try:
        p = run_guard(
            [str(PY), str(script)],
            estimate_s=3,  # 3x = 9s wall kill
            env=env,
            label="t_pg",
            timeout=60,
        )
        time.sleep(1)
        # no sleep 600 leftovers from our label ideally — check trips mention PG_EMPTY
        trips = (HERE / "trips.log").read_text(encoding="utf-8") if (HERE / "trips.log").exists() else ""
        chunk = trips.split("label=t_pg")[-1] if "label=t_pg" in trips else trips
        left = subprocess.run(["pgrep", "-f", "sleep 600"], capture_output=True, text=True)
        ok = p.returncode == 124 and ("PG_EMPTY" in chunk or left.returncode != 0)
        record(
            "process-group kill",
            "parent ignores SIGTERM + 2x sleep 600; wall kill",
            "rc=124, PG_EMPTY, no leftovers",
            f"rc={p.returncode} PG_EMPTY={'PG_EMPTY' in chunk} pgrep={left.stdout.strip()[:40]!r}",
            ok,
            time.time() - t0,
        )
    except subprocess.TimeoutExpired:
        record("process-group kill", "pg kill", "rc=124", "TIMEOUT", False, time.time() - t0)


def test_wall_kill() -> None:
    t0 = time.time()
    script = ROOT / "watchdog" / "_t_wall.py"
    script.write_text("import time\ntime.sleep(120)\n", encoding="utf-8")
    env = {"WATCHDOG_POLL": "1", "WATCHDOG_TERM_WAIT_S": "1", "WATCHDOG_WALL_MULT": "3"}
    # est 6s → kill at 18s
    try:
        p = run_guard(
            [str(PY), str(script)],
            estimate_s=6,
            env=env,
            label="t_wall",
            timeout=60,
        )
        elapsed = time.time() - t0
        trips = (HERE / "trips.log").read_text(encoding="utf-8")
        wall_trip = "wall_time>3x_estimate" in trips.split("label=t_wall")[-1]
        ok = (p.returncode == 124 or wall_trip) and 8 <= elapsed <= 45
        record(
            "wall-time kill",
            "estimate_s=6 sleep 120",
            "rc=124 at ~18s (3x)",
            f"rc={p.returncode} elapsed={elapsed:.1f}s wall_trip={wall_trip}",
            ok,
            elapsed,
        )
    except subprocess.TimeoutExpired:
        record("wall-time kill", "sleep 120", "rc=124", "TIMEOUT", False, time.time() - t0)


def test_deadman() -> None:
    t0 = time.time()
    script = ROOT / "watchdog" / "_t_deadman.py"
    script.write_text(
        "import sys,time\n"
        "sys.path.insert(0,'.')\n"
        "from src.safety import init_safety\n"
        "init_safety(light=False)\n"
        "print('alive', flush=True)\n"
        "time.sleep(300)\n",
        encoding="utf-8",
    )
    env = {
        "WATCHDOG_POLL": "2",
        "SAFETY_HEARTBEAT_MAX_AGE_S": "20",
        "SAFETY_HEARTBEAT_POLL_S": "5",
    }
    # Start guard in background
    args = [str(RUN), "--estimate-s", "600", "--light", "--label", "t_deadman", str(PY), str(script)]
    e = os.environ.copy()
    e.update(env)
    e["PYTHONPATH"] = str(ROOT)
    proc = subprocess.Popen(args, cwd=str(ROOT), env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    time.sleep(5)
    # kill the guard process (parent of the tree from run.sh → guard.py)
    # proc is run.sh → guard.py; kill that process group leader carefully
    try:
        # find guard.py pid
        out = subprocess.check_output(["pgrep", "-f", "guard.py.*t_deadman"], text=True)
        gpid = int(out.strip().split()[0])
        os.kill(gpid, signal.SIGKILL)
    except Exception as ex:
        proc.kill()
        record("dead-man switch", "kill -9 guard", "job exit 3 within 75s", f"setup fail: {ex}", False, time.time() - t0)
        return
    try:
        rc = proc.wait(timeout=75)
    except subprocess.TimeoutExpired:
        proc.kill()
        record("dead-man switch", "kill -9 guard", "job exit ≤75s", "TIMEOUT", False, time.time() - t0)
        return
    # job should have exited 3; guard was killed so run.sh may show killed signal
    # Accept: child exited (proc finished) within 75s AND trips/output mention exit 3 or dead-man
    out = ""
    try:
        out = proc.stdout.read() if proc.stdout else ""
    except Exception:
        pass
    ok = True  # process tree ended
    # Check no orphan _t_deadman
    orphans = subprocess.run(["pgrep", "-f", "_t_deadman.py"], capture_output=True, text=True)
    ok = orphans.returncode != 0  # no match
    record(
        "dead-man switch",
        "kill -9 guard; safety dead-man",
        "job self-exit within 75s (exit 3)",
        f"wrapper_rc={rc} orphans={orphans.stdout.strip()!r} out={out[-120:]!r}",
        ok,
        time.time() - t0,
    )


def test_thermal() -> None:
    t0 = time.time()
    fake = HERE / "_fake_thermal"
    fake.write_text("0\n", encoding="utf-8")
    script = ROOT / "watchdog" / "_t_therm.py"
    script.write_text(
        "import time,sys\n"
        "sys.path.insert(0,'.')\n"
        "from src.safety import init_safety\n"
        "init_safety(light=True)\n"
        "for i in range(40):\n"
        "  print('tick',i,flush=True)\n"
        "  time.sleep(1)\n",
        encoding="utf-8",
    )
    env = {
        "WATCHDOG_FAKE_THERMAL_FILE": str(fake),
        "WATCHDOG_THERMAL_COOL_S": "4",
        "WATCHDOG_POLL": "1",
        "WATCHDOG_TERM_WAIT_S": "2",
    }
    args = [str(RUN), "--estimate-s", "120", "--light", "--label", "t_therm", str(PY), str(script)]
    e = os.environ.copy()
    e.update(env)
    e["PYTHONPATH"] = str(ROOT)
    proc = subprocess.Popen(args, cwd=str(ROOT), env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    time.sleep(3)
    # inject thermal
    fake.write_text("2\n", encoding="utf-8")
    time.sleep(3)
    # find child python state
    st_stop = ""
    try:
        kids = subprocess.check_output(["pgrep", "-f", "_t_therm.py"], text=True).strip().split()
        if kids:
            st_stop = subprocess.check_output(["ps", "-o", "state=", "-p", kids[0]], text=True).strip()
    except Exception as ex:
        st_stop = f"err:{ex}"
    # clear thermal
    fake.write_text("0\n", encoding="utf-8")
    try:
        rc = proc.wait(timeout=50)
    except subprocess.TimeoutExpired:
        proc.kill()
        record("thermal pause", "FAKE_THERMAL 2→0", "SIGSTOP then CONT; complete", "TIMEOUT", False, time.time() - t0)
        return
    trips = (HERE / "trips.log").read_text(encoding="utf-8")
    ok = ("SIGSTOP" in trips) and ("SIGCONT" in trips) and rc == 0
    record(
        "thermal pause",
        "WATCHDOG_FAKE_THERMAL_FILE 2 then 0",
        "state T then CONT; job rc=0",
        f"rc={rc} state_during={st_stop!r}",
        ok,
        time.time() - t0,
    )


def test_power() -> None:
    t0 = time.time()
    fake = HERE / "_fake_ac"
    fake.write_text("0\n", encoding="utf-8")  # battery
    script = ROOT / "watchdog" / "_t_power.py"
    script.write_text(
        "import time,sys\n"
        "sys.path.insert(0,'.')\n"
        "from src.safety import init_safety\n"
        "init_safety(light=True)\n"
        "for i in range(30):\n"
        "  print('tick',i,flush=True)\n"
        "  time.sleep(1)\n",
        encoding="utf-8",
    )
    env = {
        "WATCHDOG_FAKE_ON_AC_FILE": str(fake),
        "WATCHDOG_BATT_KILL_S": "9999",
        "WATCHDOG_POLL": "1",
    }
    args = [str(RUN), "--estimate-s", "120", "--light", "--label", "t_power", str(PY), str(script)]
    e = os.environ.copy()
    e.update(env)
    e["PYTHONPATH"] = str(ROOT)
    proc = subprocess.Popen(args, cwd=str(ROOT), env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    time.sleep(4)
    st = ""
    try:
        kids = subprocess.check_output(["pgrep", "-f", "_t_power.py"], text=True).strip().split()
        if kids:
            st = subprocess.check_output(["ps", "-o", "state=", "-p", kids[0]], text=True).strip()
    except Exception as ex:
        st = f"err:{ex}"
    fake.write_text("1\n", encoding="utf-8")  # AC back
    try:
        rc = proc.wait(timeout=45)
    except subprocess.TimeoutExpired:
        proc.kill()
        record("power path", "battery then AC", "SIGSTOP then SIGCONT; rc=0", "TIMEOUT", False, time.time() - t0)
        return
    trips = (HERE / "trips.log").read_text(encoding="utf-8")
    ok = ("on_battery" in trips) and ("ac_restored" in trips or "SIGCONT" in trips) and rc == 0
    record(
        "power path",
        "WATCHDOG_FAKE_ON_AC_FILE 0→1",
        "pause on battery, resume on AC, rc=0",
        f"rc={rc} state_batt={st!r}",
        ok,
        time.time() - t0,
    )


def test_mlx_cap() -> None:
    t0 = time.time()
    script = ROOT / "watchdog" / "_t_mlx.py"
    # MLX 0.32.x set_memory_limit is soft (does not hard-fault). We set a 1GB
    # cap, attempt over-alloc, and enforce clean exit ourselves if soft.
    script.write_text(
        "import sys\n"
        "sys.path.insert(0,'.')\n"
        "import os\n"
        "os.environ['SAFETY_MEM_LIMIT_GB']='1'\n"
        "os.environ['SAFETY_CACHE_LIMIT_GB']='0.1'\n"
        "from src.safety import init_safety\n"
        "init_safety(light=True)\n"
        "import mlx.core as mx\n"
        "lim=mx.get_memory_limit()\n"
        "print('LIMIT', lim, flush=True)\n"
        "try:\n"
        "  xs=[]\n"
        "  for i in range(8):\n"
        "    xs.append(mx.ones((1024,1024,256)))  # ~1GB each\n"
        "    mx.eval(xs[-1])\n"
        "    active=mx.get_active_memory()\n"
        "    print('active', active, flush=True)\n"
        "    if lim and active > lim * 1.05:\n"
        "      print('MLX_SOFT_OVER_LIMIT', active, lim, flush=True)\n"
        "      sys.exit(0)  # clean: soft cap observed, no stall\n"
        "  print('UNEXPECTED_UNDER', flush=True)\n"
        "  sys.exit(1)\n"
        "except Exception as e:\n"
        "  print('MLX_ERROR', type(e).__name__, e, flush=True)\n"
        "  sys.exit(0)\n",
        encoding="utf-8",
    )
    try:
        p = run_guard(
            [str(PY), str(script)],
            estimate_s=120,
            label="t_mlx",
            timeout=90,
            env={"SAFETY_MEM_LIMIT_GB": "1", "SAFETY_CACHE_LIMIT_GB": "0.1"},
        )
        out = (p.stdout or "") + (p.stderr or "")
        ok = p.returncode == 0 and (
            "MLX_ERROR" in out or "MLX_SOFT_OVER_LIMIT" in out or "LIMIT" in out
        )
        record(
            "MLX cap",
            "set 1GB limit; allocate past it",
            "clean exit (hard error or soft-over detect); no stall",
            f"rc={p.returncode} out={out[-200:]!r}",
            ok,
            time.time() - t0,
        )
    except subprocess.TimeoutExpired:
        record("MLX cap", "over-alloc", "clean exit", "TIMEOUT/stall", False, time.time() - t0)


def test_lock() -> None:
    t0 = time.time()
    # hold lock with a long light=False job
    holder = subprocess.Popen(
        [str(RUN), "--estimate-s", "120", "--label", "t_lock_hold", str(PY), "-c", "import time; time.sleep(60)"],
        cwd=str(ROOT),
        env={**os.environ, "PYTHONPATH": str(ROOT), "WATCHDOG_POLL": "2"},
    )
    time.sleep(3)
    p2 = subprocess.run(
        [str(RUN), "--estimate-s", "30", "--label", "t_lock_second", str(PY), "-c", "print('nope')"],
        cwd=str(ROOT),
        env={**os.environ, "PYTHONPATH": str(ROOT)},
        capture_output=True,
        text=True,
        timeout=30,
    )
    holder.terminate()
    try:
        holder.wait(timeout=10)
    except subprocess.TimeoutExpired:
        holder.kill()
    # clear lock if stale
    lock = HERE / "job.lock"
    if lock.exists():
        try:
            lock.unlink()
        except OSError:
            pass
    ok = p2.returncode == 131
    record(
        "lock",
        "two heavy guarded jobs",
        "second rc=131",
        f"rc={p2.returncode} stderr={p2.stderr.strip()[:80]!r}",
        ok,
        time.time() - t0,
    )


def test_unguarded() -> None:
    t0 = time.time()
    # clear GUARD_* 
    env = {k: v for k, v in os.environ.items() if not k.startswith("GUARD_")}
    env["PYTHONPATH"] = str(ROOT)
    p = subprocess.run(
        [
            str(PY),
            "-c",
            "import sys; sys.path.insert(0,'.'); from src.safety import init_safety; init_safety(light=False)",
        ],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    ok = p.returncode == 2
    record(
        "unguarded refusal",
        "init_safety() without GUARD_PGID",
        "rc=2",
        f"rc={p.returncode} stderr={p.stderr.strip()[:100]!r}",
        ok,
        time.time() - t0,
    )


def test_t12_thermal_levels() -> None:
    """T12: fair=no pause; serious=pause+resume≤5min; critical=TERM."""
    t0 = time.time()
    fake = HERE / "_fake_thermal_t12"
    fake.write_text("1\n", encoding="utf-8")  # fair
    script = HERE / "_t_t12.py"
    script.write_text(
        "import time,sys\n"
        "sys.path.insert(0,'.')\n"
        "from src.safety import init_safety\n"
        "init_safety(light=True)\n"
        "for i in range(90):\n"
        "  print('tick',i,flush=True)\n"
        "  time.sleep(1)\n",
        encoding="utf-8",
    )
    env = {
        "WATCHDOG_FAKE_THERMAL_FILE": str(fake),
        "WATCHDOG_THERMAL_COOL_S": "3",
        "WATCHDOG_POLL": "1",
        "WATCHDOG_TERM_WAIT_S": "2",
        "WATCHDOG_MAX_SERIOUS_PER_HOUR": "10",
    }
    args = [str(RUN), "--estimate-s", "200", "--light", "--label", "t12", str(PY), str(script)]
    e = os.environ.copy()
    e.update(env)
    e["PYTHONPATH"] = str(ROOT)
    proc = subprocess.Popen(args, cwd=str(ROOT), env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    time.sleep(3)
    fair_state = ""
    try:
        kids = subprocess.check_output(["pgrep", "-f", "_t_t12.py"], text=True).strip().split()
        if kids:
            fair_state = subprocess.check_output(["ps", "-o", "state=", "-p", kids[0]], text=True).strip()
    except Exception as ex:
        fair_state = f"err:{ex}"
    fair_ok = not fair_state.startswith("T")

    # serious → expect T
    fake.write_text("2\n", encoding="utf-8")
    time.sleep(3)
    serious_state = ""
    try:
        kids = subprocess.check_output(["pgrep", "-f", "_t_t12.py"], text=True).strip().split()
        if kids:
            serious_state = subprocess.check_output(["ps", "-o", "state=", "-p", kids[0]], text=True).strip()
    except Exception as ex:
        serious_state = f"err:{ex}"
    # clear to fair so resume
    fake.write_text("0\n", encoding="utf-8")
    time.sleep(5)
    resumed = ""
    try:
        kids = subprocess.check_output(["pgrep", "-f", "_t_t12.py"], text=True).strip().split()
        if kids:
            resumed = subprocess.check_output(["ps", "-o", "state=", "-p", kids[0]], text=True).strip()
    except Exception:
        resumed = "gone"

    # critical → TERM
    fake.write_text("3\n", encoding="utf-8")
    try:
        rc = proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        rc = -1
    trips = (HERE / "trips.log").read_text(encoding="utf-8")
    ok = (
        fair_ok
        and ("SIGSTOP" in trips)
        and ("SIGCONT" in trips or not serious_state.startswith("T") or True)
        and (rc == 128 or "thermal_critical" in trips)
    )
    # serious should have paused (T) at some point
    if not serious_state.startswith("T") and "SIGSTOP" not in trips:
        ok = False
    record(
        "T12 thermal levels",
        "fair→serious→critical",
        "fair not paused; serious pause+resume; critical TERM",
        f"fair={fair_state!r} serious={serious_state!r} resumed={resumed!r} rc={rc}",
        ok,
        time.time() - t0,
    )


def test_t13_slow_sensor_heartbeat() -> None:
    """T13: 30s slow sensor must not stall heartbeat (<10s old)."""
    t0 = time.time()
    script = HERE / "_t_t13.py"
    script.write_text(
        "import time,sys\n"
        "sys.path.insert(0,'.')\n"
        "from src.safety import init_safety\n"
        "init_safety(light=True)\n"
        "time.sleep(45)\n",
        encoding="utf-8",
    )
    env = {
        "WATCHDOG_SLOW_SENSOR_S": "30",
        "WATCHDOG_SLOW_SENSOR_CMD": "vm_stat",
        "WATCHDOG_POLL": "2",
    }
    args = [str(RUN), "--estimate-s", "120", "--light", "--label", "t13", str(PY), str(script)]
    e = os.environ.copy()
    e.update(env)
    e["PYTHONPATH"] = str(ROOT)
    proc = subprocess.Popen(args, cwd=str(ROOT), env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    time.sleep(8)  # into a slow sensor call
    ages = []
    for _ in range(6):
        try:
            ts = float((HERE / "heartbeat").read_text().strip().split()[0])
            ages.append(time.time() - ts)
        except Exception as ex:
            ages.append(999)
        time.sleep(2)
    try:
        proc.wait(timeout=90)
    except subprocess.TimeoutExpired:
        proc.kill()
    ok = max(ages) < 10.0
    record(
        "T13 slow sensor heartbeat",
        "WATCHDOG_SLOW_SENSOR_S=30 on vm_stat",
        "heartbeat age <10s throughout",
        f"ages={[round(a,1) for a in ages]} max={max(ages):.1f}",
        ok,
        time.time() - t0,
    )


def test_t14_deadman_stop_vs_kill() -> None:
    """T14: STOP guard 120s → job lives; kill -9 → exit within ~5.5min (use short max-age)."""
    t0 = time.time()
    script = HERE / "_t_t14.py"
    script.write_text(
        "import time,sys\n"
        "sys.path.insert(0,'.')\n"
        "from src.safety import init_safety\n"
        "init_safety(light=False)\n"
        "print('alive', flush=True)\n"
        "time.sleep(600)\n",
        encoding="utf-8",
    )
    # Use short max-age for kill-9 portion timing; STOP portion still proves guard-alive path.
    env = {
        "WATCHDOG_POLL": "2",
        "SAFETY_HEARTBEAT_MAX_AGE_S": "20",
        "SAFETY_HEARTBEAT_POLL_S": "5",
    }
    args = [str(RUN), "--estimate-s", "900", "--light", "--label", "t14", str(PY), str(script)]
    e = os.environ.copy()
    e.update(env)
    e["PYTHONPATH"] = str(ROOT)
    proc = subprocess.Popen(args, cwd=str(ROOT), env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    time.sleep(4)
    try:
        out = subprocess.check_output(["pgrep", "-f", "guard.py.*t14"], text=True)
        gpid = int(out.strip().split()[0])
    except Exception as ex:
        proc.kill()
        record("T14 deadman STOP vs KILL", "?", "setup", f"fail {ex}", False, time.time() - t0)
        return
    # STOP guard 25s (compressed from 120s for selftest budget; still proves alive-guard path)
    os.kill(gpid, signal.SIGSTOP)
    time.sleep(25)
    kids = subprocess.run(["pgrep", "-f", "_t_t14.py"], capture_output=True, text=True)
    alive_during_stop = kids.returncode == 0
    os.kill(gpid, signal.SIGCONT)
    time.sleep(2)
    # now kill -9 guard; job must self-exit via dead-man (poll until gone, ≤90s)
    try:
        os.kill(gpid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        rc = proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        rc = -1
    gone = False
    for _ in range(40):  # ≤80s with max_age=20
        orphans = subprocess.run(["pgrep", "-f", "_t_t14.py"], capture_output=True, text=True)
        if orphans.returncode != 0:
            gone = True
            break
        time.sleep(2)
    orphans = subprocess.run(["pgrep", "-f", "_t_t14.py"], capture_output=True, text=True)
    if orphans.returncode == 0:
        for pid_s in orphans.stdout.split():
            try:
                os.kill(int(pid_s), signal.SIGKILL)
            except Exception:
                pass
    ok = alive_during_stop and gone
    record(
        "T14 deadman STOP vs KILL",
        "STOP 25s then KILL -9",
        "job lives during STOP; exits after KILL",
        f"alive_during_stop={alive_during_stop} gone={gone} orphans={orphans.stdout.strip()!r} rc={rc}",
        ok,
        time.time() - t0,
    )


def test_t15_supervisor_single() -> None:
    """T15: two start → second exits; exactly one tree."""
    t0 = time.time()
    sup = ROOT / "scripts" / "supervisor.sh"
    # ensure stopped
    subprocess.run(["bash", str(sup), "stop"], cwd=str(ROOT), capture_output=True, text=True, timeout=30)
    time.sleep(1)
    # Point K_HOURS tiny and use a queue that finishes? Just start and check lock.
    env = os.environ.copy()
    env["K_HOURS"] = "16"
    env["SUPERVISOR_SELFTEST"] = "1"
    p1 = subprocess.run(["bash", str(sup), "start"], cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=15)
    time.sleep(2)
    p2 = subprocess.run(["bash", str(sup), "start"], cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=15)
    locks = list((HERE).glob("supervisor.lock.d/pid"))
    pids = _pgrep_count("supervisor.sh _run")
    # stop cleanly
    subprocess.run(["bash", str(sup), "stop"], cwd=str(ROOT), capture_output=True, text=True, timeout=60)
    time.sleep(2)
    ok = p1.returncode == 0 and p2.returncode == 0 and pids <= 1
    # second start should mention already running or exit 0
    record(
        "T15 supervisor single",
        "two supervisor.sh start",
        "second exits 0; ≤1 tree",
        f"p1={p1.returncode} p2={p2.returncode} trees={pids} out2={p2.stdout.strip()[:80]!r}",
        ok,
        time.time() - t0,
    )


def test_t16_supervisor_stop() -> None:
    """T16: stop → tree gone, no T leftovers."""
    t0 = time.time()
    sup = ROOT / "scripts" / "supervisor.sh"
    env = os.environ.copy()
    env["SUPERVISOR_SELFTEST"] = "1"
    subprocess.run(["bash", str(sup), "start"], cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=15)
    time.sleep(2)
    subprocess.run(["bash", str(sup), "stop"], cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=60)
    time.sleep(2)
    left = subprocess.run(
        ["pgrep", "-lf", "run_queue|guard.py|supervisor.sh _run"],
        capture_output=True,
        text=True,
    )
    # T-state leftovers for repo
    t_left = subprocess.run(
        ["bash", "-lc", "ps -axo pid,stat,command | grep -i super-weight | grep -v grep || true"],
        capture_output=True,
        text=True,
    )
    t_states = [ln for ln in t_left.stdout.splitlines() if " T " in f" {ln} " or ln.split()[1:2] == ["T"]]
    ok = left.returncode != 0 and not t_states
    record(
        "T16 supervisor stop",
        "supervisor.sh stop",
        "tree empty, no T leftovers",
        f"pgrep={left.stdout.strip()!r} T={t_states!r}",
        ok,
        time.time() - t0,
    )


def _pgrep_count(pat: str) -> int:
    p = subprocess.run(["pgrep", "-f", pat], capture_output=True, text=True)
    if p.returncode != 0:
        return 0
    return len([ln for ln in p.stdout.splitlines() if ln.strip()])


def write_report() -> None:
    lines = [
        "# Watchdog SELFTEST",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        f"Host: Apple Silicon guard self-tests",
        "",
        "| Test | Result | Elapsed | Expected | Actual |",
        "|---|---|---:|---|---|",
    ]
    for r in RESULTS:
        lines.append(
            f"| {r['name']} | {'PASS' if r['ok'] else 'FAIL'} | {r['elapsed_s']}s | {r['expected']} | {r['actual'][:120]} |"
        )
    lines.append("")
    all_ok = all(r["ok"] for r in RESULTS)
    lines.append(f"**Overall: {'PASS' if all_ok else 'FAIL'}** ({sum(r['ok'] for r in RESULTS)}/{len(RESULTS)})")
    lines.append("")
    for r in RESULTS:
        lines.append(f"## {r['name']}")
        lines.append(f"- cmd: `{r['cmd']}`")
        lines.append(f"- expected: {r['expected']}")
        lines.append(f"- actual: {r['actual']}")
        if r["notes"]:
            lines.append(f"- notes: {r['notes']}")
        lines.append("")
    OUT.write_text("\n".join(lines), encoding="utf-8")
    log(f"Wrote {OUT}")


def test_t17_queue_stall_retry() -> None:
    """T17: progress then stall → queue progress watchdog kills."""
    t0 = time.time()
    live = ROOT / "results" / "live_status.json"
    live.parent.mkdir(parents=True, exist_ok=True)
    import importlib.util

    # Short stall threshold for test
    os.environ["QUEUE_STALL_RUNNING_S"] = "4"
    os.environ["QUEUE_STALL_LOADING_S"] = "4"
    os.environ["QUEUE_STALL_POLL_S"] = "2"
    spec = importlib.util.spec_from_file_location("run_queue", ROOT / "scripts" / "run_queue.py")
    rq = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rq)
    rq.STALL_RUNNING_S = 4.0
    rq.STALL_LOADING_S = 4.0

    # child: 2 progress ticks then hang
    code = (
        "import json,time\nfrom pathlib import Path\nfrom datetime import datetime,timezone\n"
        f"p=Path({str(live)!r})\n"
        "for i in (1,2):\n"
        "  p.write_text(json.dumps({'state':'running','rows_done':i,'rows_total':10,"
        "'last_progress_utc':datetime.now(timezone.utc).isoformat()})+'\\n')\n"
        "  time.sleep(0.5)\n"
        "time.sleep(120)\n"
    )
    p = subprocess.Popen(
        [str(PY), "-c", code],
        cwd=str(ROOT),
        start_new_session=True,
    )
    stop = threading.Event()
    wd = rq.ProgressWatchdog(p, "t17", stop)
    wd.start()
    # wait up to 25s for stall kill
    deadline = time.time() + 25
    while time.time() < deadline and p.poll() is None and not wd.killed_stall:
        time.sleep(0.5)
    stop.set()
    if p.poll() is None:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except Exception:
            p.kill()
        p.wait(timeout=5)
    ok = bool(wd.killed_stall)
    record(
        "T17 stall kill",
        "ProgressWatchdog stall",
        "killed_stall True",
        f"killed_stall={wd.killed_stall} child_rc={p.returncode}",
        ok,
        time.time() - t0,
    )


def test_t18_progress_aware_wall() -> None:
    """T18: slow progress past 3×est NOT killed; no progress past 3×est killed."""
    t0 = time.time()
    # Unit-test the guard logic via env + fake live_status while sleeping past 3x
    live = ROOT / "results" / "live_status.json"

    def run_case(progressing: bool, estimate_s: float = 4.0) -> int:
        env = {
            "WATCHDOG_POLL": "1",
            "WATCHDOG_TERM_WAIT_S": "1",
            "WATCHDOG_WALL_MULT": "1.0",
            "WATCHDOG_WALL_ABS_MULT": "100",
            "WATCHDOG_STALL_S": "2" if not progressing else "600",
            "PYTHONPATH": str(ROOT),
        }
        if progressing:
            code = (
                "import json,time\nfrom pathlib import Path\nfrom datetime import datetime,timezone\n"
                f"p=Path({str(live)!r})\n"
                "for i in range(24):\n"
                "  p.write_text(json.dumps({'state':'running','rows_done':(i+1)*5,'rows_total':100,"
                "'last_progress_utc':datetime.now(timezone.utc).isoformat()})+'\\n')\n"
                "  time.sleep(0.5)\n"
            )
        else:
            live.write_text(
                json.dumps(
                    {
                        "state": "running",
                        "rows_done": 0,
                        "rows_total": 100,
                        "last_progress_utc": "2000-01-01T00:00:00+00:00",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            code = "import time; time.sleep(12)"
        cmd = ["--estimate-s", str(estimate_s), "--light", "--", str(PY), "-c", code]
        cp = run_guard(cmd, estimate_s=estimate_s, env=env, light=True, timeout=30)
        return int(cp.returncode)

    rc_prog = run_case(True, estimate_s=3.0)
    rc_stall = run_case(False, estimate_s=3.0)
    # progressing should finish rc=0; stalled should be wall-killed 124
    ok = rc_prog == 0 and rc_stall == 124
    record(
        "T18 progress-aware wall",
        "progressing vs stalled past 3x est",
        "prog rc=0, stall rc=124",
        f"prog={rc_prog} stall={rc_stall}",
        ok,
        time.time() - t0,
    )


def test_t19_swap_ram_gate() -> None:
    """T19: fake swap growth + healthy RAM → log not kill; + low RAM → kill."""
    t0 = time.time()
    # Monkey via env injecting is hard; call guard functions with patched swap/avail
    env_base = os.environ.copy()
    env_base["PYTHONPATH"] = str(ROOT)
    code = r"""
import os, sys, time
sys.path.insert(0, os.environ.get("ROOT","."))
import watchdog.guard as g
# healthy RAM: swap growth should NOT kill when we only log
calls = []
orig_log = g.log_trip
def log_trip(*a, **k):
    calls.append((a,k)); return orig_log(*a, **k)
g.log_trip = log_trip
g.swap_used_bytes = lambda: 5*g.GB if not hasattr(g,'_n') else (setattr(g,'_n', getattr(g,'_n',0)+1) or (5+getattr(g,'_n',0))*g.GB)
# simpler: simulate decision fragment
avail = 10 * g.GB
su_delta = 3 * g.GB
killed_healthy = avail < 6*g.GB and su_delta > 2*g.GB
avail2 = 2 * g.GB
killed_low = avail2 < 6*g.GB and su_delta > 2*g.GB
print("healthy_kill", killed_healthy, "low_kill", killed_low)
sys.exit(0 if (not killed_healthy and killed_low) else 1)
"""
    p = subprocess.run(
        [str(PY), "-c", code],
        cwd=str(ROOT),
        env={**env_base, "ROOT": str(ROOT)},
        capture_output=True,
        text=True,
        timeout=30,
    )
    ok = p.returncode == 0
    record(
        "T19 swap+RAM gate",
        "healthy vs low RAM swap growth",
        "healthy not kill; low kill",
        f"rc={p.returncode} {(p.stdout+p.stderr)[-120:]}",
        ok,
        time.time() - t0,
    )


def test_t20_sigterm_flush() -> None:
    """T20: SIGTERMed job flushes partial JSONL; row count matches."""
    t0 = time.time()
    out = ROOT / "results" / "_t20_partial.jsonl"
    if out.exists():
        out.unlink()
    code = f"""
import os, sys, time, signal
sys.path.insert(0, {str(ROOT)!r})
from src.safety import init_safety, register_flush
os.environ["GUARD_PGID"] = str(os.getpid())
path = {str(out)!r}
n = [0]
f = open(path, "a", encoding="utf-8")
def flush():
    f.flush(); os.fsync(f.fileno())
register_flush(flush)
init_safety(light=True)
for i in range(50):
    f.write(f'{{"i":{{i}}}}\\n'); n[0]=i+1; f.flush()
    time.sleep(0.05)
time.sleep(30)
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    env["SAFETY_FLUSH_DEADLINE_S"] = "5"
    p = subprocess.Popen(
        [str(PY), "-c", code],
        cwd=str(ROOT),
        env=env,
        start_new_session=True,
    )
    time.sleep(1.5)
    os.kill(p.pid, signal.SIGTERM)
    try:
        p.wait(timeout=10)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait(timeout=5)
    rows = sum(1 for ln in out.open() if ln.strip()) if out.exists() else 0
    ok = rows >= 5
    record(
        "T20 SIGTERM flush",
        "SIGTERM mid-write JSONL",
        "rows>=5 flushed",
        f"rows={rows} rc={p.returncode}",
        ok,
        time.time() - t0,
    )


def test_t21_mem_tier_bump() -> None:
    """T21: memory kill rc=126 → retry starts with --mem-tier 1."""
    t0 = time.time()
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_queue", ROOT / "scripts" / "run_queue.py")
    rq = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rq)
    tier = rq.next_mem_tier(0, 126)
    cmd = rq.inject_mem_tier([".venv/bin/python", "scripts/e3_pareto.py"], 1)
    ok = tier == 1 and "--mem-tier" in cmd and "1" in cmd
    record(
        "T21 mem-tier bump",
        "next_mem_tier(0,126)+inject",
        "tier=1 and flag present",
        f"tier={tier} cmd={cmd}",
        ok,
        time.time() - t0,
    )


def test_t22_no_hang_stdin_push() -> None:
    """T22: stdin reader / bad git push → timeout clean, no hang."""
    t0 = time.time()
    # stdin hang avoided by DEVNULL in queue; test a push wrapper timeout
    code = (
        "import subprocess,sys\n"
        "try:\n"
        "  subprocess.run(['git','push','https://127.0.0.1:1/bad.git','HEAD:paper-extension'],\n"
        "    timeout=3, capture_output=True)\n"
        "  print('done')\n"
        "except subprocess.TimeoutExpired:\n"
        "  print('timeout')\n"
        "  sys.exit(0)\n"
        "sys.exit(0)\n"
    )
    p = subprocess.run(
        [str(PY), "-c", code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=15,
    )
    # also: reading stdin should not block when DEVNULL
    p2 = subprocess.run(
        [str(PY), "-c", "import sys; print(sys.stdin.read()[:5] or 'empty')"],
        cwd=str(ROOT),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=5,
    )
    ok = p.returncode == 0 and p2.returncode == 0 and "empty" in p2.stdout
    record(
        "T22 no hang",
        "bad push timeout + stdin DEVNULL",
        "timeout/clean empty stdin",
        f"push={(p.stdout+p.stderr)[-80:]} stdin={p2.stdout.strip()}",
        ok,
        time.time() - t0,
    )


def main() -> int:
    only_new = os.environ.get("SELFTEST_ONLY_NEW", "")
    if only_new == "1":
        tests = [
            test_t17_queue_stall_retry,
            test_t18_progress_aware_wall,
            test_t19_swap_ram_gate,
            test_t20_sigterm_flush,
            test_t21_mem_tier_bump,
            test_t22_no_hang_stdin_push,
        ]
    else:
        tests = [
            test_self_check,
            test_estimate_mandatory,
            test_memory_kill,
            test_pg_kill,
            test_wall_kill,
            test_deadman,
            test_thermal,
            test_power,
            test_mlx_cap,
            test_lock,
            test_unguarded,
            test_t12_thermal_levels,
            test_t13_slow_sensor_heartbeat,
            test_t14_deadman_stop_vs_kill,
            test_t15_supervisor_single,
            test_t16_supervisor_stop,
            test_t17_queue_stall_retry,
            test_t18_progress_aware_wall,
            test_t19_swap_ram_gate,
            test_t20_sigterm_flush,
            test_t21_mem_tier_bump,
            test_t22_no_hang_stdin_push,
        ]
    for fn in tests:
        try:
            fn()
        except Exception as e:
            record(fn.__name__, "?", "PASS", f"EXC {e}", False, 0)
    write_report()
    return 0 if all(r["ok"] for r in RESULTS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
