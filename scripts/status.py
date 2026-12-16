#!/usr/bin/env python3
"""Read-only one-screen status. Also writes STATUS.md. Target < 3 s."""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATUS_MD = ROOT / "STATUS.md"
LIVE = ROOT / "results" / "live_status.json"
QUEUE_STATE = ROOT / "results" / "queue_state.json"
QUEUE_YAML = Path(os.environ.get("QUEUE_YAML", str(ROOT / "scripts" / "queue_v2.yaml")))
if not QUEUE_YAML.exists():
    QUEUE_YAML = ROOT / "scripts" / "queue.yaml"
TRIPS = ROOT / "watchdog" / "trips.log"
HB = ROOT / "watchdog" / "heartbeat"
LOCK_D = ROOT / "watchdog" / "supervisor.lock.d"
GB = 1024**3


def _run(cmd: list[str], timeout: float = 2.0) -> str:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        return (p.stdout or "") + (p.stderr or "")
    except Exception:
        return ""


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except Exception:
        return False


def _ps_state(pid: int) -> str:
    out = _run(["ps", "-o", "state=", "-p", str(pid)]).strip()
    return out or "?"


def _pgrep(pat: str) -> list[tuple[int, str]]:
    out = _run(["pgrep", "-lf", pat])
    rows = []
    for line in out.splitlines():
        parts = line.strip().split(None, 1)
        if not parts:
            continue
        try:
            rows.append((int(parts[0]), parts[1] if len(parts) > 1 else ""))
        except ValueError:
            pass
    return rows


def _load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _avail_ram_gb() -> float:
    text = _run(["vm_stat"])
    ps = 16384
    try:
        ps = int(_run(["pagesize"]).strip().splitlines()[0])
    except Exception:
        pass
    pages = {}
    for m in re.finditer(r"^Pages\s+([^:]+):\s+(\d+)", text, re.M):
        pages[m.group(1).strip().lower()] = int(m.group(2))
    return (pages.get("free", 0) + pages.get("inactive", 0) + pages.get("purgeable", 0)) * ps / GB


def _swap_used() -> str:
    return _run(["sysctl", "-n", "vm.swapusage"]).strip() or "?"


def _disk_free() -> str:
    out = _run(["df", "-h", "/"])
    lines = out.strip().splitlines()
    return lines[1] if len(lines) > 1 else "?"


def _on_ac() -> str:
    out = _run(["pmset", "-g", "batt"])
    if "AC Power" in out:
        return "AC"
    if "Battery Power" in out:
        return "Battery"
    return "?"


def _thermal() -> str:
    # prefer notify via guard helper
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    out = _run(
        [
            str(ROOT / ".venv" / "bin" / "python")
            if (ROOT / ".venv" / "bin" / "python").exists()
            else "python3",
            "-c",
            "from watchdog.guard import thermal_notify_level; print(thermal_notify_level())",
        ]
    )
    try:
        lvl = int(out.strip().splitlines()[-1])
        return {0: "nominal", 1: "fair", 2: "serious", 3: "critical"}.get(lvl, str(lvl))
    except Exception:
        return "?"


def main() -> int:
    lines: list[str] = []
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    lines.append(f"# STATUS  ({now})")
    lines.append("")

    # supervisor
    spid = None
    if (LOCK_D / "pid").exists():
        try:
            spid = int((LOCK_D / "pid").read_text().strip())
        except Exception:
            spid = None
    if spid and _pid_alive(spid):
        st = _ps_state(spid)
        flag = " **T=STOPPED**" if st.startswith("T") else ""
        lines.append(f"supervisor: pid={spid} state={st}{flag}")
    else:
        lines.append("supervisor: not running")

    # queue / guard / job
    rq = _pgrep("scripts/run_queue.py")
    gd = _pgrep("watchdog/guard.py")
    lines.append(f"run_queue: {[(p, _ps_state(p)) for p, _ in rq] or 'none'}")
    lines.append(f"guard: {[(p, _ps_state(p)) for p, _ in gd] or 'none'}")
    for p, cmd in gd:
        if _ps_state(p).startswith("T"):
            lines.append(f"  WARN guard {p} in state T")

    live = _load_json(LIVE)
    # Prefer live_status; if stale, fall back to newest queue_*.log mtime
    log_age = None
    try:
        logs = sorted((ROOT / "logs").glob("queue_*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
        if logs:
            log_age = time.time() - logs[0].stat().st_mtime
    except Exception:
        pass
    if live:
        age_s = None
        lp = live.get("last_progress_utc") or live.get("updated_utc")
        if lp:
            try:
                t = datetime.fromisoformat(str(lp).replace("Z", "+00:00")).timestamp()
                age_s = time.time() - t
            except Exception:
                pass
        # if live_status stale but log still writing, use log age
        if age_s is not None and log_age is not None and age_s > 120 and log_age < age_s:
            age_s = log_age
            live = {**live, "state": live.get("state") or "running"}
        age = f"{age_s:.0f}s" if age_s is not None else "?"
        lines.append(
            f"job: {live.get('job')} state={live.get('state')} "
            f"progress={live.get('rows_done')}/{live.get('rows_total')} "
            f"last_progress_age={age} pid={live.get('pid')}"
            + (f" log_age={log_age:.0f}s" if log_age is not None else "")
        )
    else:
        lines.append(f"job: (no live_status.json) log_age={log_age}")

    # heartbeat age
    if HB.exists():
        try:
            ts = float(HB.read_text().strip().split()[0])
            lines.append(f"heartbeat_age: {time.time() - ts:.1f}s")
        except Exception:
            lines.append("heartbeat_age: ?")
    else:
        lines.append("heartbeat_age: missing")

    # queue table
    state = _load_json(QUEUE_STATE)
    jobs = state.get("jobs") or {}
    lines.append("")
    lines.append("## Queue")
    lines.append(f"started_at={state.get('started_at')} k_hours={state.get('k_hours')}")
    # order from yaml ids
    ids = re.findall(r"(?m)^\s*-\s*id:\s*(\S+)", QUEUE_YAML.read_text() if QUEUE_YAML.exists() else "")
    if not ids:
        ids = list(jobs.keys())
    for jid in ids:
        st = jobs.get(jid) or {}
        status = st.get("status", "pending")
        dur = ""
        if st.get("elapsed_s") is not None:
            dur = f" {float(st['elapsed_s'])/60:.1f}min"
        lines.append(f"- {jid}: {status}{dur} {st.get('summary', '')}")

    lines.append("")
    lines.append("## Host")
    lines.append(f"thermal: {_thermal()}")
    lines.append(f"avail_RAM: {_avail_ram_gb():.1f} GB")
    lines.append(f"swap: {_swap_used()}")
    lines.append(f"disk: {_disk_free()}")
    lines.append(f"power: {_on_ac()}")

    lines.append("")
    lines.append("## Last 5 trips")
    if TRIPS.exists():
        trips = TRIPS.read_text(encoding="utf-8", errors="replace").splitlines()
        for t in trips[-5:]:
            lines.append(f"- {t[:160]}")
    else:
        lines.append("- (none)")

    # deadline
    dl = ROOT / "watchdog" / "deadline_iso"
    if dl.exists():
        lines.append("")
        lines.append(f"deadline: {dl.read_text().strip()}")

    text = "\n".join(lines) + "\n"
    STATUS_MD.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
