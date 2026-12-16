#!/usr/bin/env python3
"""Resumable experiment queue. Survives agent disconnects.

Usage:
  python scripts/run_queue.py --deadline ISO
  python scripts/run_queue.py --status
  python scripts/run_queue.py --only e3_pareto
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

QUEUE_PATH = Path(os.environ.get("QUEUE_YAML", str(ROOT / "scripts" / "queue_v2.yaml")))
if not QUEUE_PATH.exists():
    QUEUE_PATH = ROOT / "scripts" / "queue.yaml"
STATE_PATH = ROOT / "results" / "queue_state.json"
LIVE_STATUS = ROOT / "results" / "live_status.json"
LEDGER = ROOT / "AUTONOMOUS_RUN_2.md"
LOG_DIR = ROOT / "logs"
K_HOURS = float(os.environ.get("K_HOURS", "14"))
# No new compute after deadline - 3h; paper_assets always run
COMPUTE_CUTOFF_H = float(os.environ.get("COMPUTE_CUTOFF_H", "3.0"))
COMMIT_PUSH_EVERY = 3
STALL_RUNNING_S = float(os.environ.get("QUEUE_STALL_RUNNING_S", str(25 * 60)))
STALL_LOADING_S = float(os.environ.get("QUEUE_STALL_LOADING_S", str(40 * 60)))
STATUS_REFRESH_S = float(os.environ.get("QUEUE_STATUS_REFRESH_S", str(30 * 60)))

HARD_ENV = {
    "GIT_TERMINAL_PROMPT": "0",
    "HF_HUB_DOWNLOAD_TIMEOUT": "60",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "HOMEBREW_NO_AUTO_UPDATE": "1",
    "PIP_NO_INPUT": "1",
    "PIP_DEFAULT_TIMEOUT": "60",
    "PYTHONUNBUFFERED": "1",
}


def _load_yaml(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    try:
        import yaml

        return yaml.safe_load(text)
    except ImportError:
        alt = path.with_suffix(".json")
        if alt.exists():
            return json.loads(alt.read_text(encoding="utf-8"))
        raise RuntimeError("PyYAML missing and no queue.json — pip install pyyaml")


def load_queue() -> list[dict]:
    data = _load_yaml(QUEUE_PATH) if QUEUE_PATH.exists() else {}
    return list(data.get("jobs") or data or [])


def load_state() -> dict:
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    return {"started_at": None, "jobs": {}}


def save_state(state: dict) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")


def outputs_valid(job: dict) -> bool:
    outs = job.get("outputs") or []
    if not outs:
        return False
    for rel in outs:
        p = ROOT / rel
        if not p.exists() or p.stat().st_size < 8:
            return False
        if p.suffix == ".json":
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                return False
            req = job.get("required_keys") or []
            for k in req:
                if k not in data:
                    return False
            for k, v in (job.get("required_values") or {}).items():
                if data.get(k) != v:
                    return False
        elif p.suffix == ".jsonl":
            n = sum(1 for line in p.open() if line.strip())
            min_lines = int(job.get("min_jsonl_lines") or 1)
            if n < min_lines:
                return False
    return True


def append_ledger(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with LEDGER.open("a", encoding="utf-8") as f:
        f.write(f"\n### queue {ts}\n{msg}\n")


_COMMITS_SINCE_PUSH = 0


def _git_push_nonblocking() -> None:
    """Push with hard timeout; never block the queue."""
    wrapper = [
        sys.executable,
        "-c",
        (
            "import subprocess,sys; "
            "r=subprocess.run(['git','push','origin','HEAD:paper-extension'],"
            "cwd=sys.argv[1],timeout=120); sys.exit(r.returncode)"
        ),
        str(ROOT),
    ]
    try:
        subprocess.run(wrapper, cwd=str(ROOT), timeout=130, check=False)
    except Exception as e:
        append_ledger(f"- git push timed out/failed: {e}")


def git_commit_job(job_id: str, summary: str) -> None:
    global _COMMITS_SINCE_PUSH
    files = [
        "results/",
        "figures/",
        "paper/",
        "AUTONOMOUS_RUN_2.md",
        "STATUS.md",
        "RESUME.md",
        "results/queue_state.json",
    ]
    subprocess.run(["git", "add", *files], cwd=str(ROOT), check=False)
    st = subprocess.run(
        ["git", "status", "--porcelain"], cwd=str(ROOT), capture_output=True, text=True
    )
    if not st.stdout.strip():
        return
    msg = f"{job_id}: {summary}"[:200]
    p = subprocess.run(["git", "commit", "-m", msg], cwd=str(ROOT), check=False)
    if p.returncode == 0:
        _COMMITS_SINCE_PUSH += 1
        if _COMMITS_SINCE_PUSH >= COMMIT_PUSH_EVERY:
            _git_push_nonblocking()
            _COMMITS_SINCE_PUSH = 0


def mark_skipped(state: dict, jid: str, reason: str) -> None:
    state.setdefault("jobs", {})[jid] = {
        "status": "SKIPPED",
        "reason": reason,
        "finished": datetime.now(timezone.utc).isoformat(),
    }
    save_state(state)
    append_ledger(f"- **{jid}**: SKIPPED — {reason}")


def write_live(**fields) -> None:
    try:
        LIVE_STATUS.parent.mkdir(parents=True, exist_ok=True)
        cur: dict = {}
        if LIVE_STATUS.exists():
            try:
                cur = json.loads(LIVE_STATUS.read_text(encoding="utf-8"))
            except Exception:
                cur = {}
        cur.update(fields)
        cur["queue_updated_utc"] = datetime.now(timezone.utc).isoformat()
        LIVE_STATUS.write_text(json.dumps(cur, indent=2) + "\n", encoding="utf-8")
    except Exception:
        pass


def preflight_disk_ram() -> None:
    """§0.7 B: free disk ≥60GB (else wipe data/tmp only); RAM ≥8GB or wait ≤10min."""
    tmp = ROOT / "data" / "tmp"
    usage = shutil.disk_usage(str(ROOT))
    if usage.free < 60 * (1024**3):
        if tmp.exists():
            for p in tmp.iterdir():
                try:
                    if p.is_dir():
                        shutil.rmtree(p, ignore_errors=True)
                    else:
                        p.unlink(missing_ok=True)
                except Exception:
                    pass
            append_ledger("- preflight: cleared data/tmp/ (disk <60GB)")
    # RAM wait
    try:
        from watchdog.guard import avail_ram_bytes

        need = float(os.environ.get("QUEUE_PREFLIGHT_RAM_GB", "8"))
        wait_s = float(os.environ.get("QUEUE_PREFLIGHT_RAM_WAIT_S", "600"))
        deadline = time.time() + wait_s
        while time.time() < deadline:
            avail = avail_ram_bytes()
            if avail >= need * (1024**3):
                return
            print(
                f"[queue] preflight: avail_RAM={avail/1024**3:.1f}GB < {need}GB; waiting",
                flush=True,
            )
            time.sleep(15)
        print("[queue] preflight: RAM still low; starting anyway (guard active)", flush=True)
    except Exception:
        return


def validate_job(jid: str) -> bool:
    v = ROOT / "scripts" / "validate_result.py"
    if not v.exists():
        return True
    p = subprocess.run(
        [sys.executable, str(v), jid],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=120,
    )
    if p.returncode != 0:
        append_ledger(f"- validate_result {jid} FAIL: {(p.stdout or p.stderr)[:300]}")
        return False
    return True


def refresh_status_light() -> None:
    try:
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "status.py")],
            cwd=str(ROOT),
            timeout=60,
            check=False,
            stdin=subprocess.DEVNULL,
        )
    except Exception:
        pass
    try:
        tables = ROOT / "scripts" / "make_paper_tables.py"
        if tables.exists():
            subprocess.run(
                [sys.executable, str(tables), "--light"],
                cwd=str(ROOT),
                timeout=60,
                check=False,
                stdin=subprocess.DEVNULL,
            )
    except Exception:
        pass


def mem_tier_for_attempt(attempts: int, last_rc: int | None) -> int:
    """On memory/swap kill (126/127), bump tier."""
    if last_rc in (126, 127):
        return min(2, max(0, attempts))  # attempt1→tier0, after kill attempt2→tier1
    return min(2, max(0, attempts - 1)) if last_rc in (126, 127) else 0


def inject_mem_tier(cmd_list: list[str], tier: int) -> list[str]:
    if tier <= 0:
        return cmd_list
    # Prefer flag if script accepts it; else env
    out = list(cmd_list)
    if out and out[0].endswith("python") or (len(out) > 1 and "python" in out[0]):
        # insert after script path if present
        if "--mem-tier" not in out:
            # find .py path
            for i, tok in enumerate(out):
                if tok.endswith(".py"):
                    out[i + 1 : i + 1] = ["--mem-tier", str(tier)]
                    break
            else:
                out += ["--mem-tier", str(tier)]
    return out


class ProgressWatchdog(threading.Thread):
    """Kill stalled job from queue side (§0.7 A)."""

    def __init__(self, proc: subprocess.Popen, jid: str, stop_evt: threading.Event):
        super().__init__(name=f"queue-stall-{jid}", daemon=True)
        self.proc = proc
        self.jid = jid
        self.stop_evt = stop_evt
        self.killed_stall = False

    def run(self) -> None:
        poll = float(os.environ.get("QUEUE_STALL_POLL_S", "30"))
        while not self.stop_evt.wait(poll):
            if self.proc.poll() is not None:
                return
            try:
                if not LIVE_STATUS.exists():
                    continue
                st = json.loads(LIVE_STATUS.read_text(encoding="utf-8"))
            except Exception:
                continue
            state = str(st.get("state") or "running")
            if state.startswith("paused") or "thermal" in state:
                continue
            lp = st.get("last_progress_utc") or st.get("updated_utc")
            if not lp:
                continue
            try:
                tprog = datetime.fromisoformat(str(lp).replace("Z", "+00:00")).timestamp()
            except Exception:
                continue
            age = time.time() - tprog
            limit = STALL_LOADING_S if state in ("loading", "installing") else STALL_RUNNING_S
            if state == "running" and age > limit:
                append_ledger(f"- stall kill {self.jid}: no progress {age:.0f}s (limit {limit})")
                self.killed_stall = True
                try:
                    os.killpg(self.proc.pid, signal.SIGTERM)
                except Exception:
                    try:
                        self.proc.terminate()
                    except Exception:
                        pass
                return


def run_job(job: dict, state: dict, *, mem_tier: int = 0) -> int:
    jid = job["id"]
    est_min = float(job.get("est_minutes") or 60)
    cap_min = float(job.get("cap_minutes") or (est_min * 3))
    wall_s = max(60.0, cap_min * 60.0)
    cmd = job["command"]
    if isinstance(cmd, list):
        cmd_list = list(cmd)
    else:
        cmd_list = ["bash", "-lc", cmd]
    cmd_list = inject_mem_tier(cmd_list, mem_tier)
    log_path = LOG_DIR / f"queue_{jid}.log"
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    preflight_disk_ram()

    env = os.environ.copy()
    env.update(HARD_ENV)
    env["QUEUE_JOB_ID"] = jid
    env["MEM_TIER"] = str(mem_tier)

    guard = [
        str(ROOT / "watchdog" / "run.sh"),
        "--estimate-s",
        str(int(wall_s / 3.0)),
        "--label",
        jid,
        "--log",
        str(log_path),
    ]
    if job.get("light"):
        guard.append("--light")
    guard += ["--", *cmd_list]

    print(f"[queue] START {jid} mem_tier={mem_tier}: {' '.join(cmd_list)}", flush=True)
    t0 = time.time()
    attempts = int((state.get("jobs") or {}).get(jid, {}).get("attempts") or 0) + 1
    state["jobs"][jid] = {
        "status": "running",
        "started": datetime.now(timezone.utc).isoformat(),
        "attempts": attempts,
        "mem_tier": mem_tier,
    }
    save_state(state)
    write_live(
        job=jid,
        state="running",
        rows_done=0,
        rows_total=None,
        last_progress_utc=datetime.now(timezone.utc).isoformat(),
        mem_tier=mem_tier,
    )

    # stdin=DEVNULL — no interactive hangs
    p = subprocess.Popen(
        guard,
        cwd=str(ROOT),
        env=env,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )
    stop_evt = threading.Event()
    wd = ProgressWatchdog(p, jid, stop_evt)
    wd.start()
    rc = p.wait()
    stop_evt.set()
    wd.join(timeout=5)
    elapsed = time.time() - t0

    if wd.killed_stall:
        rc = 124
        summary = f"rc={rc} stalled elapsed_min={elapsed/60:.1f} attempt={attempts}"
        state["jobs"][jid] = {
            "status": "failed",
            "rc": rc,
            "elapsed_s": elapsed,
            "finished": datetime.now(timezone.utc).isoformat(),
            "summary": summary,
            "attempts": attempts,
            "stalled": True,
            "mem_tier": mem_tier,
        }
        save_state(state)
        append_ledger(f"- **{jid}**: {summary}")
        print(f"[queue] END {jid}: {summary}", flush=True)
        return rc

    ok = rc == 0 and outputs_valid(job)
    if ok:
        if not validate_job(jid):
            ok = False
            # one validation retry handled by caller
            state["jobs"][jid] = {
                "status": "failed",
                "rc": rc,
                "elapsed_s": elapsed,
                "finished": datetime.now(timezone.utc).isoformat(),
                "summary": f"rc={rc} invalid_output attempt={attempts}",
                "attempts": attempts,
                "invalid_output": True,
                "mem_tier": mem_tier,
            }
            save_state(state)
            append_ledger(f"- **{jid}**: invalid output")
            git_commit_job(jid, "invalid_output")
            print(f"[queue] END {jid}: invalid_output", flush=True)
            return 2

    summary = f"rc={rc} ok={ok} elapsed_min={elapsed/60:.1f} attempt={attempts} mem_tier={mem_tier}"
    state["jobs"][jid] = {
        "status": "done" if ok else "failed",
        "rc": rc,
        "elapsed_s": elapsed,
        "finished": datetime.now(timezone.utc).isoformat(),
        "summary": summary,
        "attempts": attempts,
        "mem_tier": mem_tier,
    }
    save_state(state)
    append_ledger(f"- **{jid}**: {summary}")
    if ok:
        git_commit_job(jid, summary)
        # update RESUME lightly
        try:
            resume = ROOT / "RESUME.md"
            resume.write_text(
                f"# RESUME\n\nUpdated: {datetime.now(timezone.utc).isoformat()}\n\n"
                f"Last job: **{jid}** {summary}\n\n"
                f"Next: continue queue_v2.\n",
                encoding="utf-8",
            )
        except Exception:
            pass
    print(f"[queue] END {jid}: {summary}", flush=True)
    return rc if not ok else 0


def deps_ok(job: dict, state: dict, jobs_by_id: dict) -> tuple[bool, str]:
    for d in job.get("depends_on") or []:
        if d not in jobs_by_id:
            return False, f"missing dep {d}"
        if outputs_valid(jobs_by_id[d]):
            continue
        st = (state.get("jobs") or {}).get(d, {}).get("status")
        if st == "SKIPPED" or (isinstance(st, str) and st.startswith("skipped")):
            return False, f"dep {d} SKIPPED"
        if st != "done":
            return False, f"dep {d} not done"
    return True, ""


def parse_deadline(s: str | None) -> float | None:
    if not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except Exception:
        return None


def next_mem_tier(prev_tier: int, rc: int) -> int:
    if rc in (126, 127):
        return min(2, prev_tier + 1)
    return prev_tier


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--k-hours", type=float, default=K_HOURS)
    ap.add_argument("--deadline", default="", help="ISO UTC deadline (supervisor sets this)")
    ap.add_argument("--queue", default="", help="Override queue yaml path")
    args = ap.parse_args()

    global QUEUE_PATH
    if args.queue:
        QUEUE_PATH = Path(args.queue)

    jobs = load_queue()
    jobs_by_id = {j["id"]: j for j in jobs}
    state = load_state()
    if not state.get("started_at"):
        state["started_at"] = datetime.now(timezone.utc).isoformat()
        state["k_hours"] = args.k_hours
        save_state(state)

    if args.status:
        for j in jobs:
            jid = j["id"]
            valid = outputs_valid(j)
            st = (state.get("jobs") or {}).get(jid, {})
            print(
                f"{jid}: outputs_ok={valid} state={st.get('status','pending')} {st.get('summary','')}"
            )
        return 0

    deadline_ts = parse_deadline(args.deadline) or (
        datetime.fromisoformat(state["started_at"].replace("Z", "+00:00")).timestamp()
        + args.k_hours * 3600.0
    )
    compute_cutoff = deadline_ts - COMPUTE_CUTOFF_H * 3600.0
    last_status_refresh = time.time()

    ordered = sorted(
        enumerate(jobs),
        key=lambda iv: (int(iv[1].get("order") or (iv[0] + 1) * 10), iv[0]),
    )
    ordered = [j for _, j in ordered]
    if args.only:
        ordered = [j for j in ordered if j["id"] == args.only]

    for job in ordered:
        # periodic STATUS/tables refresh
        if time.time() - last_status_refresh >= STATUS_REFRESH_S:
            refresh_status_light()
            last_status_refresh = time.time()

        jid = job["id"]
        st_prev = (state.get("jobs") or {}).get(jid, {})
        if st_prev.get("status") == "SKIPPED":
            print(f"[queue] SKIP {jid} (already SKIPPED)", flush=True)
            continue
        if outputs_valid(job) and validate_job(jid):
            print(f"[queue] SKIP {jid} (outputs valid)", flush=True)
            state.setdefault("jobs", {})[jid] = {
                "status": "done",
                "summary": "skipped_outputs_exist",
            }
            save_state(state)
            continue

        ok_deps, dep_reason = deps_ok(job, state, jobs_by_id)
        if not ok_deps:
            if "SKIPPED" in dep_reason:
                mark_skipped(state, jid, dep_reason)
                continue
            print(f"[queue] WAITDEPS {jid}: {dep_reason}", flush=True)
            continue

        is_paper = bool(
            job.get("paper_assets") or job.get("tier") == "paper" or jid == "paper_assets"
        )
        now = time.time()
        if (not is_paper) and now > compute_cutoff:
            mark_skipped(state, jid, "compute cutoff (deadline−3h)")
            continue
        if (not is_paper) and now > deadline_ts:
            mark_skipped(state, jid, "deadline passed")
            continue

        attempts = int(st_prev.get("attempts") or 0)
        if attempts >= 3 and st_prev.get("status") == "failed":
            mark_skipped(state, jid, f"failed {attempts} times: {st_prev.get('summary')}")
            continue

        mem_tier = int(st_prev.get("mem_tier") or 0)
        last_rc = st_prev.get("rc")
        if st_prev.get("status") == "failed" and last_rc in (126, 127):
            mem_tier = next_mem_tier(mem_tier, int(last_rc))

        print(f"[queue] SCHEDULE {jid} attempts={attempts} mem_tier={mem_tier}", flush=True)

        # attempt 1 → 2 (mem bump if 126/127) → 3 after 15min cool → SKIPPED
        rc = run_job(job, state, mem_tier=mem_tier)
        if not (rc == 0 and outputs_valid(job)):
            if state["jobs"][jid].get("invalid_output"):
                print(f"[queue] RETRY after invalid_output {jid}", flush=True)
                rc = run_job(job, state, mem_tier=mem_tier)
                if not (rc == 0 and outputs_valid(job)):
                    mark_skipped(state, jid, "invalid output")
            else:
                if rc in (126, 127):
                    mem_tier = next_mem_tier(mem_tier, rc)
                    print(f"[queue] mem step-down → tier {mem_tier} for {jid}", flush=True)
                print(f"[queue] RETRY {jid}", flush=True)
                rc = run_job(job, state, mem_tier=mem_tier)
                if not (rc == 0 and outputs_valid(job)):
                    if rc in (126, 127):
                        mem_tier = next_mem_tier(mem_tier, rc)
                    print(f"[queue] COOLDOWN 15min before 3rd attempt {jid}", flush=True)
                    time.sleep(900)
                    rc = run_job(job, state, mem_tier=mem_tier)
                    att = int(state["jobs"][jid].get("attempts") or 3)
                    if not (rc == 0 and outputs_valid(job)):
                        mark_skipped(state, jid, f"failed after {att} attempts rc={rc}")

        cool = float(job.get("cooldown_s") or 60)
        time.sleep(min(cool, 120))

    refresh_status_light()

    incomplete = []
    for job in ordered:
        jid = job["id"]
        if outputs_valid(job):
            continue
        st = (state.get("jobs") or {}).get(jid, {}).get("status")
        if st in ("done", "SKIPPED") or (isinstance(st, str) and st.startswith("skipped")):
            continue
        incomplete.append(jid)

    if incomplete:
        append_ledger(f"- queue pass incomplete: {incomplete}")
        return 1

    append_ledger("- queue pass complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
