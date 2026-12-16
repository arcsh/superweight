#!/usr/bin/env python3
"""Resumable experiment queue. Survives agent disconnects.

Usage:
  python scripts/run_queue.py --deadline ISO
  python scripts/run_queue.py --status
  python scripts/run_queue.py --only p1_sweep
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

QUEUE_PATH = ROOT / "scripts" / "queue.yaml"
STATE_PATH = ROOT / "results" / "queue_state.json"
LEDGER = ROOT / "AUTONOMOUS_RUN_2.md"
LOG_DIR = ROOT / "logs"
K_HOURS = float(os.environ.get("K_HOURS", "16"))
# No new compute after deadline - 2h; paper_assets always run
COMPUTE_CUTOFF_H = 2.0
COMMIT_PUSH_EVERY = 3


def _load_yaml(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    try:
        import yaml

        return yaml.safe_load(text)
    except ImportError:
        alt = QUEUE_PATH.with_suffix(".json")
        if alt.exists():
            return json.loads(alt.read_text(encoding="utf-8"))
        raise RuntimeError("PyYAML missing and no scripts/queue.json — pip install pyyaml")


def load_queue() -> list[dict]:
    if QUEUE_PATH.exists():
        data = _load_yaml(QUEUE_PATH)
        return list(data.get("jobs") or data)
    alt = QUEUE_PATH.with_suffix(".json")
    data = json.loads(alt.read_text(encoding="utf-8"))
    return list(data.get("jobs") or data)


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


def git_commit_job(job_id: str, summary: str) -> None:
    global _COMMITS_SINCE_PUSH
    files = [
        "results/",
        "figures/",
        "paper/",
        "AUTONOMOUS_RUN_2.md",
        "STATUS.md",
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
            subprocess.run(
                ["git", "push", "origin", "HEAD:paper-extension"],
                cwd=str(ROOT),
                check=False,
            )
            _COMMITS_SINCE_PUSH = 0


def mark_skipped(state: dict, jid: str, reason: str) -> None:
    state.setdefault("jobs", {})[jid] = {
        "status": "SKIPPED",
        "reason": reason,
        "finished": datetime.now(timezone.utc).isoformat(),
    }
    save_state(state)
    append_ledger(f"- **{jid}**: SKIPPED — {reason}")


def run_job(job: dict, state: dict) -> int:
    jid = job["id"]
    est_min = float(job.get("est_minutes") or 60)
    cap_min = float(job.get("cap_minutes") or (est_min * 3))
    estimate_s = max(60.0, est_min * 60.0)
    # wall kill uses estimate; pass cap as estimate so 1x cap ≈ 3x est default
    wall_s = max(60.0, cap_min * 60.0)
    cmd = job["command"]
    if isinstance(cmd, list):
        cmd_list = cmd
    else:
        cmd_list = ["bash", "-lc", cmd]
    log_path = LOG_DIR / f"queue_{jid}.log"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    guard = [
        str(ROOT / "watchdog" / "run.sh"),
        "--estimate-s",
        str(int(wall_s / 3.0)),  # guard kills at 3× estimate → equals cap
        "--label",
        jid,
        "--log",
        str(log_path),
        "--",
        *cmd_list,
    ]
    # paper_assets / light jobs
    if job.get("light"):
        guard.insert(-1 - len(cmd_list), "--light")  # fragile; better:
        guard = [
            str(ROOT / "watchdog" / "run.sh"),
            "--estimate-s",
            str(int(wall_s / 3.0)),
            "--label",
            jid,
            "--log",
            str(log_path),
            "--light",
            "--",
            *cmd_list,
        ]
    print(f"[queue] START {jid}: {' '.join(cmd_list)}", flush=True)
    t0 = time.time()
    attempts = int((state.get("jobs") or {}).get(jid, {}).get("attempts") or 0) + 1
    state["jobs"][jid] = {
        "status": "running",
        "started": datetime.now(timezone.utc).isoformat(),
        "attempts": attempts,
    }
    save_state(state)
    p = subprocess.run(guard, cwd=str(ROOT))
    elapsed = time.time() - t0
    rc = int(p.returncode)
    ok = rc == 0 and outputs_valid(job)
    summary = f"rc={rc} ok={ok} elapsed_min={elapsed/60:.1f} attempt={attempts}"
    state["jobs"][jid] = {
        "status": "done" if ok else "failed",
        "rc": rc,
        "elapsed_s": elapsed,
        "finished": datetime.now(timezone.utc).isoformat(),
        "summary": summary,
        "attempts": attempts,
    }
    save_state(state)
    append_ledger(f"- **{jid}**: {summary}")
    git_commit_job(jid, summary)
    print(f"[queue] END {jid}: {summary}", flush=True)
    return rc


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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--k-hours", type=float, default=K_HOURS)
    ap.add_argument("--deadline", default="", help="ISO UTC deadline (supervisor sets this)")
    args = ap.parse_args()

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

    # preserve YAML list order; optional explicit `order` field
    ordered = sorted(
        enumerate(jobs),
        key=lambda iv: (int(iv[1].get("order") or (iv[0] + 1) * 10), iv[0]),
    )
    ordered = [j for _, j in ordered]
    if args.only:
        ordered = [j for j in ordered if j["id"] == args.only]

    for job in ordered:
        jid = job["id"]
        st_prev = (state.get("jobs") or {}).get(jid, {})
        if st_prev.get("status") == "SKIPPED":
            print(f"[queue] SKIP {jid} (already SKIPPED)", flush=True)
            continue
        if outputs_valid(job):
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
                # cascade: continue marking later handled by each job's deps check
                continue
            print(f"[queue] WAITDEPS {jid}: {dep_reason}", flush=True)
            continue

        is_paper = bool(job.get("paper_assets") or job.get("tier") == "paper" or jid == "paper_assets")
        now = time.time()
        if (not is_paper) and now > compute_cutoff:
            mark_skipped(state, jid, "compute cutoff (deadline−2h)")
            continue
        if (not is_paper) and now > deadline_ts:
            mark_skipped(state, jid, "deadline passed")
            continue

        # attempts: fail → retry once → cooldown 15 min → third → SKIPPED
        attempts = int(st_prev.get("attempts") or 0)
        if attempts >= 3 and st_prev.get("status") == "failed":
            mark_skipped(state, jid, f"failed {attempts} times: {st_prev.get('summary')}")
            continue
        if attempts == 2 and st_prev.get("status") == "failed":
            print(f"[queue] COOLDOWN 15min before 3rd attempt {jid}", flush=True)
            time.sleep(900)

        rc = run_job(job, state)
        if rc != 0 and not outputs_valid(job):
            st_now = state["jobs"][jid]
            att = int(st_now.get("attempts") or 1)
            if att < 2:
                print(f"[queue] RETRY {jid}", flush=True)
                rc = run_job(job, state)
                att = int(state["jobs"][jid].get("attempts") or att)
            if rc != 0 and not outputs_valid(job) and att < 3:
                print(f"[queue] COOLDOWN 15min before 3rd attempt {jid}", flush=True)
                time.sleep(900)
                rc = run_job(job, state)
                att = int(state["jobs"][jid].get("attempts") or att)
            if rc != 0 and not outputs_valid(job):
                mark_skipped(state, jid, f"failed after {att} attempts rc={rc}")
                continue

        cool = float(job.get("cooldown_s") or 60)
        time.sleep(min(cool, 120))

    # if any WAITDEPS left incomplete, return non-zero so supervisor retries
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
        # If only waiting on deps that aren't skipped, return 1 to retry
        return 1

    append_ledger("- queue pass complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
