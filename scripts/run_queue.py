#!/usr/bin/env python3
"""Resumable experiment queue. Survives agent disconnects.

Usage:
  python scripts/run_queue.py                  # run until done / deadline
  python scripts/run_queue.py --status         # print job states
  python scripts/run_queue.py --only p1_sweep  # one job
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
DEADLINE_MARGIN_H = 1.5


def _load_yaml(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    try:
        import yaml

        return yaml.safe_load(text)
    except ImportError:
        # minimal subset parser for our queue format (no nested structures beyond lists of maps)
        return json.loads(_yaml_to_jsonish(text))


def _yaml_to_jsonish(text: str) -> str:
    """Fallback: prefer installing pyyaml; else require queue.json."""
    alt = path_json = QUEUE_PATH.with_suffix(".json")
    if alt.exists():
        return alt.read_text(encoding="utf-8")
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


def git_commit_job(job_id: str, summary: str) -> None:
    files = ["results/", "figures/", "AUTONOMOUS_RUN_2.md", "results/queue_state.json"]
    subprocess.run(["git", "add", *files], cwd=str(ROOT), check=False)
    # only commit if staged changes
    st = subprocess.run(["git", "status", "--porcelain"], cwd=str(ROOT), capture_output=True, text=True)
    if not st.stdout.strip():
        return
    msg = f"{job_id}: {summary}"[:200]
    subprocess.run(["git", "commit", "-m", msg], cwd=str(ROOT), check=False)


def run_job(job: dict, state: dict) -> int:
    jid = job["id"]
    est_min = float(job.get("est_minutes") or 60)
    estimate_s = max(60.0, est_min * 60.0)
    cmd = job["command"]
    if isinstance(cmd, list):
        cmd_list = cmd
    else:
        cmd_list = ["bash", "-lc", cmd]
    log_path = LOG_DIR / f"queue_{jid}.log"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    label = jid
    guard = [
        str(ROOT / "watchdog" / "run.sh"),
        "--estimate-s",
        str(int(estimate_s)),
        "--label",
        label,
        "--log",
        str(log_path),
        "--",
        *cmd_list,
    ]
    print(f"[queue] START {jid}: {' '.join(cmd_list)}", flush=True)
    t0 = time.time()
    state["jobs"][jid] = {"status": "running", "started": datetime.now(timezone.utc).isoformat()}
    save_state(state)
    p = subprocess.run(guard, cwd=str(ROOT))
    elapsed = time.time() - t0
    rc = int(p.returncode)
    ok = rc == 0 and outputs_valid(job)
    summary = f"rc={rc} ok={ok} elapsed_min={elapsed/60:.1f}"
    state["jobs"][jid] = {
        "status": "done" if ok else "failed",
        "rc": rc,
        "elapsed_s": elapsed,
        "finished": datetime.now(timezone.utc).isoformat(),
        "summary": summary,
    }
    save_state(state)
    append_ledger(f"- **{jid}**: {summary}")
    git_commit_job(jid, summary)
    print(f"[queue] END {jid}: {summary}", flush=True)
    return rc


def deps_ok(job: dict, state: dict, jobs_by_id: dict) -> bool:
    for d in job.get("depends_on") or []:
        if outputs_valid(jobs_by_id[d]):
            continue
        st = (state.get("jobs") or {}).get(d, {}).get("status")
        if st != "done":
            return False
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--k-hours", type=float, default=K_HOURS)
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
            print(f"{jid}: outputs_ok={valid} state={st.get('status','pending')} {st.get('summary','')}")
        return 0

    started = datetime.fromisoformat(state["started_at"].replace("Z", "+00:00"))
    deadline = started.timestamp() + (args.k_hours - DEADLINE_MARGIN_H) * 3600.0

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
        if outputs_valid(job):
            print(f"[queue] SKIP {jid} (outputs valid)", flush=True)
            state.setdefault("jobs", {})[jid] = {
                "status": "done",
                "summary": "skipped_outputs_exist",
            }
            save_state(state)
            continue
        if not deps_ok(job, state, jobs_by_id):
            print(f"[queue] WAITDEPS {jid}", flush=True)
            continue
        if time.time() > deadline and not job.get("allow_after_deadline"):
            print(f"[queue] DEADLINE skip new compute {jid}", flush=True)
            append_ledger(f"- **{jid}**: skipped (queue deadline K−1.5h)")
            state.setdefault("jobs", {})[jid] = {"status": "skipped_deadline"}
            save_state(state)
            continue

        rc = run_job(job, state)
        if rc != 0 and not outputs_valid(job):
            # one retry
            print(f"[queue] RETRY {jid}", flush=True)
            rc = run_job(job, state)
            if rc != 0 and not outputs_valid(job):
                append_ledger(f"- **{jid}**: FAILED after retry; continuing non-dependent jobs")
                continue
        # cooldown
        cool = float(job.get("cooldown_s") or 60)
        time.sleep(cool)

    append_ledger("- queue pass complete (or deadline)")
    return 0


if __name__ == "__main__":
    # Ensure we are under caffeinate when launched directly without wrapper
    raise SystemExit(main())
