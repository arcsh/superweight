#!/usr/bin/env python3
"""Exit 0 iff the FINAL MISSION completion contract holds. Else print missing items."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MISSING: list[str] = []


def miss(msg: str) -> None:
    MISSING.append(msg)
    print(f"MISSING: {msg}")


def load_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        miss(f"{path.relative_to(ROOT)} unreadable: {e}")
        return None


def deadline_passed(state: dict) -> bool:
    started = state.get("started_at")
    k = float(state.get("k_hours") or 16)
    if not started:
        return False
    try:
        t0 = datetime.fromisoformat(started.replace("Z", "+00:00")).timestamp()
    except Exception:
        return False
    return datetime.now(timezone.utc).timestamp() >= t0 + k * 3600.0


def check_queue() -> None:
    state_path = ROOT / "results" / "queue_state.json"
    if not state_path.exists():
        miss("results/queue_state.json")
        return
    state = load_json(state_path) or {}
    jobs = state.get("jobs") or {}
    queue_path = ROOT / "scripts" / "queue.yaml"
    expected_ids: list[str] = []
    if queue_path.exists():
        text = queue_path.read_text(encoding="utf-8")
        expected_ids = re.findall(r"(?m)^\s*-\s*id:\s*(\S+)", text)
    open_jobs = []
    for jid, st in jobs.items():
        if not isinstance(st, dict):
            continue
        status = str(st.get("status") or "").lower()
        if status in ("pending", "running"):
            open_jobs.append(f"{jid}={status}")
        elif status in ("failed", "manual stop"):
            # unfinished unless deadline
            open_jobs.append(f"{jid}={status}")
    # also: expected jobs not yet terminal
    for jid in expected_ids:
        st = jobs.get(jid) or {}
        status = str(st.get("status") or "pending").lower()
        if status in ("done", "skipped", "skipped_deadline") or status.startswith("skipped"):
            continue
        # SKIPPED with reason ok
        if status == "skipped" or "skip" in status:
            continue
        if jid not in [x.split("=")[0] for x in open_jobs]:
            if status in ("pending", "running", "failed", "") or jid not in jobs:
                open_jobs.append(f"{jid}={status or 'missing'}")
    if open_jobs and not deadline_passed(state):
        miss(f"queue still open: {', '.join(open_jobs)}")


def check_paper_numbers() -> None:
    pn = ROOT / "results" / "paper_numbers.json"
    if not pn.exists():
        miss("results/paper_numbers.json")
        return
    data = load_json(pn)
    if not isinstance(data, dict):
        miss("paper_numbers.json not a dict")
        return
    # expect map of name -> {value, source} or nested
    entries = data.get("numbers") if isinstance(data.get("numbers"), dict) else data
    if not isinstance(entries, dict) or not entries:
        miss("paper_numbers.json empty")
        return
    for key, val in entries.items():
        if key in ("meta", "generated_at", "git_commit"):
            continue
        if isinstance(val, dict):
            src = val.get("source") or val.get("file") or val.get("path")
            if not src:
                miss(f"paper_numbers[{key}] missing source")
                continue
            sp = ROOT / str(src)
            if not sp.exists():
                miss(f"paper_numbers[{key}] source missing: {src}")
        # scalar entries without source: ignore if nested under known structure


def check_tex() -> None:
    tex = ROOT / "paper" / "main.tex"
    if not tex.exists():
        miss("paper/main.tex")
        return
    text = tex.read_text(encoding="utf-8")
    for bad in ("TODO", "XXX", r"\lipsum", "PLACEHOLDER", "TBD", "[cite]"):
        if bad in text:
            miss(f"paper/main.tex contains placeholder {bad!r}")
    for m in re.finditer(r"\\input\{([^}]+)\}", text):
        rel = m.group(1)
        if not rel.endswith(".tex"):
            rel = rel + ".tex"
        p = (ROOT / "paper" / rel).resolve() if not rel.startswith("/") else Path(rel)
        if not (ROOT / "paper" / rel).exists() and not (ROOT / rel).exists():
            # also try relative to paper/
            cand = ROOT / "paper" / rel
            if not cand.exists():
                miss(f"\\input{{{m.group(1)}}} missing")
    for m in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", text):
        rel = m.group(1)
        for cand in (ROOT / "paper" / rel, ROOT / rel, ROOT / "paper" / "figures" / Path(rel).name):
            if cand.exists():
                break
        else:
            miss(f"figure missing: {rel}")
    pdf = ROOT / "paper" / "main.pdf"
    md = ROOT / "paper" / "main.md"
    decisions = ROOT / "DECISIONS.md"
    if pdf.exists() and pdf.stat().st_mtime >= tex.stat().st_mtime - 1:
        pass
    elif md.exists() and decisions.exists() and "compil" in decisions.read_text(encoding="utf-8").lower():
        pass
    else:
        miss("paper/main.pdf missing/stale and no main.md+DECISIONS compile note")


def check_bib() -> None:
    tex = ROOT / "paper" / "main.tex"
    bib = ROOT / "paper" / "refs.bib"
    if not bib.exists():
        miss("paper/refs.bib")
        return
    if not tex.exists():
        return
    text = tex.read_text(encoding="utf-8")
    bib_text = bib.read_text(encoding="utf-8")
    keys_in_bib = set(re.findall(r"@\w+\{([^,\s]+)", bib_text))
    cites = set()
    for m in re.finditer(r"\\cite[a-zA-Z]*\{([^}]+)\}", text):
        for k in m.group(1).split(","):
            k = k.strip()
            if k:
                cites.add(k)
    for k in sorted(cites):
        if k not in keys_in_bib:
            miss(f"\\cite{{{k}}} not in refs.bib")


def check_docs() -> None:
    for rel in ("paper/REVIEW_SELF.md", "FINAL_AUDIT_2.md", "SUMMARY_FOR_HUMAN.md"):
        p = ROOT / rel
        if not p.exists() or p.stat().st_size < 32:
            miss(f"{rel} missing/empty")
    audit = ROOT / "FINAL_AUDIT_2.md"
    if audit.exists():
        t = audit.read_text(encoding="utf-8")
        if "untraced" in t.lower():
            # require explicit 0 untraced
            if not re.search(r"0\s+untraced|untraced[:\s]+0|untraced numbers:\s*0", t, re.I):
                # also accept "Untraced: none"
                if not re.search(r"untraced[:\s]+none|no untraced", t, re.I):
                    miss("FINAL_AUDIT_2.md does not report 0 untraced numbers")


def check_git() -> None:
    st = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    dirty = []
    for line in (st.stdout or "").splitlines():
        path = line[3:].strip()
        if path.startswith("data/") or path.startswith("logs/") or path.startswith(".venv/"):
            continue
        if path.endswith(".pyc") or "__pycache__" in path:
            continue
        dirty.append(line)
    if dirty:
        miss(f"git dirty: {len(dirty)} paths (e.g. {dirty[0]})")
    # branch push
    br = subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    branch = (br.stdout or "").strip()
    if branch != "paper-extension":
        miss(f"branch is {branch!r}, want paper-extension")
    local = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=str(ROOT), capture_output=True, text=True
    ).stdout.strip()
    remote = subprocess.run(
        ["git", "rev-parse", "@{u}"], cwd=str(ROOT), capture_output=True, text=True
    )
    if remote.returncode != 0:
        decisions = (ROOT / "DECISIONS.md").read_text(encoding="utf-8") if (ROOT / "DECISIONS.md").exists() else ""
        if "push" not in decisions.lower() and "remote" not in decisions.lower():
            miss("no upstream tracking; DECISIONS.md lacks push failure note")
    else:
        rem = remote.stdout.strip()
        if local != rem:
            # check decisions for push impossible
            decisions = (ROOT / "DECISIONS.md").read_text(encoding="utf-8") if (ROOT / "DECISIONS.md").exists() else ""
            if "push" not in decisions.lower() or "impossible" not in decisions.lower():
                # also accept "push failed"
                if "push fail" not in decisions.lower() and "could not push" not in decisions.lower():
                    miss(f"local HEAD != remote ({local[:8]} vs {rem[:8]})")


def check_procs_status() -> None:
    pat = r"p1_|p0b_|p2_|p4_|p5_|p6_|run_queue|guard\.py|supervisor\.sh|keepalive|overnight|chain_after|stuckwatch"
    p = subprocess.run(["pgrep", "-lf", pat], capture_output=True, text=True)
    leftover = (p.stdout or "").strip()
    if leftover:
        # allow this check_done itself if matched — filter python check_done
        lines = [ln for ln in leftover.splitlines() if "check_done" not in ln and "pgrep" not in ln]
        if lines:
            miss(f"project processes still running: {lines[0][:120]}")
    status = ROOT / "STATUS.md"
    if not status.exists():
        miss("STATUS.md")
        return
    if "RUN COMPLETE" not in status.read_text(encoding="utf-8"):
        miss("STATUS.md missing 'RUN COMPLETE'")


def main() -> int:
    check_queue()
    check_paper_numbers()
    check_tex()
    check_bib()
    check_docs()
    check_git()
    check_procs_status()
    if MISSING:
        print(f"\ncheck_done: FAIL ({len(MISSING)} missing)")
        return 1
    print("check_done: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
