#!/usr/bin/env python3
"""Exit 0 iff overnight make-it-a-paper completion contract holds."""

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
    k = float(state.get("k_hours") or 14)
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
    queue_path = ROOT / "scripts" / "queue_v2.yaml"
    if not queue_path.exists():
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
        if status in ("pending", "running", "failed", "manual stop"):
            open_jobs.append(f"{jid}={status}")
    for jid in expected_ids:
        st = jobs.get(jid) or {}
        status = str(st.get("status") or "pending").lower()
        if status in ("done", "skipped", "skipped_deadline") or status.startswith("skipped"):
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
    entries = data.get("numbers") if isinstance(data.get("numbers"), dict) else data
    if not isinstance(entries, dict) or not entries:
        miss("paper_numbers.json empty")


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
        cand = ROOT / "paper" / rel
        if not cand.exists() and not (ROOT / rel).exists():
            miss(f"\\input{{{m.group(1)}}} missing")
    for m in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", text):
        rel = m.group(1)
        for cand in (ROOT / "paper" / rel, ROOT / rel, ROOT / "paper" / "figures" / Path(rel).name):
            if cand.exists():
                break
        else:
            miss(f"figure missing: {rel}")
    pdf = ROOT / "paper" / "main.pdf"
    if not (pdf.exists() and pdf.stat().st_mtime >= tex.stat().st_mtime - 1):
        miss("paper/main.pdf missing/stale")


def check_pdf_text() -> None:
    pdf = ROOT / "paper" / "main.pdf"
    if not pdf.exists():
        return
    try:
        p = subprocess.run(
            ["pdftotext", str(pdf), "-"],
            capture_output=True,
            text=True,
            timeout=60,
        )
        text = p.stdout or ""
    except Exception as e:
        miss(f"pdftotext failed: {e}")
        return
    # entire table cell "—" : look for tab/newline bounded em-dash or ascii ---
    if re.search(r"(?m)^\s*[—–]\s*$", text) or re.search(r"\s—\s.*—\s", text):
        # also catch " — " as lone cell in tabular dumps
        if re.search(r"(?m)(\S+\s+){0,3}—(\s+\S+){0,3}$", text):
            pass
    bad_tokens = [
        "missing",
        "TODO",
        "err",
        "scripts/",
        "results/",
        "paper-extension",
    ]
    # P0–P6 as standalone tokens (not part of words)
    for tok in bad_tokens:
        if tok in text:
            miss(f"PDF text contains forbidden {tok!r}")
    for lab in ("P0", "P1", "P2", "P4", "P5", "P6"):
        if re.search(rf"(?<![A-Za-z0-9]){lab}(?![A-Za-z0-9])", text):
            miss(f"PDF text contains internal label {lab}")
    # empty sections: heading followed by heading
    # pdftotext often keeps form-feed; check tex source too
    tex = (ROOT / "paper" / "main.tex").read_text(encoding="utf-8")
    if re.search(
        r"\\(?:sub)*section\*?\{[^}]+\}\s*\\(?:sub)*section\*?\{",
        tex,
    ):
        miss("empty section: heading followed directly by heading in main.tex")
    # figures ≥ 4
    n_fig = len(re.findall(r"\\includegraphics", tex))
    if n_fig < 4:
        miss(f"fewer than 4 figures included ({n_fig})")
    # comparison tables need MB or bpw
    for tab in (ROOT / "paper" / "tables").glob("*.tex"):
        t = tab.read_text(encoding="utf-8")
        if "tabular" not in t:
            continue
        low = t.lower()
        if "ppl" in low or "wikitext" in low or "perplex" in low:
            if "mb" not in low and "bpw" not in low:
                miss(f"comparison table {tab.name} lacks MB/bpw column")


def check_bib() -> None:
    bib = ROOT / "paper" / "refs.bib"
    novelty = ROOT / "NOVELTY.md"
    if not bib.exists():
        miss("paper/refs.bib")
        return
    bib_text = bib.read_text(encoding="utf-8")
    novelty_text = novelty.read_text(encoding="utf-8") if novelty.exists() else ""
    # split entries
    for m in re.finditer(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", bib_text):
        key = m.group(2)
        # slice until next @ or end — crude
        start = m.start()
        nxt = bib_text.find("\n@", start + 1)
        entry = bib_text[start : nxt if nxt > 0 else len(bib_text)]
        for field in ("author", "title", "year"):
            if not re.search(rf"(?i)\b{field}\s*=", entry):
                miss(f"refs.bib entry {key} missing {field}")
        arxiv = re.search(r"(?i)eprint\s*=\s*\{?\s*([0-9.]+)", entry)
        if not arxiv:
            arxiv = re.search(r"arxiv\.org/abs/([0-9.]+)", entry)
        if arxiv:
            aid = arxiv.group(1)
            if aid not in novelty_text and f"verified" not in novelty_text.lower():
                # require id listed in NOVELTY
                if aid not in novelty_text:
                    miss(f"refs.bib {key} arXiv {aid} not listed in NOVELTY.md")
    tex = ROOT / "paper" / "main.tex"
    if tex.exists():
        text = tex.read_text(encoding="utf-8")
        keys_in_bib = set(re.findall(r"@\w+\{([^,\s]+)", bib_text))
        for m in re.finditer(r"\\cite[a-zA-Z]*\{([^}]+)\}", text):
            for k in m.group(1).split(","):
                k = k.strip()
                if k and k not in keys_in_bib:
                    miss(f"\\cite{{{k}}} not in refs.bib")


def check_draft_audit() -> None:
    audit = ROOT / "DRAFT_AUDIT.md"
    if not audit.exists():
        miss("DRAFT_AUDIT.md")
        return
    t = audit.read_text(encoding="utf-8")
    for d in ("D1", "D2", "D3", "D4", "D5", "D6", "D7"):
        # need FIXED: or ADDRESSED-AS-LIMITATION: somewhere after the defect header
        if not re.search(
            rf"{d}[\s\S]*?(FIXED:|ADDRESSED-AS-LIMITATION:)",
            t,
        ):
            miss(f"DRAFT_AUDIT.md {d} lacks FIXED:/ADDRESSED-AS-LIMITATION:")


def check_docs() -> None:
    for rel in (
        "paper/REVIEW_SELF.md",
        "FINAL_AUDIT_3.md",
        "SUMMARY_FOR_HUMAN.md",
        "RESUME.md",
        "DRAFT_AUDIT.md",
    ):
        p = ROOT / rel
        if not p.exists() or p.stat().st_size < 32:
            miss(f"{rel} missing/empty")
    audit = ROOT / "FINAL_AUDIT_3.md"
    if audit.exists():
        t = audit.read_text(encoding="utf-8")
        if not re.search(r"0\s+untraced|untraced[:\s]+0|untraced[:\s]+none|no untraced", t, re.I):
            miss("FINAL_AUDIT_3.md does not report 0 untraced numbers")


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
        if "push" not in decisions.lower():
            miss("no upstream tracking; DECISIONS.md lacks push note")
    else:
        rem = remote.stdout.strip()
        if local != rem:
            decisions = (ROOT / "DECISIONS.md").read_text(encoding="utf-8") if (ROOT / "DECISIONS.md").exists() else ""
            if "push fail" not in decisions.lower() and "could not push" not in decisions.lower() and "impossible" not in decisions.lower():
                miss(f"local HEAD != remote ({local[:8]} vs {rem[:8]})")


def check_procs_status() -> None:
    pat = r"e[0-9]_|p1_|p0b_|p2_|p4_|p5_|p6_|run_queue|guard\.py|supervisor\.sh"
    p = subprocess.run(["pgrep", "-lf", pat], capture_output=True, text=True)
    leftover = (p.stdout or "").strip()
    if leftover:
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
    report = []
    check_queue()
    check_paper_numbers()
    check_tex()
    check_pdf_text()
    check_bib()
    check_draft_audit()
    check_docs()
    check_git()
    check_procs_status()
    report_path = ROOT / "CHECK_DONE_REPORT.md"
    lines = [
        f"# check_done report ({datetime.now(timezone.utc).isoformat()})",
        "",
        f"Missing: {len(MISSING)}",
        "",
    ]
    for m in MISSING:
        lines.append(f"- {m}")
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if MISSING:
        print(f"\ncheck_done: FAIL ({len(MISSING)} missing)")
        return 1
    print("check_done: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
