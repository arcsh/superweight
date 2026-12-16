#!/usr/bin/env python3
"""Always-run paper assets: tables, figures stubs, paper_numbers.json, compile."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.model_io import save_json

RES = ROOT / "results"
PAPER = ROOT / "paper"
FIG = PAPER / "figures"
TAB = PAPER / "tables"


def _git() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def load(name: str):
    p = RES / name
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def main() -> int:
    # framing from pre-registered rules
    framing = ROOT / "scripts" / "decide_framing.py"
    if framing.exists():
        subprocess.run([sys.executable, str(framing)], cwd=str(ROOT), check=False)

    # tables
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_paper_tables.py")], cwd=str(ROOT), check=False)

    FIG.mkdir(parents=True, exist_ok=True)
    # minimal placeholder figure if missing (PDF via text note); real figs optional
    for name in ("p1_corr", "p1_pareto", "p0b_bars"):
        pdf = FIG / f"{name}.pdf"
        if not pdf.exists():
            # tiny valid-ish empty file marker; tectonic may still work without
            (FIG / f"{name}.txt").write_text(f"figure {name} pending\n", encoding="utf-8")

    numbers = {"generated_at": datetime.now(timezone.utc).isoformat(), "git_commit": _git(), "numbers": {}}

    def add(key, value, source):
        numbers["numbers"][key] = {"value": value, "source": source}

    p0a = load("p0a_multidomain_eval.json")
    if p0a:
        add("p0a_exists", True, "results/p0a_multidomain_eval.json")
    p1c = load("p1_fake_vs_genuine_corr.json")
    if p1c:
        add("p1_tag", p1c.get("tag"), "results/p1_fake_vs_genuine_corr.json")
        per = p1c.get("per_bit") or {}
        for b, row in per.items():
            if isinstance(row, dict) and "spearman" in row:
                add(f"p1_spearman_b{b}", row.get("spearman"), "results/p1_fake_vs_genuine_corr.json")
    p1e = load("p1_eval.json")
    if p1e:
        add("p1_eval_domains", list((p1e.get("domains") or {}).keys()), "results/p1_eval.json")
    gate = load("p0b_gate.json") or ((load("p0b_eval.json") or {}).get("gate"))
    if gate:
        src = "results/p0b_gate.json" if (RES / "p0b_gate.json").exists() else "results/p0b_eval.json"
        framing = gate.get("framing") if isinstance(gate, dict) else None
        if isinstance(gate, dict) and "gate" in gate:
            framing = (gate.get("gate") or {}).get("framing")
            add("ours_wins_matched", (gate.get("gate") or {}).get("ours_wins_matched"), src)
        add("framing", framing, src)
    # row counts
    sens = RES / "p1_sensitivity_p1_c4_8x512.jsonl"
    if sens.exists():
        n = sum(1 for ln in sens.open() if ln.strip())
        add("p1_sweep_rows", n, "results/p1_sensitivity_p1_c4_8x512.jsonl")

    # Headline PPLs / gaps used in prose
    if p1e:
        for dom, models in (p1e.get("domains") or {}).items():
            if not isinstance(models, dict):
                continue
            for mid in ("genuine_b4.5", "fake_b4.5", "uniform_int4", "genuine_b4.0"):
                row = models.get(mid)
                if isinstance(row, dict) and "ppl" in row:
                    add(f"p1_{dom}_{mid}_ppl", row["ppl"], "results/p1_eval.json")
    p2 = load("p2_relin.json")
    if p2:
        add("p2_additivity_gap", p2.get("additivity_gap"), "results/p2_relin.json")
        add("p2_predicted_sum_kl", p2.get("predicted_sum_kl"), "results/p2_relin.json")
        jt = p2.get("joint") or {}
        if isinstance(jt, dict):
            add("p2_joint_kl", jt.get("joint_kl"), "results/p2_relin.json")
    p6 = load("p6_superweight.json")
    if p6:
        add("p6_sw_module", p6.get("sw_module"), "results/p6_superweight.json")
    p4 = load("p4_qwen3-4b.json") or load("p4_scale.json")
    if p4:
        add("p4_tag", p4.get("tag") or "qwen3-4b", "results/p4_qwen3-4b.json" if (RES / "p4_qwen3-4b.json").exists() else "results/p4_scale.json")
    p5 = load("p5_downstream.json")
    if p5:
        add("p5_has_results", bool(p5.get("results")), "results/p5_downstream.json")

    save_json(RES / "paper_numbers.json", numbers)

    # compile
    tex = PAPER / "main.tex"
    pdf = PAPER / "main.pdf"
    compile_ok = False
    compile_err = ""
    if tex.exists():
        # prefer tectonic, else pdflatex
        for cmd in (
            ["tectonic", "-X", "compile", str(tex)],
            ["pdflatex", "-interaction=nonstopmode", "-output-directory", str(PAPER), str(tex)],
        ):
            try:
                p = subprocess.run(cmd, cwd=str(PAPER), capture_output=True, text=True, timeout=180)
                if p.returncode == 0 and pdf.exists():
                    compile_ok = True
                    break
                compile_err = (p.stderr or p.stdout or "")[-500:]
            except FileNotFoundError:
                compile_err = f"missing {cmd[0]}"
            except Exception as e:
                compile_err = repr(e)
    if not compile_ok:
        md = PAPER / "main.md"
        md.write_text(
            "# Paper markdown fallback\n\n"
            f"PDF compile failed: {compile_err}\n\n"
            "See main.tex + tables/.\n",
            encoding="utf-8",
        )
        dec = ROOT / "DECISIONS.md"
        note = f"\n- paper compile failed ({datetime.now(timezone.utc).isoformat()}): {compile_err[:200]}\n"
        dec.write_text(dec.read_text(encoding="utf-8") + note, encoding="utf-8")
        print("paper compile failed; wrote main.md", flush=True)
    else:
        print("paper PDF ok", flush=True)

    print("paper_assets done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
