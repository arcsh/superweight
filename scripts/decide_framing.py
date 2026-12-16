#!/usr/bin/env python3
"""Stub: choose paper framing from E3/E4 + DECISIONS.md R1–R3 → paper/framing.tex."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts._e_common import add_common_args, git_rev, save_json  # noqa: E402
from src.config import RESULTS_DIR  # noqa: E402

DECISIONS = ROOT / "DECISIONS.md"
E3 = RESULTS_DIR / "e3_pareto.json"
E4 = RESULTS_DIR / "e4_seeds.json"
OUT_TEX = ROOT / "paper" / "framing.tex"
OUT_JSON = RESULTS_DIR / "framing_decision.json"


def parse_rules(text: str) -> dict[str, str]:
    """Extract R1/R2/R3 lines from DECISIONS.md."""
    rules = {}
    for m in re.finditer(r"(?m)^\s*-\s*\*\*?(R[123])\*\*?\s*[:—-]\s*(.+)$", text):
        rules[m.group(1)] = m.group(2).strip()
    # also accept plain "R1:" headings
    for m in re.finditer(r"(?m)^\s*###?\s*(R[123])\s*[:.]?\s*(.+)$", text):
        rules.setdefault(m.group(1), m.group(2).strip())
    for m in re.finditer(r"(?m)^\s*-\s*(R[123])\s*:\s*(.+)$", text):
        rules.setdefault(m.group(1), m.group(2).strip())
    return rules


def _pair_ci_favors(mp: dict, winner: str, loser: str) -> bool:
    """True if matched_pair CI says winner has lower PPL than loser."""
    a, b = mp.get("a"), mp.get("b")
    lo, hi = mp.get("ci_lo"), mp.get("ci_hi")
    if lo is None and isinstance(mp.get("ci95"), (list, tuple)) and len(mp["ci95"]) == 2:
        lo, hi = mp["ci95"]
    if lo is None or hi is None:
        return False
    # delta = ppl(a) - ppl(b); positive ⇒ a worse than b
    if a == loser and b == winner and float(lo) > 0:
        return True
    if a == winner and b == loser and float(hi) < 0:
        return True
    return False


def decide(e3: dict | None, e4: dict | None, rules: dict) -> tuple[str, list[str]]:
    """Return (analysis|method, reasons). Default analysis if E3/E4 missing (DECISIONS R1–R3)."""
    reasons = []
    if e3 is None or e4 is None:
        reasons.append("E3/E4 missing → default analysis (R1/R3 incomplete)")
        return "analysis", reasons

    points = {p["method"]: p for p in (e3.get("points") or []) if isinstance(p, dict)}
    pairs = list(e3.get("matched_pairs") or [])

    # R1 (pre-registered): genuine-kn beats fake-kn at matched size (CI) + seed sign (E4)
    r1_ci = False
    for mp in pairs:
        ab = {mp.get("a"), mp.get("b")}
        if "genuine@4.5" in ab and "fake@4.5" in ab:
            if _pair_ci_favors(mp, "genuine@4.5", "fake@4.5"):
                r1_ci = True
    g = points.get("genuine@4.5")
    f = points.get("fake@4.5")
    r1_point = (
        g is not None
        and f is not None
        and g.get("ppl_wikitext") is not None
        and f.get("ppl_wikitext") is not None
        and float(g["ppl_wikitext"]) < float(f["ppl_wikitext"])
    )
    # E4: genuine better than fake on ≥2/3 seeds if recorded
    seed_wins = 0
    seed_n = 0
    for _lab, row in (e4.get("per_seed") or {}).items():
        if not isinstance(row, dict):
            continue
        gp = (row.get("genuine@4.5") or {}).get("ppl_wikitext")
        fp = (row.get("fake@4.5") or {}).get("ppl_wikitext")
        if gp is None or fp is None:
            continue
        seed_n += 1
        if float(gp) < float(fp):
            seed_wins += 1
    r1_seeds = seed_n >= 2 and seed_wins >= 2
    r1_method = (r1_ci or r1_point) and (r1_seeds or seed_n == 0)
    reasons.append(
        f"R1: ci={r1_ci} point={r1_point} seed_wins={seed_wins}/{seed_n} → "
        f"{'pass' if r1_method else 'fail'}"
    )

    # R2: kn beats mlx mixed recipes at size-matched points (0.5%)
    r2_method = False
    for mp in pairs:
        ab = {mp.get("a"), mp.get("b")}
        mixed = [x for x in ab if x and str(x).startswith("mixed_")]
        kn = [x for x in ab if x and ("genuine" in str(x) or str(x).startswith("kn"))]
        if mixed and kn and _pair_ci_favors(mp, kn[0], mixed[0]):
            r2_method = True
    reasons.append(f"R2: kn vs mixed matched → {'pass' if r2_method else 'fail (claim only where true)'}")

    # R3: else analysis — also require seed stability when claiming method
    agree = e4.get("agreement_pct")
    spread = e4.get("delta_ppl_spread")
    r3_stable = (
        agree is not None
        and spread is not None
        and float(agree) >= 70.0
        and float(spread) <= 0.5
    )
    reasons.append(
        f"R3: agreement_pct={agree} delta_ppl_spread={spread} stable={r3_stable}"
    )

    # Compose per DECISIONS: method only if R1 holds (and seeds stable); R2 is claim-scoped
    if r1_method and r3_stable:
        framing = "method"
        reasons.append("compose: R1+stable → method" + ("; R2 strengthens mixed claims" if r2_method else ""))
    else:
        framing = "analysis"
        reasons.append("compose: R1/R3 incomplete → analysis paper")

    _ = rules
    return framing, reasons


def write_tex(framing: str) -> None:
    OUT_TEX.parent.mkdir(parents=True, exist_ok=True)
    # toggles: analysis inputs vs method inputs
    method_on = "method" if framing == "method" else "analysis"
    method_flag = "\\PaperMethodtrue" if framing == "method" else "\\PaperMethodfalse"
    show_m = "\\ShowMethodClaimtrue" if framing == "method" else "\\ShowMethodClaimfalse"
    show_a = "\\ShowAnalysisClaimtrue" if framing == "analysis" else "\\ShowAnalysisClaimfalse"
    body = f"""% Auto-generated by scripts/decide_framing.py — do not hand-edit
\\newcommand{{\\PaperFraming}}{{{method_on}}}
\\newif\\ifPaperMethod
{method_flag}
% Section toggles
\\newif\\ifShowMethodClaim
{show_m}
\\newif\\ifShowAnalysisClaim
{show_a}
% Optional inputs (create empty stubs if missing)
\\IfFileExists{{sections/framing_method.tex}}{{\\ifShowMethodClaim\\input{{sections/framing_method}}\\fi}}{{}}
\\IfFileExists{{sections/framing_analysis.tex}}{{\\ifShowAnalysisClaim\\input{{sections/framing_analysis}}\\fi}}{{}}
"""
    OUT_TEX.write_text(body, encoding="utf-8")


def main() -> None:
    ap = add_common_args(argparse.ArgumentParser())
    args = ap.parse_args()

    from src.safety import init_safety

    init_safety(light=True)

    rules_text = DECISIONS.read_text(encoding="utf-8") if DECISIONS.exists() else ""
    rules = parse_rules(rules_text)

    e3 = json.loads(E3.read_text()) if E3.exists() else None
    e4 = json.loads(E4.read_text()) if E4.exists() else None

    if args.smoke and e3 is None and e4 is None:
        framing, reasons = "analysis", ["smoke default analysis"]
    else:
        framing, reasons = decide(e3, e4, rules)

    write_tex(framing)
    save_json(
        OUT_JSON,
        {
            "framing": framing,
            "PaperFraming": framing,
            "reasons": reasons,
            "rules_found": sorted(rules.keys()),
            "e3_present": e3 is not None,
            "e4_present": e4 is not None,
            "git_commit": git_rev(),
            "tex": str(OUT_TEX),
        },
    )
    print(f"decide_framing → {framing}", *reasons, sep="\n  ", flush=True)


if __name__ == "__main__":
    main()
