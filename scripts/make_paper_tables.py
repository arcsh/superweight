#!/usr/bin/env python3
"""Emit paper/tables/*.tex from results/*.json — no hand-typed numbers."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "paper" / "tables"
OUT.mkdir(parents=True, exist_ok=True)


def load(name: str):
    p = RES / name
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def fmt(x, nd=3):
    if x is None:
        return "n/a"
    if isinstance(x, str):
        return x
    return f"{float(x):.{nd}f}"


def write(name: str, body: str) -> None:
    (OUT / name).write_text(body.strip() + "\n", encoding="utf-8")
    print("wrote", name)


def table_p0a():
    d = load("p0a_multidomain_eval.json")
    if not d:
        write("p0a_multidomain.tex", "% missing p0a_multidomain_eval.json")
        return
    # flexible key walk
    lines = [
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"Domain & Uniform INT4 & Knapsack C4@4.5 & $\Delta$PPL [95\% CI] \\",
        r"\midrule",
    ]
    domains = d.get("domains") or d.get("results") or d
    if isinstance(domains, dict):
        for dom, row in domains.items():
            if not isinstance(row, dict):
                continue
            u = row.get("uniform_int4") or row.get("u4") or {}
            k = row.get("knapsack_c4") or row.get("kn_c4") or {}
            boot = row.get("boot") or row.get("bootstrap") or row.get("delta") or {}
            if isinstance(u, dict):
                up = u.get("ppl")
            else:
                up = u
            if isinstance(k, dict):
                kp = k.get("ppl")
            else:
                kp = k
            ci = boot.get("ci95") if isinstance(boot, dict) else None
            delta = boot.get("delta_ppl") if isinstance(boot, dict) else None
            ci_s = f"[{fmt(ci[0])}, {fmt(ci[1])}]" if isinstance(ci, list) and len(ci) == 2 else "---"
            lines.append(
                f"{dom.replace('_', ' ')} & {fmt(up)} & {fmt(kp)} & {fmt(delta)} {ci_s} \\\\"
            )
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("p0a_multidomain.tex", "\n".join(lines))


def table_p0b_gate():
    d = load("p0b_eval.json")
    if not d:
        write("p0b_gate.tex", "% missing p0b_eval.json")
        write("p0b_comparisons.tex", "% missing p0b_eval.json — comparisons pending")
        return
    gate = d.get("gate") or {}
    lines = [
        r"\begin{tabular}{ll}",
        r"\toprule",
        r"Field & Value \\",
        r"\midrule",
        f"Ours wins matched & {gate.get('ours_wins_matched')} \\\\",
        f"Framing & {str(gate.get('framing', '---')).replace('_', ' ')} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    write("p0b_gate.tex", "\n".join(lines))
    # comparisons
    comps = d.get("comparisons_baseline_minus_ours") or {}
    rows = [
        r"\begin{tabular}{llccc}",
        r"\toprule",
        r"Domain & Baseline & $\Delta$PPL & 95\% CI & win frac \\",
        r"\midrule",
    ]
    for dom, mids in comps.items():
        for mid, boot in mids.items():
            ci = boot.get("ci95") or [None, None]
            rows.append(
                f"{dom.replace('_', r'\_')} & {mid.replace('_',' ')} & {fmt(boot.get('delta_ppl'))} & "
                f"[{fmt(ci[0])}, {fmt(ci[1])}] & {fmt(boot.get('win_frac'))} \\\\"
            )
    if len(rows) == 4:  # header only
        rows.append(r"\multicolumn{5}{l}{pending — no comparisons yet} \\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    write("p0b_comparisons.tex", "\n".join(rows))


def table_p1_corr():
    d = load("p1_fake_vs_genuine_corr.json")
    if not d or d.get("smoke"):
        write("p1_corr.tex", "% waiting for full p1 analyze")
        return
    lines = [
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Bits & Spearman & Kendall & Flip rate & Mean $|\Delta$rank$|$ \\",
        r"\midrule",
    ]
    for bits, row in sorted((d.get("per_bit") or {}).items(), key=lambda x: int(x[0])):
        lines.append(
            f"{bits} & {fmt(row.get('spearman'))} & {fmt(row.get('kendall'))} & "
            f"{fmt(row.get('flip_rate'))} & {fmt(row.get('mean_abs_delta_rank'))} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("p1_corr.tex", "\n".join(lines))


def table_p1_eval():
    d = load("p1_eval.json")
    if not d:
        write("p1_eval.tex", "% missing p1_eval.json")
        return
    lines = [
        r"\begin{tabular}{llcc}",
        r"\toprule",
        r"Domain & Model & PPL & vs INT4 $\Delta$ \\",
        r"\midrule",
    ]
    for dom, models in (d.get("domains") or {}).items():
        for mid, row in models.items():
            if not isinstance(row, dict) or "ppl" not in row:
                continue
            boot = models.get(f"boot_u4_minus_{mid}") or {}
            lines.append(
                f"{dom.replace('_', r'\_')} & {mid.replace('_','@')} & {fmt(row.get('ppl'))} & "
                f"{fmt(boot.get('delta_ppl') if isinstance(boot, dict) else None)} \\\\"
            )
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("p1_eval.tex", "\n".join(lines))


def table_p4():
    d = load("p4_scale.json")
    if not d:
        write("p4_scale.tex", "% missing p4_scale.json")
        return
    lines = [
        r"\begin{tabular}{llcc}",
        r"\toprule",
        r"Model & SW coords & Kn@4.5 Wiki & U4 Wiki \\",
        r"\midrule",
    ]
    for tag, row in (d.get("models") or {}).items():
        if not isinstance(row, dict) or row.get("error"):
            lines.append(f"{tag} & err & --- & --- \\\\")
            continue
        sw = row.get("sw")
        ev = row.get("eval") or {}
        kn = (ev.get("knapsack") or {}).get("wikitext2_test") or (ev.get("knapsack") or {})
        u4 = (ev.get("uniform_int4") or {}).get("wikitext2_test") or (ev.get("uniform_int4") or {})
        if isinstance(kn, dict):
            kn = next(iter(kn.values()), None) if kn else None
        if isinstance(u4, dict):
            u4 = next(iter(u4.values()), None) if u4 else None
        lines.append(f"{tag} & {sw} & {fmt(kn)} & {fmt(u4)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("p4_scale.tex", "\n".join(lines))


def table_p5():
    d = load("p5_downstream.json")
    if not d:
        write("p5_downstream.tex", "% missing p5_downstream.json")
        return
    results = d.get("results") or {}
    lines = [
        r"\begin{tabular}{llc}",
        r"\toprule",
        r"Model & Task & Status \\",
        r"\midrule",
    ]
    any_ok = False
    for model, tasks in results.items():
        if not isinstance(tasks, dict):
            continue
        for task, row in tasks.items():
            if not isinstance(row, dict):
                continue
            rc = row.get("rc")
            acc = row.get("acc") or row.get("accuracy") or row.get("score")
            if acc is not None:
                any_ok = True
                lines.append(
                    f"{str(model).replace('_', r'\_')} & {str(task).replace('_', r'\_')} & {fmt(acc)} \\\\"
                )
            else:
                err = "fail"
                tail = str(row.get("tail") or "")
                if "lm_eval" in tail:
                    err = "missing lm\\_eval"
                elif rc is not None:
                    err = f"rc={rc}"
                lines.append(
                    f"{str(model).replace('_', r'\_')} & {str(task).replace('_', r'\_')} & {err} \\\\"
                )
    if not results:
        lines.append(r"--- & --- & no results \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    if not any_ok:
        lines.append(r"% P5 produced no scores; dependency failure (see DECISIONS).")
    write("p5_downstream.tex", "\n".join(lines))


def table_p6():
    d = load("p6_superweight.json")
    if not d:
        write("p6_sw.tex", "% missing p6_superweight.json")
        return
    sw = str(d.get("sw_module") or "").replace("_", r"\_")
    coords = str(d.get("sw_coords")).replace("_", r"\_")
    lines = [
        r"\begin{tabular}{ll}",
        r"\toprule",
        r"Field & Value \\",
        r"\midrule",
        f"SW module & \\texttt{{{sw}}} \\\\",
        f"SW coords & {coords} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    write("p6_sw.tex", "\n".join(lines))


def emit_numbers_tex():
    """Write paper/numbers.tex macros from results (never hand-typed in prose)."""
    pn = load("paper_numbers.json") or {}
    nums = pn.get("numbers") if isinstance(pn.get("numbers"), dict) else pn
    e2 = load("e2_reliability.json") or {}
    e3 = load("e3_pareto.json") or {}
    e9 = load("e9_relin.json") or {}
    p1c = load("p1_fake_vs_genuine_corr.json") or {}
    macros = {
        "SpearmanBitThree": None,
        "SpearmanBitFour": None,
        "SpearmanBitFive": None,
        "SpearmanBitSix": None,
        "SpearmanBitEight": None,
        "DeltaPPLOursVsUFour": None,
        "DeltaPPLOursVsUFourCILo": None,
        "DeltaPPLOursVsUFourCIHi": None,
        "AdditivityGap": None,
        "CodeWinFrac": None,
    }
    per = (p1c.get("per_bit") or {})
    bit_map = {
        "3": "SpearmanBitThree",
        "4": "SpearmanBitFour",
        "5": "SpearmanBitFive",
        "6": "SpearmanBitSix",
        "8": "SpearmanBitEight",
    }
    for b, key in bit_map.items():
        row = per.get(b) or per.get(int(b)) or {}
        if isinstance(row, dict) and row.get("spearman") is not None:
            macros[key] = float(row["spearman"])
    for b, key in bit_map.items():
        row = ((e2.get("per_bit") or {}).get(b) or (e2.get("per_bit") or {}).get(int(b)) or {})
        if isinstance(row, dict) and row.get("disattenuated") is not None:
            macros[key] = float(row["disattenuated"])
    for p in e3.get("matched_pairs") or []:
        label = str(p.get("method_b") or p.get("b") or p.get("pair") or "").lower()
        if "u4" in label or "uniform" in label or p.get("vs_uniform4"):
            if p.get("delta_ppl") is not None:
                macros["DeltaPPLOursVsUFour"] = float(p["delta_ppl"])
                macros["DeltaPPLOursVsUFourCILo"] = p.get("ci_lo")
                macros["DeltaPPLOursVsUFourCIHi"] = p.get("ci_hi")
                break
    gap = e9.get("additivity_gap")
    if gap is None:
        p2 = load("p2_relin.json") or {}
        gap = p2.get("additivity_gap")
    if gap is not None:
        macros["AdditivityGap"] = float(gap)
    if isinstance(nums, dict):
        for k, v in nums.items():
            if isinstance(v, dict) and "value" in v and k in macros and macros[k] is None:
                try:
                    macros[k] = float(v["value"])
                except Exception:
                    pass
    lines = ["% Auto-generated by make_paper_tables.py — do not edit"]
    for k, v in macros.items():
        if v is None or (isinstance(v, float) and v != v):
            lines.append(f"\\newcommand{{\\{k}}}{{n/a}}")
        else:
            lines.append(f"\\newcommand{{\\{k}}}{{{float(v):.3g}}}")
    (ROOT / "paper" / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote numbers.tex")


def table_e3_matched():
    d = load("e3_pareto.json")
    lines = [
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"Pair & Domain & MB$_a$ & MB$_b$ & bpw & $\Delta$PPL [CI] \\",
        r"\midrule",
    ]
    if not d:
        lines.append(r"n/a & n/a & n/a & n/a & n/a & n/a \\")
    else:
        pairs = d.get("matched_pairs") or []
        for p in pairs[:40]:
            name = str(p.get("pair") or p.get("name") or f"{p.get('a')}/{p.get('b')}").replace("_", r"\_")
            dom = str(p.get("domain") or "").replace("_", r"\_")
            ci = f"[{fmt(p.get('ci_lo'))}, {fmt(p.get('ci_hi'))}]"
            lines.append(
                f"{name} & {dom} & {fmt(p.get('mb_a'),1)} & {fmt(p.get('mb_b'),1)} & "
                f"{fmt(p.get('bpw'))} & {fmt(p.get('delta_ppl'))} {ci} \\\\"
            )
        if not pairs:
            for pt in (d.get("points") or [])[:30]:
                lines.append(
                    f"{str(pt.get('method','')).replace('_',r'\_')} & "
                    f"{str(pt.get('domain','')).replace('_',r'\_')} & "
                    f"{fmt(pt.get('mb'),1)} & n/a & {fmt(pt.get('bpw'))} & "
                    f"{fmt(pt.get('ppl_wikitext') or pt.get('ppl'))} \\\\"
                )
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("e3_matched.tex", "\n".join(lines))


def table_reliability():
    d = load("e2_reliability.json")
    lines = [
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Bits & Rel.\ fake & Rel.\ genuine & Raw $\rho$ & Disatt.\ $\rho$ \\",
        r"\midrule",
    ]
    if not d:
        lines.append(r"n/a & n/a & n/a & n/a & n/a \\")
    else:
        items = sorted(
            (d.get("per_bit") or {}).items(),
            key=lambda x: int(x[0]) if str(x[0]).isdigit() else 0,
        )
        for b, row in items:
            if not isinstance(row, dict):
                continue
            lines.append(
                f"{b} & {fmt(row.get('reliability_fake'))} & {fmt(row.get('reliability_genuine'))} & "
                f"{fmt(row.get('raw_spearman'))} & {fmt(row.get('disattenuated'))} \\\\"
            )
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("reliability.tex", "\n".join(lines))


def table_llamacpp():
    d = load("e5_llamacpp.json")
    lines = [
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Config & MB & bpw & PPL & vs f16 \\",
        r"\midrule",
    ]
    if not d:
        lines.append(r"n/a & n/a & n/a & n/a & n/a \\")
    else:
        for row in d.get("rows") or []:
            lines.append(
                f"{str(row.get('name') or row.get('config','')).replace('_',r'\_')} & "
                f"{fmt(row.get('mb'),1)} & {fmt(row.get('bpw'))} & {fmt(row.get('ppl'))} & "
                f"{fmt(row.get('delta_vs_f16') or row.get('degradation'))} \\\\"
            )
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("llamacpp.tex", "\n".join(lines))


def main(light: bool = False):
    table_p1_corr()
    table_reliability()
    table_e3_matched()
    table_llamacpp()
    if not light:
        table_p0a()
        table_p0b_gate()
        table_p1_eval()
        table_p4()
        table_p5()
        table_p6()
    emit_numbers_tex()
    print("done")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--light", action="store_true")
    args = ap.parse_args()
    main(light=args.light)
