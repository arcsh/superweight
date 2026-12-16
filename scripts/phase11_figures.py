#!/usr/bin/env python3
"""Phase 11: publication figures from phases 6–10 (+8)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import FIGURES_DIR, RESULTS_DIR

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Clean style
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 140,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
    }
)


def _load(name):
    p = RESULTS_DIR / name
    if not p.exists():
        return None
    return json.loads(p.read_text())


def fig_quality_size():
    """11: quality vs actual checkpoint size (cross-model)."""
    p6 = _load("phase6_benchmark.json") or {}
    p9 = _load("phase9_smollm2-360m.json") or {}
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    series = []
    if p6.get("methods"):
        for tag, color, marker in (
            ("uniform_int4", "#1f4e79", "o"),
            ("knapsack_4_5", "#c45c26", "s"),
            ("uniform_int3", "#5b5b5b", "^"),
        ):
            m = p6["methods"].get(tag, {})
            if "quality" in m:
                series.append(
                    (
                        "Qwen3-1.7B",
                        tag,
                        m["checkpoint_mb"],
                        m["quality"]["ppl"],
                        color,
                        marker,
                    )
                )
        if p6.get("baseline_fp16"):
            ax.axhline(
                p6["baseline_fp16"]["ppl"],
                color="#1f4e79",
                ls=":",
                lw=1,
                alpha=0.7,
                label="Qwen FP16",
            )
    if p9.get("methods") and p9.get("checkpoints"):
        for tag, color, marker in (
            ("uniform_int4", "#2a6f97", "o"),
            ("knapsack_4_5", "#e09f3e", "s"),
            ("uniform_int3", "#8d99ae", "^"),
        ):
            mb = p9["checkpoints"].get(tag, {}).get("mb")
            ppl = p9["methods"].get(tag, {}).get("ppl")
            if mb and ppl:
                series.append(("SmolLM2-360M", tag, mb, ppl, color, marker))
        if "fp16" in p9.get("methods", {}):
            ax.axhline(
                p9["methods"]["fp16"]["ppl"],
                color="#2a6f97",
                ls="--",
                lw=1,
                alpha=0.7,
                label="Smol FP16",
            )

    for model, tag, mb, ppl, color, marker in series:
        ax.scatter(
            mb,
            ppl,
            c=color,
            marker=marker,
            s=90,
            zorder=3,
            label=f"{model} {tag}",
        )
    ax.set_xlabel("Actual checkpoint size (MB)")
    ax.set_ylabel("WikiText-2 perplexity ↓")
    ax.set_title("Quality vs actual checkpoint size (genuine MLX)")
    ax.legend(fontsize=8, loc="upper right", frameon=False)
    fig.savefig(FIGURES_DIR / "11_quality_vs_size_cross_model.png")
    plt.close(fig)


def fig_ppl_bpw():
    p6 = _load("phase6_benchmark.json") or {}
    p7 = _load("phase7_genuine_summary.json") or {}
    ck = p7.get("checkpoints", {})
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    pts = []
    methods = p6.get("methods", {})
    for tag, label in (
        ("uniform_int3", "U3"),
        ("uniform_int4", "U4"),
        ("knapsack_4_5", "KN4.5"),
    ):
        if tag in methods and tag in ck:
            pts.append(
                (
                    ck[tag]["mlx_bpw"],
                    methods[tag]["quality"]["ppl"],
                    label,
                )
            )
    if pts:
        xs, ys, labs = zip(*pts)
        ax.plot(xs, ys, "-o", color="#1f4e79", ms=8)
        for x, y, lab in pts:
            ax.annotate(lab, (x, y), textcoords="offset points", xytext=(6, 4))
    if p6.get("baseline_fp16"):
        ax.axhline(p6["baseline_fp16"]["ppl"], color="gray", ls=":", label="FP16")
    ax.set_xlabel("Effective bits/weight (MLX)")
    ax.set_ylabel("Perplexity ↓")
    ax.set_title("PPL vs effective bpw (Qwen3-1.7B genuine)")
    ax.legend(frameon=False)
    fig.savefig(FIGURES_DIR / "12_ppl_vs_bpw.png")
    plt.close(fig)


def fig_random_dist():
    p10 = _load("phase10_baselines.json")
    if not p10:
        return
    rs = p10.get("random_summary", {})
    ppls = rs.get("ppls") or []
    kn = rs.get("knapsack_ppl")
    u4 = p10.get("methods", {}).get("uniform_int4", {}).get("ppl")
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    if ppls:
        ax.hist(ppls, bins=max(5, len(ppls)), color="#8d99ae", edgecolor="white", alpha=0.9)
    if kn is not None:
        ax.axvline(kn, color="#c45c26", lw=2, label=f"Knapsack {kn:.3f}")
    if u4 is not None:
        ax.axvline(u4, color="#1f4e79", lw=2, ls="--", label=f"Uniform INT4 {u4:.3f}")
    for tag, color in (
        ("magnitude_multiset", "#2a9d8f"),
        ("weight_err_multiset", "#264653"),
        ("kl3_rank_multiset", "#e9c46a"),
    ):
        p = p10.get("methods", {}).get(tag, {}).get("ppl")
        if p is not None:
            ax.axvline(p, color=color, lw=1.5, ls=":", label=f"{tag} {p:.3f}")
    ax.set_xlabel("Perplexity")
    ax.set_ylabel("Count")
    ax.set_title("Knapsack vs random bit-multiset reshuffles (matched size)")
    ax.legend(fontsize=8, frameon=False)
    fig.savefig(FIGURES_DIR / "13_knapsack_vs_random.png")
    plt.close(fig)


def fig_cross_model_delta():
    p8 = _load("phase8_stats.json") or {}
    p9b = _load("phase9b_smol_stats.json") or {}
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    rows = []
    if p8.get("comparisons", {}).get("u4_vs_knapsack_full"):
        c = p8["comparisons"]["u4_vs_knapsack_full"]["delta_ppl_boot"]
        rows.append(("Qwen3-1.7B\nN=64", c["mean"], c["ci95"]))
    if p9b.get("evals", {}).get("n64_L1024"):
        c = p9b["evals"]["n64_L1024"]["u4_vs_kn"]
        rows.append(("SmolLM2-360M\nN=64", c["delta_ppl"], c["ci95"]))
    if not rows:
        return
    xs = np.arange(len(rows))
    means = [r[1] for r in rows]
    yerr = np.array([[r[1] - r[2][0], r[2][1] - r[1]] for r in rows]).T
    ax.bar(xs, means, color=["#c45c26", "#e09f3e"], width=0.55, yerr=yerr, capsize=5)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels([r[0] for r in rows])
    ax.set_ylabel("ΔPPL (uniform INT4 − knapsack) ↑ better knapsack")
    ax.set_title("Cross-model knapsack advantage with 95% bootstrap CI")
    fig.savefig(FIGURES_DIR / "14_cross_model_delta_ci.png")
    plt.close(fig)


def fig_allocation():
    p3 = _load("phase3_knapsack.json")
    if not p3:
        return
    alloc = p3["budgets"]["4.5"]["alloc"]
    # layer → list of bits by module type
    layers = {}
    for name, bits in alloc.items():
        parts = name.split(".")
        try:
            li = int(parts[1])
        except Exception:
            continue
        layers.setdefault(li, []).append(int(bits))
    xs = sorted(layers)
    means = [float(np.mean(layers[i])) for i in xs]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.plot(xs, means, color="#1f4e79", lw=1.8)
    ax.axhline(4.0, color="gray", ls=":", lw=1)
    ax.set_xlabel("Layer index")
    ax.set_ylabel("Mean allocated bits")
    ax.set_title("Knapsack@4.5 layer-wise mean bit width (Qwen3-1.7B)")
    fig.savefig(FIGURES_DIR / "15_layer_allocation.png")
    plt.close(fig)


def fig_sens_vs_damage():
    """Sensitivity (cal KL) vs measured genuine? Use fake phase2 vs phase3 if needed.
    Plot weight_error_sq vs KL from sensitivity.jsonl at 3-bit."""
    path = RESULTS_DIR / "sensitivity.jsonl"
    if not path.exists():
        return
    xs, ys = [], []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("bits") != 3:
            continue
        if r.get("weight_error_sq") is None:
            continue
        xs.append(float(r["weight_error_sq"]))
        ys.append(float(r["kl"]))
    if len(xs) < 5:
        return
    fig, ax = plt.subplots(figsize=(6.2, 4.5))
    ax.scatter(xs, ys, s=18, alpha=0.55, c="#1f4e79")
    ax.set_xscale("log")
    ax.set_xlabel("Weight error² (3-bit RTN)")
    ax.set_ylabel("Cal KL after single-module quant")
    ax.set_title("Sensitivity vs weight-error proxy (Qwen3-1.7B)")
    fig.savefig(FIGURES_DIR / "16_sensitivity_vs_proxy.png")
    plt.close(fig)


def fig_bootstrap_ci_qwen():
    p8 = _load("phase8_stats.json")
    if not p8:
        return
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    labels, means, errs = [], [], []
    for key, lab in (
        ("u4_vs_knapsack_full", "N=64"),
        ("u4_vs_knapsack_n32", "subset32*"),
        ("u4_vs_knapsack_n16", "subset16*"),
        ("u4_vs_knapsack_odd", "odd"),
        ("u4_vs_knapsack_even", "even"),
    ):
        c = p8.get("comparisons", {}).get(key)
        if not c:
            continue
        b = c["delta_ppl_boot"]
        labels.append(lab)
        means.append(b["mean"])
        errs.append([b["mean"] - b["ci95"][0], b["ci95"][1] - b["mean"]])
    xs = np.arange(len(labels))
    yerr = np.array(errs).T
    ax.bar(xs, means, yerr=yerr, color="#c45c26", capsize=4, width=0.65)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_ylabel("ΔPPL (U4 − KN)")
    ax.set_title("Qwen3-1.7B bootstrap CIs (*subset ≠ independent N=32 draw)")
    fig.savefig(FIGURES_DIR / "17_qwen_bootstrap_ci.png")
    plt.close(fig)


def fig_mem_throughput():
    p6 = _load("phase6_benchmark.json")
    if not p6:
        return
    methods = ["uniform_int4", "knapsack_4_5", "uniform_int3"]
    labels = ["U4", "KN", "U3"]
    pref, dec, mem = [], [], []
    for m in methods:
        row = p6["methods"].get(m, {})
        pref.append(row.get("throughput", {}).get("prefill_tps", {}).get("median", np.nan))
        dec.append(row.get("throughput", {}).get("decode_tps", {}).get("median", np.nan))
        mem.append(row.get("throughput", {}).get("peak_memory_gb", {}).get("median", np.nan))
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6))
    xs = np.arange(len(labels))
    axes[0].bar(xs, pref, color="#1f4e79")
    axes[0].set_title("Prefill tok/s")
    axes[1].bar(xs, dec, color="#c45c26")
    axes[1].set_title("Decode tok/s")
    axes[2].bar(xs, mem, color="#2a9d8f")
    axes[2].set_title("Peak mem (GB)")
    for ax in axes:
        ax.set_xticks(xs)
        ax.set_xticklabels(labels)
    fig.suptitle("Qwen3-1.7B genuine MLX systems (phase6)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "18_mem_throughput.png")
    plt.close(fig)


def fig_baseline_table_bars():
    p10 = _load("phase10_baselines.json")
    if not p10 or not p10.get("methods"):
        return
    order = [
        "knapsack_4_5",
        "uniform_int4",
        "kl3_rank_multiset",
        "weight_err_multiset",
        "magnitude_multiset",
        "heuristic_down_first_last",
    ]
    # add random mean
    labels, vals, colors = [], [], []
    cmap = {
        "knapsack_4_5": "#c45c26",
        "uniform_int4": "#1f4e79",
    }
    for tag in order:
        m = p10["methods"].get(tag)
        if not m or "ppl" not in m:
            continue
        labels.append(tag.replace("_multiset", "").replace("_", "\n"))
        vals.append(m["ppl"])
        colors.append(cmap.get(tag, "#8d99ae"))
    rs = p10.get("random_summary", {})
    if rs.get("mean") is not None:
        labels.append("random\nmean")
        vals.append(rs["mean"])
        colors.append("#6c757d")
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    ax.bar(np.arange(len(vals)), vals, color=colors)
    ax.set_xticks(np.arange(len(vals)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Perplexity ↓")
    ax.set_title("Genuine MLX baselines at matched bit multiset (Qwen3-1.7B)")
    fig.savefig(FIGURES_DIR / "19_baseline_ppl_bars.png")
    plt.close(fig)


def main():
    fig_quality_size()
    fig_ppl_bpw()
    fig_random_dist()
    fig_cross_model_delta()
    fig_allocation()
    fig_sens_vs_damage()
    fig_bootstrap_ci_qwen()
    fig_mem_throughput()
    fig_baseline_table_bars()
    print("figures written to", FIGURES_DIR)
    for p in sorted(FIGURES_DIR.glob("1*.png")):
        print(" ", p.name)


if __name__ == "__main__":
    main()
