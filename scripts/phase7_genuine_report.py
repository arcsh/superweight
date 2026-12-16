#!/usr/bin/env python3
"""Phase 7: figures + doc sections for genuine quantization results.

Does NOT overwrite original fake-quant figures 01–07.
Writes figures/08–10 and updates REPORT/BLOG/README/DECISIONS appendices.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import FIGURES_DIR, RESULTS_DIR

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "figure.dpi": 200,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    }
)


def load_json(name: str) -> dict:
    return json.loads((RESULTS_DIR / name).read_text(encoding="utf-8"))


def fig_quality_size(p5: dict, p6: dict):
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    methods = []
    for key, label, color, marker in [
        ("uniform_int4", "Uniform INT4", "#1f4e79", "o"),
        ("knapsack_4_5", "Knapsack @4.5", "#c45c26", "D"),
        ("uniform_int3", "Uniform INT3", "#5b5b5b", "s"),
    ]:
        m = p6["methods"].get(key)
        if not m or "quality" not in m:
            continue
        x = m["checkpoint_mb"]
        y = m["quality"]["ppl"]
        ax.scatter([x], [y], s=90, c=color, marker=marker, label=label, zorder=3)
        ax.annotate(
            f"{label}\nppl={y:.2f}",
            (x, y),
            textcoords="offset points",
            xytext=(8, 8),
            fontsize=8,
        )
        methods.append(key)

    # fake-quant reference points (theoretical ebpw → not same x-axis; annotate in caption)
    ax.set_xlabel("Checkpoint size on disk (MB)  [lower better]")
    ax.set_ylabel("WikiText-2 test perplexity  [lower better]")
    ax.set_title("Genuine MLX quantization: quality vs actual size")
    ax.legend(loc="upper right", frameon=True)
    ax.grid(True, alpha=0.3)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "08_genuine_quality_vs_size.png")
    plt.close(fig)


def fig_throughput(p6: dict):
    keys = [
        ("uniform_int4", "Uniform INT4", "#1f4e79"),
        ("knapsack_4_5", "Knapsack @4.5", "#c45c26"),
        ("uniform_int3", "Uniform INT3", "#5b5b5b"),
    ]
    labels, prefill, decode, ttft = [], [], [], []
    for key, lab, _ in keys:
        m = p6["methods"].get(key)
        if not m or "throughput" not in m:
            continue
        labels.append(lab)
        prefill.append(m["throughput"]["prefill_tps"]["median"])
        decode.append(m["throughput"]["decode_tps"]["median"])
        ttft.append(m["throughput"]["ttft_s"]["median"] * 1000)

    if not labels:
        return

    x = np.arange(len(labels))
    w = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0))

    ax = axes[0]
    ax.bar(x - w / 2, prefill, w, label="Prefill tok/s", color="#1f4e79")
    ax.bar(x + w / 2, decode, w, label="Decode tok/s", color="#c45c26")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Tokens / second  [higher better]")
    ax.set_title("Throughput (median of trials)")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)

    ax = axes[1]
    ax.bar(x, ttft, color="#2a6f6f")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Time to first token (ms)  [lower better]")
    ax.set_title("TTFT (median)")
    ax.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "09_genuine_throughput.png")
    plt.close(fig)


def fig_memory(p6: dict):
    keys = [
        ("baseline_fp16", None, "FP16 load", "#4a4a4a"),
        ("uniform_int4", "uniform_int4", "Uniform INT4", "#1f4e79"),
        ("knapsack_4_5", "knapsack_4_5", "Knapsack @4.5", "#c45c26"),
        ("uniform_int3", "uniform_int3", "Uniform INT3", "#5b5b5b"),
    ]
    labels, disk, peak = [], [], []
    # FP16 has no disk checkpoint here; skip disk for baseline
    for key, method_key, lab, color in keys:
        if method_key is None:
            continue
        m = p6["methods"].get(method_key)
        if not m or "throughput" not in m:
            continue
        labels.append(lab)
        disk.append(m.get("checkpoint_mb") or 0)
        peak.append(m["throughput"]["peak_memory_gb"]["median"])

    if not labels:
        return

    x = np.arange(len(labels))
    w = 0.36
    fig, ax1 = plt.subplots(figsize=(7.0, 4.2))
    ax2 = ax1.twinx()
    b1 = ax1.bar(x - w / 2, disk, w, label="Disk MB", color="#1f4e79", alpha=0.85)
    b2 = ax2.bar(x + w / 2, peak, w, label="Peak mem GB", color="#c45c26", alpha=0.85)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=15, ha="right")
    ax1.set_ylabel("Checkpoint size (MB)  [lower better]")
    ax2.set_ylabel("Peak memory during gen (GB)  [lower better]")
    ax1.set_title("Storage vs peak resident memory")
    ax1.legend(handles=[b1, b2], loc="upper right", fontsize=8)
    ax1.grid(True, axis="y", alpha=0.3)
    fig.savefig(FIGURES_DIR / "10_genuine_memory.png")
    plt.close(fig)


def fake_vs_genuine_table(p3: dict, p6: dict) -> str:
    u4_fake = p3["uniform"]["uniform_4_prot"]
    kn_fake = p3["budgets"]["4.5"]
    u3_fake = p3["uniform"].get("uniform_3_prot")
    lines = [
        "### Fake-quant (Phase 3) vs genuine MLX (Phase 6)",
        "",
        "Same WikiText-2 test seed/chunking (32×1024). Fake-quant = dequant-before-matmul RTN; "
        "genuine = MLX packed affine `QuantizedLinear`.",
        "",
        "| Method | Fake ppl | Genuine ppl | Fake KL | Genuine KL | Size (MB) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    pairs = [
        ("Uniform 4-bit", u4_fake, "uniform_int4"),
        ("Knapsack @4.5", kn_fake, "knapsack_4_5"),
        ("Uniform 3-bit", u3_fake, "uniform_int3"),
    ]
    for name, fake, key in pairs:
        g = p6["methods"].get(key, {})
        q = g.get("quality", {})
        if not fake and not q:
            continue
        lines.append(
            f"| {name} | {_fmt(fake.get('ppl') if fake else None)} | {_fmt(q.get('ppl'))} | "
            f"{_fmt(fake.get('kl') if fake else None)} | {_fmt(q.get('kl'))} | "
            f"{_fmt(g.get('checkpoint_mb'), '.1f')} |"
        )
    return "\n".join(lines) + "\n"


def _fmt(x, spec=".4f"):
    if x is None:
        return "—"
    try:
        return format(float(x), spec)
    except Exception:
        return str(x)


def main():
    p3 = load_json("phase3_knapsack.json")
    p5 = load_json("phase5_genuine_quant.json")
    p6 = load_json("phase6_benchmark.json")

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig_quality_size(p5, p6)
    fig_throughput(p6)
    fig_memory(p6)

    # Write a machine-readable summary for docs
    s = p6.get("summary", {})
    summary_path = RESULTS_DIR / "phase7_genuine_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "figures": [
                    "08_genuine_quality_vs_size.png",
                    "09_genuine_throughput.png",
                    "10_genuine_memory.png",
                ],
                "phase6_summary": s,
                "checkpoints": {
                    k: {
                        "mb": v.get("checkpoint_bytes", 0) / 1e6,
                        "mlx_bpw": v.get("mlx_bits_per_weight"),
                        "bits_histogram": (v.get("reload_verify") or v.get("storage_verify") or {}).get(
                            "bits_histogram"
                        ),
                    }
                    for k, v in p5.get("checkpoints", {}).items()
                },
                "fake_vs_genuine_note": (
                    "Original phase0–3 results retained untouched. "
                    "Genuine numbers are measured, not estimated."
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    comparison = fake_vs_genuine_table(p3, p6)
    (RESULTS_DIR / "phase7_comparison.md").write_text(comparison, encoding="utf-8")
    print("Wrote figures 08–10 and", summary_path)
    print(comparison)


if __name__ == "__main__":
    main()
