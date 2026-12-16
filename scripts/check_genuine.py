#!/usr/bin/env python3
"""Smoke self-check: packed weights, size match, knapsack quality edge."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.mlx_quant import CHECKPOINTS_DIR


def main() -> int:
    p5 = json.loads((ROOT / "results/phase5_genuine_quant.json").read_text())
    p6 = json.loads((ROOT / "results/phase6_benchmark.json").read_text())
    errs = []

    for tag, dirname in [
        ("uniform_int4", "qwen3-1.7b-uniform-int4"),
        ("knapsack_4_5", "qwen3-1.7b-knapsack-4.5"),
        ("uniform_int3", "qwen3-1.7b-uniform-int3"),
    ]:
        path = CHECKPOINTS_DIR / dirname
        if not path.exists():
            errs.append(f"missing checkpoint {path}")
            continue
        meta = p5["checkpoints"].get(tag, {})
        v = meta.get("reload_verify") or {}
        if not v.get("packed_uint_weights"):
            errs.append(f"{tag}: not packed uint weights")
        if meta.get("checkpoint_bytes", 0) < 100_000_000:
            errs.append(f"{tag}: suspiciously small checkpoint")

    s = p6.get("summary", {})
    if s.get("delta_ppl_uniform_minus_knapsack", -1) <= 0:
        errs.append("knapsack did not beat uniform INT4 on measured ppl")
    u4 = p6["methods"]["uniform_int4"]["checkpoint_mb"]
    kn = p6["methods"]["knapsack_4_5"]["checkpoint_mb"]
    if abs(u4 - kn) / u4 > 0.05:
        errs.append(f"size mismatch >5%: u4={u4} kn={kn}")

    if errs:
        print("FAIL:")
        for e in errs:
            print(" -", e)
        return 1
    print("PASS: packed checkpoints, size-matched, knapsack ppl better than uniform INT4")
    print(
        f"  Δppl={s['delta_ppl_uniform_minus_knapsack']:.4f} "
        f"u4={s['uniform_int4_mb']:.1f}MB kn={s['knapsack_4_5_mb']:.1f}MB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
