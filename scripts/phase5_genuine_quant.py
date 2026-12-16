#!/usr/bin/env python3
"""Phase 5: export genuine MLX quantized checkpoints (uniform + knapsack)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mlx_lm import load as mlx_load

from src.config import DEFAULT_GROUP_SIZE, PRIMARY_MODEL, RESULTS_DIR, SEED
from src.mlx_quant import (
    CHECKPOINTS_DIR,
    actual_alloc_from_model,
    load_knapsack_alloc,
    quantize_and_save,
    release_mlx,
    verify_quantized_storage,
)
from src.model_io import save_json


def _append_decision(line: str) -> None:
    p = ROOT / "DECISIONS.md"
    with p.open("a", encoding="utf-8") as f:
        f.write(f"- {line}\n")


def build_one(tag: str, builder) -> dict:
    out = CHECKPOINTS_DIR / tag
    print(f"\n=== Building {tag} ===")
    model, _tok = mlx_load(PRIMARY_MODEL)
    meta = builder(model, out)
    # reload verify
    release_mlx()
    del model
    release_mlx()
    model2, _ = mlx_load(str(out))
    v = verify_quantized_storage(model2)
    meta["reload_ok"] = True
    meta["reload_verify"] = v
    meta["actual_alloc"] = actual_alloc_from_model(model2)
    meta["tag"] = tag
    meta["seed"] = SEED
    meta["model_id"] = PRIMARY_MODEL
    print(
        f"  size={meta['checkpoint_bytes']/1e6:.1f}MB "
        f"mlx_bpw={meta['mlx_bits_per_weight']:.3f} "
        f"packed={v['packed_uint_weights']} "
        f"bits={v['bits_histogram']}"
    )
    del model2
    release_mlx()
    return meta


def main():
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    phase3 = RESULTS_DIR / "phase3_knapsack.json"
    if not phase3.exists():
        raise SystemExit(f"missing {phase3}; run phase3 first")

    kn_alloc = load_knapsack_alloc(phase3, "4.5")
    # discrepancy note: research keys lacked model. prefix; MLX has no SW protect
    _append_decision(
        "Phase5: genuine MLX quant via quant_predicate; "
        "knapsack paths remapped layers.* → model.layers.*; "
        "no SW protect in MLX affine kernels (fake-quant had protect)."
    )

    results = {"model_id": PRIMARY_MODEL, "group_size": DEFAULT_GROUP_SIZE, "checkpoints": {}}

    results["checkpoints"]["uniform_int4"] = build_one(
        "qwen3-1.7b-uniform-int4",
        lambda m, out: quantize_and_save(
            m, PRIMARY_MODEL, out, uniform_bits=4, group_size=DEFAULT_GROUP_SIZE, embed_bits=4
        ),
    )

    results["checkpoints"]["knapsack_4_5"] = build_one(
        "qwen3-1.7b-knapsack-4.5",
        lambda m, out: quantize_and_save(
            m,
            PRIMARY_MODEL,
            out,
            bit_map=kn_alloc,
            group_size=DEFAULT_GROUP_SIZE,
            embed_bits=4,
            default_bits=4,  # any leftover Linear (none expected for layer map)
        ),
    )

    # INT3 if supported (smoke already showed bits=3 works)
    try:
        results["checkpoints"]["uniform_int3"] = build_one(
            "qwen3-1.7b-uniform-int3",
            lambda m, out: quantize_and_save(
                m, PRIMARY_MODEL, out, uniform_bits=3, group_size=DEFAULT_GROUP_SIZE, embed_bits=3
            ),
        )
        results["int3_ok"] = True
    except Exception as e:
        results["int3_ok"] = False
        results["int3_error"] = f"{type(e).__name__}: {e}"
        _append_decision(f"Phase5: uniform INT3 failed: {e}")
        print(f"INT3 failed: {e}")

    # mapping audit
    results["mapping"] = {
        "knapsack_modules": len(kn_alloc),
        "knapsack_bit_hist": {},
        "note": (
            "MLX affine group RTN; no per-weight SW protect. "
            "Embeddings quantized at 4-bit for knapsack/u4 (3-bit for u3) — "
            "not part of original knapsack items."
        ),
    }
    for b in kn_alloc.values():
        k = str(b)
        results["mapping"]["knapsack_bit_hist"][k] = (
            results["mapping"]["knapsack_bit_hist"].get(k, 0) + 1
        )

    out_json = RESULTS_DIR / "phase5_genuine_quant.json"
    save_json(out_json, results)
    print(f"\nWrote {out_json}")


if __name__ == "__main__":
    main()
