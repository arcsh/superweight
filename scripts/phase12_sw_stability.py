#!/usr/bin/env python3
"""Phase 12: super-weight detection stability across prompt subsets (Qwen)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import DETECTION_PROMPTS, PRIMARY_MODEL, RESULTS_DIR, SEED
from src.detect import find_super_weights
from src.mlx_quant import release_mlx
from src.model_io import save_json
from mlx_lm import load as mlx_load


def main():
    model, tok = mlx_load(PRIMARY_MODEL)
    prompts = list(DETECTION_PROMPTS)
    # also split / bootstrap prompt subsets
    results = {"model_id": PRIMARY_MODEL, "full": None, "subsets": [], "leave_one_out": []}

    found_full, meta = find_super_weights(model, tok, prompts=prompts)
    results["full"] = {"coords": [list(c) for c in found_full], "meta_keys": list(meta) if isinstance(meta, dict) else str(type(meta))}
    print("full", found_full)

    # leave-one-out prompts
    for i in range(len(prompts)):
        sub = [p for j, p in enumerate(prompts) if j != i]
        found, _ = find_super_weights(model, tok, prompts=sub)
        results["leave_one_out"].append(
            {
                "dropped_idx": i,
                "coords": [list(c) for c in found],
                "match_full": [list(c) for c in found] == [list(c) for c in found_full],
            }
        )
        print(f"loo drop {i}: {found}")

    # random pairs of prompts
    rng = np.random.default_rng(SEED)
    for s in range(6):
        idx = rng.choice(len(prompts), size=min(2, len(prompts)), replace=False)
        sub = [prompts[i] for i in idx]
        found, _ = find_super_weights(model, tok, prompts=sub)
        results["subsets"].append(
            {
                "seed": int(s),
                "prompt_idx": [int(x) for x in idx],
                "coords": [list(c) for c in found],
                "overlap_with_full": len(set(map(tuple, found)) & set(map(tuple, found_full))),
            }
        )
        print(f"subset {s}: {found}")

    results["summary"] = {
        "n_full": len(found_full),
        "loo_all_match": all(r["match_full"] for r in results["leave_one_out"]),
        "subset_mean_overlap": float(
            np.mean([r["overlap_with_full"] for r in results["subsets"]])
        ),
        "note": (
            "Detection coords vs ablation importance already in phase1. "
            "MLX genuine path has no SW protect — SW hypothesis not required for knapsack gain."
        ),
    }
    del model
    release_mlx()
    out = RESULTS_DIR / "phase12_sw_stability.json"
    save_json(out, results)
    print("SUMMARY", json.dumps(results["summary"], indent=2))
    print("Wrote", out)


if __name__ == "__main__":
    main()
