#!/usr/bin/env python3
"""Phase 9b: larger matched eval + bootstrap for SmolLM2-360M genuine ckpts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mlx_lm import load as mlx_load

from src.config import RESULTS_DIR, SEED
from src.data import tokenize_chunks, _load_wikitext_split
from src.metrics import next_token_nll
from src.mlx_quant import CHECKPOINTS_DIR, release_mlx
from src.model_io import save_json

EVAL_SEED = SEED + 1
N_BOOT = 5000


def per_seq(model, tokens):
    n = int(tokens.shape[0])
    out = np.zeros(n)
    for i in range(n):
        nll, _ = next_token_nll(model, tokens[i : i + 1])
        mx.eval(nll)
        out[i] = float(nll.mean())
        del nll
        if (i + 1) % 16 == 0:
            release_mlx()
    return out


def boot_delta(a, b, n_boot=N_BOOT, seed=123):
    rng = np.random.default_rng(seed)
    d0 = float(np.exp(a.mean()) - np.exp(b.mean()))
    boots = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, len(a), size=len(a))
        boots[i] = float(np.exp(a[idx].mean()) - np.exp(b[idx].mean()))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "delta_ppl": d0,
        "ci95": [float(lo), float(hi)],
        "p_le_0": float(np.mean(boots <= 0)),
        "ppl_a": float(np.exp(a.mean())),
        "ppl_b": float(np.exp(b.mean())),
    }


def main():
    tag = "smollm2-360m"
    ckpts = {
        "fp16": "HuggingFaceTB/SmolLM2-360M",
        "uniform_int4": CHECKPOINTS_DIR / f"{tag}-uniform-int4",
        "knapsack_4_5": CHECKPOINTS_DIR / f"{tag}-knapsack-4.5",
        "uniform_int3": CHECKPOINTS_DIR / f"{tag}-uniform-int3",
    }
    _, tok = mlx_load(str(ckpts["uniform_int4"]))
    test = _load_wikitext_split("test")
    results = {"model_id": "HuggingFaceTB/SmolLM2-360M", "evals": {}}
    for n, L in ((64, 1024), (128, 512), (32, 1024)):
        print(f"=== N={n} L={L} ===")
        tokens = tokenize_chunks(tok, test, n, L, seed=EVAL_SEED)
        methods = {}
        for name, path in ckpts.items():
            print(f"  {name}...")
            m, _ = mlx_load(str(path))
            nlls = per_seq(m, tokens)
            methods[name] = {
                "ppl": float(np.exp(nlls.mean())),
                "per_seq_nll": nlls.tolist(),
            }
            del m
            release_mlx()
            print(f"    ppl={methods[name]['ppl']:.4f}")
        a = np.array(methods["uniform_int4"]["per_seq_nll"])
        b = np.array(methods["knapsack_4_5"]["per_seq_nll"])
        cmp_ = boot_delta(a, b)
        cmp_["win_frac"] = float(np.mean(b < a))
        results["evals"][f"n{n}_L{L}"] = {
            "methods": {k: {"ppl": v["ppl"]} for k, v in methods.items()},
            "per_seq": {k: v["per_seq_nll"] for k, v in methods.items()},
            "u4_vs_kn": cmp_,
        }
        save_json(RESULTS_DIR / "phase9b_smol_stats.json", results)
        print("  cmp", cmp_)
    print(json.dumps({k: v["u4_vs_kn"] for k, v in results["evals"].items()}, indent=2))


if __name__ == "__main__":
    main()
