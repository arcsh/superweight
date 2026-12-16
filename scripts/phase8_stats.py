#!/usr/bin/env python3
"""Phase 8: statistical validation — per-sequence NLL, bootstrap CIs, multi-N/L."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mlx_lm import load as mlx_load

from src.config import DATA_DIR, PRIMARY_MODEL, RESULTS_DIR, SEED
from src.data import tokenize_chunks, _load_wikitext_split
from src.metrics import next_token_nll
from src.mlx_quant import CHECKPOINTS_DIR, release_mlx
from src.model_io import save_json

EVAL_SEED = SEED + 1
N_BOOT = 5000
BOOT_SEED = 12345


def per_seq_nll(model, tokens: mx.array) -> np.ndarray:
    """Mean NLL per sequence. Shape [N]."""
    n = int(tokens.shape[0])
    out = np.zeros(n, dtype=np.float64)
    for i in range(n):
        batch = tokens[i : i + 1]
        nll, _ = next_token_nll(model, batch)
        mx.eval(nll)
        out[i] = float(nll.mean())
        del nll
        if (i + 1) % 8 == 0:
            release_mlx()
    return out


def ppl_from_nlls(nlls: np.ndarray) -> float:
    return float(np.exp(np.mean(nlls)))


def bootstrap_delta(
    nll_a: np.ndarray,
    nll_b: np.ndarray,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> Dict[str, Any]:
    """Bootstrap CI for ΔPPL = PPL(a) - PPL(b) and Δmean_NLL = mean(a)-mean(b).

    a = uniform, b = knapsack → positive Δ means knapsack better (lower PPL).
    """
    assert nll_a.shape == nll_b.shape
    n = len(nll_a)
    rng = np.random.default_rng(seed)
    ppl_a = ppl_from_nlls(nll_a)
    ppl_b = ppl_from_nlls(nll_b)
    d_ppl = ppl_a - ppl_b
    d_nll = float(np.mean(nll_a) - np.mean(nll_b))

    boot_dppl = np.empty(n_boot, dtype=np.float64)
    boot_dnll = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        pa = ppl_from_nlls(nll_a[idx])
        pb = ppl_from_nlls(nll_b[idx])
        boot_dppl[i] = pa - pb
        boot_dnll[i] = float(np.mean(nll_a[idx]) - np.mean(nll_b[idx]))

    def ci(x):
        lo, hi = np.percentile(x, [2.5, 97.5])
        return {
            "mean": float(np.mean(x)),
            "ci95": [float(lo), float(hi)],
            "p_le_0": float(np.mean(x <= 0)),  # fraction where A not better
        }

    return {
        "n": n,
        "ppl_a": ppl_a,
        "ppl_b": ppl_b,
        "delta_ppl_point": d_ppl,
        "delta_mean_nll_point": d_nll,
        "delta_ppl_boot": ci(boot_dppl),
        "delta_mean_nll_boot": ci(boot_dnll),
        "n_boot": n_boot,
        "note": "delta = method_a - method_b; positive => b lower PPL",
    }


def load_tokens(tokenizer, n: int, seq_len: int) -> mx.array:
    test = _load_wikitext_split("test")
    return tokenize_chunks(tokenizer, test, n, seq_len, seed=EVAL_SEED)


def eval_model(path_or_id: str, tokens: mx.array, tag: str) -> Dict[str, Any]:
    print(f"  eval {tag} on {tuple(tokens.shape)}...")
    t0 = time.perf_counter()
    model, _ = mlx_load(path_or_id)
    mx.eval(model.parameters())
    nlls = per_seq_nll(model, tokens)
    del model
    release_mlx()
    return {
        "tag": tag,
        "path": str(path_or_id),
        "ppl": ppl_from_nlls(nlls),
        "mean_nll": float(np.mean(nlls)),
        "std_nll": float(np.std(nlls, ddof=1)),
        "per_seq_nll": nlls.tolist(),
        "seconds": time.perf_counter() - t0,
    }


def subset_compare(
    u4: Dict[str, Any], kn: Dict[str, Any], indices: List[int], label: str
) -> Dict[str, Any]:
    a = np.array(u4["per_seq_nll"], dtype=np.float64)[indices]
    b = np.array(kn["per_seq_nll"], dtype=np.float64)[indices]
    boot = bootstrap_delta(a, b)
    boot["subset"] = label
    boot["indices_n"] = len(indices)
    return boot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=64, help="max sequences")
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--skip-fp16", action="store_true")
    ap.add_argument("--sanity", action="store_true", help="N=8 quick check")
    args = ap.parse_args()

    if args.sanity:
        args.n = 8
        args.n_boot = 500

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / ("phase8_stats_sanity.json" if args.sanity else "phase8_stats.json")

    ckpts = {
        "uniform_int4": CHECKPOINTS_DIR / "qwen3-1.7b-uniform-int4",
        "knapsack_4_5": CHECKPOINTS_DIR / "qwen3-1.7b-knapsack-4.5",
        "uniform_int3": CHECKPOINTS_DIR / "qwen3-1.7b-uniform-int3",
    }
    for k, p in ckpts.items():
        if not p.exists():
            raise SystemExit(f"missing checkpoint {p}")

    # tokenizer from any ckpt
    _, tok = mlx_load(str(ckpts["uniform_int4"]))
    release_mlx()

    # how many chunks available?
    test = _load_wikitext_split("test")
    ids = tok.encode(test)
    if hasattr(ids, "ids"):
        ids = ids.ids
    n_tok = len(list(ids))
    max_n = max(1, (n_tok - args.seq_len - 1))
    n_use = min(args.n, max_n)
    print(f"test tokens≈{n_tok} max_starts={max_n} using N={n_use} L={args.seq_len}")

    tokens = load_tokens(tok, n_use, args.seq_len)
    (DATA_DIR / "phase8_eval_meta.json").write_text(
        json.dumps(
            {
                "n": n_use,
                "seq_len": args.seq_len,
                "seed": EVAL_SEED,
                "split": "test",
                "n_boot": args.n_boot,
                "matched_across_methods": True,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    del tok
    release_mlx()

    results: Dict[str, Any] = {
        "model_id": PRIMARY_MODEL,
        "eval": {"n": n_use, "seq_len": args.seq_len, "seed": EVAL_SEED},
        "n_boot": args.n_boot,
        "methods": {},
        "comparisons": {},
        "hypothesis": (
            "Knapsack@4.5 has lower PPL than uniform INT4 at matched size; "
            "bootstrap 95% CI on ΔPPL excludes 0 on matched sequences."
        ),
    }
    save_json(out_path, results)

    if not args.skip_fp16:
        results["methods"]["fp16"] = eval_model(PRIMARY_MODEL, tokens, "fp16")
        save_json(out_path, results)

    for tag, path in ckpts.items():
        results["methods"][tag] = eval_model(str(path), tokens, tag)
        save_json(out_path, results)
        print(f"  {tag} ppl={results['methods'][tag]['ppl']:.4f}")

    u4 = results["methods"]["uniform_int4"]
    kn = results["methods"]["knapsack_4_5"]
    u3 = results["methods"]["uniform_int3"]

    # primary: full N
    results["comparisons"]["u4_vs_knapsack_full"] = bootstrap_delta(
        np.array(u4["per_seq_nll"]),
        np.array(kn["per_seq_nll"]),
        n_boot=args.n_boot,
    )
    results["comparisons"]["u4_vs_u3_full"] = bootstrap_delta(
        np.array(u4["per_seq_nll"]),
        np.array(u3["per_seq_nll"]),
        n_boot=args.n_boot,
    )

    # subsets matching prior phase6 (first 32 of same seed draws = same as N=32 run)
    # phase6 used tokenize_chunks(..., 32, 1024) — identical first 32 starts when N>=32
    if n_use >= 32:
        results["comparisons"]["u4_vs_knapsack_n32"] = subset_compare(
            u4, kn, list(range(32)), "first32_matched_phase6"
        )
    if n_use >= 16:
        results["comparisons"]["u4_vs_knapsack_n16"] = subset_compare(
            u4, kn, list(range(16)), "first16"
        )
    # odd/even split for subset stability
    if n_use >= 32:
        odd = list(range(1, n_use, 2))
        even = list(range(0, n_use, 2))
        results["comparisons"]["u4_vs_knapsack_odd"] = subset_compare(u4, kn, odd, "odd")
        results["comparisons"]["u4_vs_knapsack_even"] = subset_compare(u4, kn, even, "even")

    # win rate: fraction of sequences where knapsack mean NLL < uniform
    a = np.array(u4["per_seq_nll"])
    b = np.array(kn["per_seq_nll"])
    results["per_seq_winrate"] = {
        "knapsack_lower_nll_frac": float(np.mean(b < a)),
        "ties_frac": float(np.mean(b == a)),
        "mean_nll_delta_u4_minus_kn": float(np.mean(a - b)),
    }

    # paired sign test style: count
    results["summary"] = {
        "u4_ppl": u4["ppl"],
        "kn_ppl": kn["ppl"],
        "u3_ppl": u3["ppl"],
        "fp16_ppl": results["methods"].get("fp16", {}).get("ppl"),
        "delta_ppl_u4_minus_kn": u4["ppl"] - kn["ppl"],
        "delta_ppl_ci95": results["comparisons"]["u4_vs_knapsack_full"]["delta_ppl_boot"]["ci95"],
        "p_delta_ppl_le_0": results["comparisons"]["u4_vs_knapsack_full"]["delta_ppl_boot"]["p_le_0"],
        "knapsack_wins_frac_seqs": results["per_seq_winrate"]["knapsack_lower_nll_frac"],
    }
    save_json(out_path, results)
    print("\nSUMMARY:", json.dumps(results["summary"], indent=2))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
