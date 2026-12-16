#!/usr/bin/env python3
"""Phase 10: stronger genuine-MLX baselines at matched bit multiset / size.

Reuses knapsack@4.5 bit multiset so checkpoint size matches by construction:
shuffle bits → random; rank by magnitude / weight-err / act-proxy → heuristics.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mlx_lm import load as mlx_load

from src.config import DEFAULT_GROUP_SIZE, PRIMARY_MODEL, RESULTS_DIR, SEED
from src.data import tokenize_chunks, _load_wikitext_split
from src.knapsack import heuristic_down_first_last
from src.metrics import next_token_nll
from src.mlx_quant import (
    CHECKPOINTS_DIR,
    knapsack_key_to_mlx_path,
    load_knapsack_alloc,
    quantize_and_save,
    release_mlx,
    verify_quantized_storage,
)
from src.model_io import get_layers, linear_name_map, quantizable_names, save_json

EVAL_N = 32
EVAL_LEN = 1024
EVAL_SEED = SEED + 1
N_RANDOM = 5


def bit_multiset(alloc: Dict[str, int]) -> List[int]:
    return sorted(alloc.values(), reverse=True)


def assign_by_rank(names_ranked: List[str], bits_desc: List[int]) -> Dict[str, int]:
    """Highest-ranked module gets highest bit from multiset."""
    assert len(names_ranked) == len(bits_desc)
    return {n: int(b) for n, b in zip(names_ranked, bits_desc)}


def random_reassign(names: List[str], bits: List[int], seed: int) -> Dict[str, int]:
    rng = np.random.default_rng(seed)
    shuffled = list(bits)
    rng.shuffle(shuffled)
    return {n: int(b) for n, b in zip(names, shuffled)}


def load_sensitivity_rows(model_id: str) -> Dict[str, dict]:
    """name -> best row at 3-bit (or any) for proxies."""
    path = RESULTS_DIR / "sensitivity.jsonl"
    by = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("model_id") != model_id:
            continue
        name, bits = r["name"], int(r["bits"])
        by.setdefault(name, {})[bits] = r
    # prefer 3-bit row for ranking proxies
    out = {}
    for name, bm in by.items():
        out[name] = bm.get(3) or bm[min(bm.keys())]
    return out


def magnitude_rank(model, names: List[str]) -> List[str]:
    lmap = linear_name_map(model)
    scores = []
    for n in names:
        w = np.array(lmap[n].weight.astype(mx.float32))
        scores.append((float(np.linalg.norm(w)), n))
    scores.sort(reverse=True)
    return [n for _, n in scores]


def proxy_rank(sens: Dict[str, dict], names: List[str], key: str) -> List[str]:
    scores = []
    for n in names:
        r = sens.get(n, {})
        scores.append((float(r.get(key, 0.0)), n))
    scores.sort(reverse=True)
    return [n for _, n in scores]


def per_seq_nll(model, tokens) -> Tuple[float, List[float]]:
    n = int(tokens.shape[0])
    nlls = []
    total_nll = 0.0
    total_tok = 0
    for i in range(n):
        nll, _ = next_token_nll(model, tokens[i : i + 1])
        mx.eval(nll)
        nlls.append(float(nll.mean()))
        total_nll += float(nll.sum())
        total_tok += int(nll.size)
        del nll
        if (i + 1) % 8 == 0:
            release_mlx()
    return float(np.exp(total_nll / max(total_tok, 1))), nlls


def bootstrap_delta(a, b, n_boot=2000, seed=99):
    a, b = np.asarray(a), np.asarray(b)
    rng = np.random.default_rng(seed)
    d0 = float(np.exp(a.mean()) - np.exp(b.mean()))
    boots = [
        float(np.exp(a[idx].mean()) - np.exp(b[idx].mean()))
        for idx in (rng.integers(0, len(a), size=len(a)) for _ in range(n_boot))
    ]
    boots = np.array(boots)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"delta_ppl": d0, "ci95": [float(lo), float(hi)], "p_le_0": float(np.mean(boots <= 0))}


def build_and_eval(
    tag: str,
    bit_map_research: Dict[str, int],
    tokens,
    results: dict,
    out_path: Path,
) -> dict:
    """Quantize with research-key alloc → MLX paths; eval PPL."""
    ckpt = CHECKPOINTS_DIR / f"qwen3-1.7b-{tag}"
    print(f"\n=== Build {tag} ===")
    bit_map = {knapsack_key_to_mlx_path(k): int(v) for k, v in bit_map_research.items()}
    m, _ = mlx_load(PRIMARY_MODEL)
    meta = quantize_and_save(
        m,
        PRIMARY_MODEL,
        ckpt,
        bit_map=bit_map,
        group_size=DEFAULT_GROUP_SIZE,
        embed_bits=4,
        default_bits=4,
    )
    del m
    release_mlx()

    print(f"  size={meta['checkpoint_bytes']/1e6:.2f}MB bpw={meta['mlx_bits_per_weight']:.4f}")
    print(f"  eval {tag}...")
    m, _ = mlx_load(str(ckpt))
    ppl, nlls = per_seq_nll(m, tokens)
    verify = verify_quantized_storage(m)
    del m
    release_mlx()
    row = {
        "tag": tag,
        "path": str(ckpt),
        "mb": meta["checkpoint_bytes"] / 1e6,
        "mlx_bpw": meta["mlx_bits_per_weight"],
        "ppl": ppl,
        "per_seq_nll": nlls,
        "bits_histogram": verify["bits_histogram"],
        "packed": verify["packed_uint_weights"],
        "alloc": bit_map_research,
    }
    results["methods"][tag] = row
    save_json(out_path, results)
    print(f"  ppl={ppl:.4f}")
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-random", type=int, default=N_RANDOM)
    ap.add_argument("--skip-build", action="store_true", help="eval existing ckpts only")
    ap.add_argument("--sanity", action="store_true")
    args = ap.parse_args()

    phase3 = RESULTS_DIR / "phase3_knapsack.json"
    if not phase3.exists():
        raise SystemExit("need phase3_knapsack.json")
    kn_alloc = load_knapsack_alloc(phase3, "4.5")
    # load_knapsack_alloc already remaps to model.layers — undo for research keys
    # Actually it remaps TO mlx paths. Convert back for consistency with phase3 names.
    p3 = json.loads(phase3.read_text())
    kn_research = {k: int(v) for k, v in p3["budgets"]["4.5"]["alloc"].items()}
    bits = bit_multiset(kn_research)
    names = sorted(kn_research.keys())

    out_path = RESULTS_DIR / "phase10_baselines.json"
    results: Dict[str, Any] = {
        "model_id": PRIMARY_MODEL,
        "hypothesis": (
            "Knapsack allocation beats random reshuffles of the same bit multiset "
            "and beats magnitude / weight-error / heuristic rankings at matched size."
        ),
        "reference_knapsack_mb": None,
        "bit_multiset_hist": {str(b): bits.count(b) for b in sorted(set(bits))},
        "methods": {},
        "seed": SEED,
    }

    # reference sizes from existing
    kn_ckpt = CHECKPOINTS_DIR / "qwen3-1.7b-knapsack-4.5"
    u4_ckpt = CHECKPOINTS_DIR / "qwen3-1.7b-uniform-int4"
    if kn_ckpt.exists():
        results["reference_knapsack_mb"] = sum(
            p.stat().st_size for p in kn_ckpt.rglob("*") if p.is_file()
        ) / 1e6
    if u4_ckpt.exists():
        results["reference_uniform_int4_mb"] = sum(
            p.stat().st_size for p in u4_ckpt.rglob("*") if p.is_file()
        ) / 1e6

    # tokens
    _, tok = mlx_load(str(u4_ckpt))
    n_eval = 8 if args.sanity else EVAL_N
    tokens = tokenize_chunks(tok, _load_wikitext_split("test"), n_eval, EVAL_LEN, seed=EVAL_SEED)
    del tok
    release_mlx()
    results["eval"] = {"n": n_eval, "seq_len": EVAL_LEN, "seed": EVAL_SEED}

    # re-eval reference methods for matched tokens (should match phase6/8)
    for tag, path in (("uniform_int4", u4_ckpt), ("knapsack_4_5", kn_ckpt)):
        print(f"=== Ref eval {tag} ===")
        m, _ = mlx_load(str(path))
        ppl, nlls = per_seq_nll(m, tokens)
        results["methods"][tag] = {
            "tag": tag,
            "path": str(path),
            "ppl": ppl,
            "per_seq_nll": nlls,
            "mb": sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / 1e6,
        }
        del m
        release_mlx()
        print(f"  ppl={ppl:.4f}")
        save_json(out_path, results)

    kn_nll = results["methods"]["knapsack_4_5"]["per_seq_nll"]

    # --- random reshuffles ---
    for i in range(args.n_random):
        tag = f"random_multiset_s{i}"
        alloc = random_reassign(names, bits, seed=SEED + 100 + i)
        if args.skip_build and (CHECKPOINTS_DIR / f"qwen3-1.7b-{tag}").exists():
            m, _ = mlx_load(str(CHECKPOINTS_DIR / f"qwen3-1.7b-{tag}"))
            ppl, nlls = per_seq_nll(m, tokens)
            results["methods"][tag] = {"tag": tag, "ppl": ppl, "per_seq_nll": nlls, "alloc": alloc}
            del m
            release_mlx()
        else:
            build_and_eval(tag, alloc, tokens, results, out_path)

    # --- magnitude ---
    print("=== Magnitude rank ===")
    m, _ = mlx_load(PRIMARY_MODEL)
    mag_names = magnitude_rank(m, names)
    n_layers = len(get_layers(m))
    del m
    release_mlx()
    mag_alloc = assign_by_rank(mag_names, bits)
    build_and_eval("magnitude_multiset", mag_alloc, tokens, results, out_path)

    # --- weight-error proxy at 3-bit ---
    sens = load_sensitivity_rows(PRIMARY_MODEL)
    sample = next(iter(sens.values()))
    we_names = proxy_rank(sens, names, "weight_error_sq")
    build_and_eval("weight_err_multiset", assign_by_rank(we_names, bits), tokens, results, out_path)

    # act-weighted: many rows null on Qwen; skip if all null
    act_vals = [sens[n].get("act_weighted_error") for n in names if n in sens]
    if any(v is not None for v in act_vals):
        # nulls sort as lowest
        act_names = sorted(
            names,
            key=lambda n: float(sens.get(n, {}).get("act_weighted_error") or -1.0),
            reverse=True,
        )
        build_and_eval(
            "act_weighted_multiset", assign_by_rank(act_names, bits), tokens, results, out_path
        )
    else:
        results["act_weighted_skipped"] = "act_weighted_error all null in sensitivity.jsonl"

    # --- sensitivity KL rank (oracle ranking using cal KL, still not knapsack DP) ---
    kl_names = proxy_rank(sens, names, "kl")
    build_and_eval("kl3_rank_multiset", assign_by_rank(kl_names, bits), tokens, results, out_path)

    # --- heuristic (may NOT match multiset — measure size honestly) ---
    h_alloc = heuristic_down_first_last(names, base_bits=3, n_layers=n_layers)
    build_and_eval("heuristic_down_first_last", h_alloc, tokens, results, out_path)

    # comparisons vs knapsack
    comparisons = {}
    for tag, row in results["methods"].items():
        if tag == "knapsack_4_5" or "per_seq_nll" not in row:
            continue
        comparisons[f"knapsack_vs_{tag}"] = bootstrap_delta(row["per_seq_nll"], kn_nll)
        comparisons[f"knapsack_vs_{tag}"]["other_ppl"] = row["ppl"]
        comparisons[f"knapsack_vs_{tag}"]["other_mb"] = row.get("mb")

    # random distribution summary
    rand_ppls = [
        results["methods"][f"random_multiset_s{i}"]["ppl"]
        for i in range(args.n_random)
        if f"random_multiset_s{i}" in results["methods"]
    ]
    kn_ppl = results["methods"]["knapsack_4_5"]["ppl"]
    results["comparisons"] = comparisons
    results["random_summary"] = {
        "n": len(rand_ppls),
        "ppls": rand_ppls,
        "mean": float(np.mean(rand_ppls)) if rand_ppls else None,
        "std": float(np.std(rand_ppls, ddof=1)) if len(rand_ppls) > 1 else None,
        "min": float(min(rand_ppls)) if rand_ppls else None,
        "max": float(max(rand_ppls)) if rand_ppls else None,
        "knapsack_ppl": kn_ppl,
        "knapsack_better_than_all_random": all(kn_ppl < p for p in rand_ppls) if rand_ppls else None,
        "knapsack_percentile_vs_random": (
            float(np.mean(np.array(rand_ppls) > kn_ppl)) if rand_ppls else None
        ),
    }
    results["summary"] = {
        "knapsack_ppl": kn_ppl,
        "uniform_int4_ppl": results["methods"]["uniform_int4"]["ppl"],
        "best_random_ppl": min(rand_ppls) if rand_ppls else None,
        "magnitude_ppl": results["methods"].get("magnitude_multiset", {}).get("ppl"),
        "weight_err_ppl": results["methods"].get("weight_err_multiset", {}).get("ppl"),
        "kl3_rank_ppl": results["methods"].get("kl3_rank_multiset", {}).get("ppl"),
        "heuristic_ppl": results["methods"].get("heuristic_down_first_last", {}).get("ppl"),
        "heuristic_mb": results["methods"].get("heuristic_down_first_last", {}).get("mb"),
    }
    save_json(out_path, results)
    print("\nSUMMARY:", json.dumps(results["summary"], indent=2))
    print("RANDOM:", json.dumps(results["random_summary"], indent=2))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
