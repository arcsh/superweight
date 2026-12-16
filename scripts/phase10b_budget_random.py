#!/usr/bin/env python3
"""Phase 10b: byte-budget-matched random + proxy-knapsack genuine baselines.

Fixes phase10 caveat: reshuffling bit labels does not preserve bytes when
modules have unequal n_weights. Here random_alloc targets the same effective
byte budget as knapsack@4.5; proxy knapsacks reuse solve_knapsack under that budget.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mlx_lm import load as mlx_load

from src.config import DEFAULT_GROUP_SIZE, PRIMARY_MODEL, RESULTS_DIR, SEED
from src.data import tokenize_chunks, _load_wikitext_split
from src.knapsack import random_alloc, solve_knapsack, total_eff_bits
from src.metrics import next_token_nll
from src.mlx_quant import (
    CHECKPOINTS_DIR,
    knapsack_key_to_mlx_path,
    quantize_and_save,
    release_mlx,
)
from src.model_io import save_json

EVAL_N = 32
EVAL_LEN = 1024
EVAL_SEED = SEED + 1


def build_items_from_phase2():
    by = {}
    for line in (RESULTS_DIR / "sensitivity.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("model_id") != PRIMARY_MODEL:
            continue
        by.setdefault(r["name"], {})[int(r["bits"])] = r
    items = []
    for name, bm in by.items():
        any_r = next(iter(bm.values()))
        items.append(
            {
                "name": name,
                "n_weights": int(any_r["n_weights"]),
                "n_protect": int(any_r.get("n_protect") or 0),
                "group_size": DEFAULT_GROUP_SIZE,
                "kl_by_bits": {b: float(bm[b]["kl"]) for b in bm},
                "we_by_bits": {b: float(bm[b].get("weight_error_sq") or 0.0) for b in bm},
            }
        )
    items.sort(key=lambda x: x["name"])
    return items


def per_seq_ppl(model, tokens):
    n = int(tokens.shape[0])
    nlls = []
    tot_nll = tot_tok = 0.0
    for i in range(n):
        nll, _ = next_token_nll(model, tokens[i : i + 1])
        mx.eval(nll)
        nlls.append(float(nll.mean()))
        tot_nll += float(nll.sum())
        tot_tok += int(nll.size)
        del nll
        if (i + 1) % 8 == 0:
            release_mlx()
    return float(np.exp(tot_nll / max(tot_tok, 1))), nlls


def quant_eval(tag, alloc, tokens, results, out):
    ckpt = CHECKPOINTS_DIR / f"qwen3-1.7b-{tag}"
    print(f"=== {tag} ===")
    bit_map = {knapsack_key_to_mlx_path(k): int(v) for k, v in alloc.items()}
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
    m, _ = mlx_load(str(ckpt))
    ppl, nlls = per_seq_ppl(m, tokens)
    del m
    release_mlx()
    row = {
        "tag": tag,
        "mb": meta["checkpoint_bytes"] / 1e6,
        "mlx_bpw": meta["mlx_bits_per_weight"],
        "eff_bits_research": None,
        "ppl": ppl,
        "per_seq_nll": nlls,
        "alloc": alloc,
    }
    results["methods"][tag] = row
    save_json(out, results)
    print(f"  mb={row['mb']:.2f} ppl={ppl:.4f}")
    return row


def main():
    items = build_items_from_phase2()
    names = [it["name"] for it in items]
    total_w = sum(it["n_weights"] for it in items)
    target_ebpw = 4.5
    budget_bytes = target_ebpw * total_w / 8.0

    out = RESULTS_DIR / "phase10b_budget_baselines.json"
    results = {
        "model_id": PRIMARY_MODEL,
        "hypothesis": (
            "Under a matched effective-byte budget, knapsack (KL objective) beats "
            "budget-matched random and beats a weight-error proxy knapsack."
        ),
        "target_ebpw": target_ebpw,
        "methods": {},
        "seed": SEED,
    }

    # reference re-eval
    _, tok = mlx_load(str(CHECKPOINTS_DIR / "qwen3-1.7b-uniform-int4"))
    tokens = tokenize_chunks(tok, _load_wikitext_split("test"), EVAL_N, EVAL_LEN, seed=EVAL_SEED)
    del tok
    release_mlx()

    for tag, path in (
        ("uniform_int4", CHECKPOINTS_DIR / "qwen3-1.7b-uniform-int4"),
        ("knapsack_4_5", CHECKPOINTS_DIR / "qwen3-1.7b-knapsack-4.5"),
    ):
        m, _ = mlx_load(str(path))
        ppl, nlls = per_seq_ppl(m, tokens)
        mb = sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / 1e6
        results["methods"][tag] = {"tag": tag, "ppl": ppl, "per_seq_nll": nlls, "mb": mb}
        del m
        release_mlx()
        print(f"ref {tag}: ppl={ppl:.4f} mb={mb:.2f}")

    # budget-matched random
    rand_ppls = []
    for i in range(5):
        alloc = random_alloc(names, (2, 3, 4, 8), target_ebpw, items, seed=SEED + 200 + i)
        eb = total_eff_bits(alloc, items)
        row = quant_eval(f"budget_random_s{i}", alloc, tokens, results, out)
        row["eff_bits_research"] = eb
        results["methods"][f"budget_random_s{i}"] = row
        rand_ppls.append(row["ppl"])
        save_json(out, results)

    # weight-error proxy knapsack: replace kl_by_bits with normalized weight error
    we_items = []
    for it in items:
        we_items.append(
            {
                **it,
                "kl_by_bits": {
                    b: it["we_by_bits"][b] / max(it["n_weights"], 1) for b in it["we_by_bits"]
                },
            }
        )
    we_alloc = solve_knapsack(we_items, budget_bytes, bit_choices=(2, 3, 4, 8))
    row = quant_eval("proxy_we_knapsack", we_alloc, tokens, results, out)
    row["eff_bits_research"] = total_eff_bits(we_alloc, items)
    results["methods"]["proxy_we_knapsack"] = row

    kn = results["methods"]["knapsack_4_5"]["ppl"]
    results["random_summary"] = {
        "ppls": rand_ppls,
        "mean": float(np.mean(rand_ppls)),
        "std": float(np.std(rand_ppls, ddof=1)),
        "min": float(min(rand_ppls)),
        "max": float(max(rand_ppls)),
        "knapsack_ppl": kn,
        "knapsack_better_than_all": all(kn < p for p in rand_ppls),
        "mbs": [results["methods"][f"budget_random_s{i}"]["mb"] for i in range(5)],
    }
    results["summary"] = {
        "knapsack_ppl": kn,
        "knapsack_mb": results["methods"]["knapsack_4_5"]["mb"],
        "u4_ppl": results["methods"]["uniform_int4"]["ppl"],
        "u4_mb": results["methods"]["uniform_int4"]["mb"],
        "best_budget_random_ppl": min(rand_ppls),
        "proxy_we_ppl": results["methods"]["proxy_we_knapsack"]["ppl"],
        "proxy_we_mb": results["methods"]["proxy_we_knapsack"]["mb"],
    }
    save_json(out, results)
    print("SUMMARY", json.dumps(results["summary"], indent=2))
    print("RANDOM", json.dumps(results["random_summary"], indent=2))


if __name__ == "__main__":
    main()
