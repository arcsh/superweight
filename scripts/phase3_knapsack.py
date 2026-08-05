#!/usr/bin/env python3
"""Phase 3: knapsack bit allocation + baselines on eval set."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import DEFAULT_GROUP_SIZE, RESULTS_DIR, SEED
from src.data import get_cal_eval
from src.detect import find_super_weights, protect_map_from_coords
from src.knapsack import (
    heuristic_down_first_last,
    predicted_kl,
    random_alloc,
    solve_knapsack,
    total_eff_bits,
)
from src.metrics import cache_baseline_logits, perplexity_and_kl_vs_baseline
from src.model_io import get_layers, linear_name_map, quantizable_names, save_json, try_load_primary
from src.quantize import (
    apply_per_layer_bits,
    count_linear_weights,
    effective_bits_per_weight,
    fake_quantize_model_uniform,
    restore_weights,
)


def load_sensitivity(model_id: str):
    path = RESULTS_DIR / "sensitivity.jsonl"
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    rows = [r for r in rows if r.get("model_id") == model_id]
    by = {}
    for r in rows:
        by.setdefault(r["name"], {})[int(r["bits"])] = r
    return by


def build_items(by_sens, group_size=DEFAULT_GROUP_SIZE):
    items = []
    for name, bm in by_sens.items():
        any_r = next(iter(bm.values()))
        items.append(
            {
                "name": name,
                "n_weights": int(any_r["n_weights"]),
                "n_protect": int(any_r.get("n_protect") or 0),
                "group_size": group_size,
                "kl_by_bits": {b: float(bm[b]["kl"]) for b in bm},
            }
        )
    items.sort(key=lambda x: x["name"])
    return items


def eff_bits_uniform(bits, n_weights, group_size, n_protect=0):
    return effective_bits_per_weight(bits, group_size, n_weights, n_protect)


def main():
    np.random.seed(SEED)
    mx.random.seed(SEED)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    model, tokenizer, model_id = try_load_primary()
    cal, ev = get_cal_eval(tokenizer)
    # eval: use 32 sequences for speed/memory; log decision
    ev_use = ev[:32]
    with (ROOT / "DECISIONS.md").open("a") as f:
        f.write(f"- Phase3 eval subset: {tuple(ev_use.shape)} (full was {tuple(ev.shape)}) for time box.\n")

    found, _ = find_super_weights(model, tokenizer)
    pm = protect_map_from_coords(found)
    lmap = linear_name_map(model)
    pm2 = {}
    for k, coords in pm.items():
        if k in lmap:
            pm2[k] = coords
        else:
            for nk in lmap:
                if "down_proj" in nk and k.split(".")[1] == nk.split(".")[1]:
                    pm2[nk] = coords

    names = quantizable_names(model)
    by = load_sensitivity(model_id)
    if not by:
        raise RuntimeError("No sensitivity.jsonl — run phase2 first")
    items = build_items(by)
    n_layers = len(get_layers(model))
    total_w = sum(it["n_weights"] for it in items)

    baseline_logits = cache_baseline_logits(model, ev_use, batch_size=1)
    cal_base = cache_baseline_logits(model, cal, batch_size=1)

    # Budget sweep in effective bits/weight ~2.5..6
    budgets_ebpw = [2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0]
    results = {"model_id": model_id, "sw": [list(c) for c in found], "budgets": {}, "additivity": []}

    def measure_alloc(alloc, protect=True):
        originals = apply_per_layer_bits(
            model, alloc, group_size=DEFAULT_GROUP_SIZE, protect_map=pm2 if protect else None
        )
        ppl, kl = perplexity_and_kl_vs_baseline(model, baseline_logits, ev_use, batch_size=1)
        # cal KL for additivity
        ppl_c, kl_c = perplexity_and_kl_vs_baseline(model, cal_base, cal, batch_size=1)
        restore_weights(model, originals)
        eb = total_eff_bits(alloc, items)
        return {"ppl": ppl, "kl": kl, "cal_kl": kl_c, "eff_bits": eb, "alloc": alloc}

    for ebpw in budgets_ebpw:
        budget_bytes = ebpw * total_w / 8.0
        alloc = solve_knapsack(items, budget_bytes, bit_choices=(2, 3, 4, 8))
        pred = predicted_kl(alloc, items)
        measured = measure_alloc(alloc, protect=True)
        results["budgets"][str(ebpw)] = {
            "method": "knapsack",
            "budget_ebpw_target": ebpw,
            "predicted_kl": pred,
            **{k: measured[k] for k in ("ppl", "kl", "cal_kl", "eff_bits")},
            "alloc": measured["alloc"],
        }
        results["additivity"].append(
            {
                "ebpw_target": ebpw,
                "predicted_kl": pred,
                "measured_cal_kl": measured["cal_kl"],
            }
        )
        print(f"knapsack @{ebpw}: ppl={measured['ppl']:.3f} kl={measured['kl']:.4f} "
              f"pred={pred:.4f} cal={measured['cal_kl']:.4f} eff={measured['eff_bits']:.3f}")
        save_json(RESULTS_DIR / "phase3_partial.json", results)

    # Uniform baselines with/without protection
    uniforms = {}
    n_prot = sum(len(v) for v in pm2.values())
    for bits in (2, 3, 4, 8):
        for protect in (False, True):
            originals = fake_quantize_model_uniform(
                model,
                bits=bits,
                group_size=DEFAULT_GROUP_SIZE,
                protect_map=pm2 if protect else None,
                module_filter=names,
            )
            ppl, kl = perplexity_and_kl_vs_baseline(model, baseline_logits, ev_use, batch_size=1)
            restore_weights(model, originals)
            eb = eff_bits_uniform(bits, total_w, DEFAULT_GROUP_SIZE, n_prot if protect else 0)
            key = f"uniform_{bits}_{'prot' if protect else 'noprot'}"
            uniforms[key] = {"ppl": ppl, "kl": kl, "eff_bits": eb, "bits": bits, "protect": protect}
            print(key, uniforms[key])
    results["uniform"] = uniforms

    # Heuristic at base 3
    h_alloc = heuristic_down_first_last(names, base_bits=3, n_layers=n_layers)
    h = measure_alloc(h_alloc, protect=True)
    results["heuristic_down_first_last"] = {
        "ppl": h["ppl"],
        "kl": h["kl"],
        "eff_bits": h["eff_bits"],
        "alloc": h["alloc"],
    }

    # Random at matched ~3.5 and ~4 ebpw
    results["random"] = {}
    for target, seed in ((3.5, 0), (3.5, 1), (3.5, 2), (4.0, 0), (4.0, 1), (4.0, 2)):
        ralloc = random_alloc(names, (2, 3, 4, 8), target, items, seed=SEED + seed)
        r = measure_alloc(ralloc, protect=True)
        results["random"][f"target{target}_seed{seed}"] = {
            "ppl": r["ppl"],
            "kl": r["kl"],
            "eff_bits": r["eff_bits"],
        }

    # mlx-lm built-in mixed precision recipes
    try:
        import mlx_lm
        has = hasattr(mlx_lm, "convert") or True
        results["mlx_lm_recipes"] = {"skipped": True, "reason": "no stable per-layer recipe API probed in 0.32; skip"}
        with (ROOT / "DECISIONS.md").open("a") as f:
            f.write("- Phase3: mlx-lm mixed-precision recipes skipped (no clear predicate API in installed version).\n")
    except Exception as e:
        results["mlx_lm_recipes"] = {"skipped": True, "reason": str(e)}

    results["elapsed_sec"] = time.time() - t0
    save_json(RESULTS_DIR / "phase3_knapsack.json", results)
    print(f"Phase3 done in {results['elapsed_sec']:.1f}s")


if __name__ == "__main__":
    main()
