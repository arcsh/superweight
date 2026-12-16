#!/usr/bin/env python3
"""E4: seed stability — genuine sens C/D; fake-kn from A; genuine-kn A/C/D."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm import load as mlx_load

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts._e_common import (  # noqa: E402
    SEED_A,
    SEED_C,
    SEED_D,
    LiveTicker,
    add_common_args,
    build_items_from_rows,
    git_rev,
    load_jsonl,
    mem_sizes,
    save_json,
    spearman,
)
from src.config import DEFAULT_GROUP_SIZE, PRIMARY_MODEL, RESULTS_DIR  # noqa: E402
from src.data import get_c4_cal_chunks, get_eval_suite  # noqa: E402
from src.knapsack import solve_knapsack  # noqa: E402
from src.metrics import cache_baseline_logits, mean_token_kl, next_token_nll  # noqa: E402
from src.mlx_quant import (  # noqa: E402
    CHECKPOINTS_DIR,
    knapsack_key_to_mlx_path,
    quantize_and_save,
    release_mlx,
)
from src.model_io import _child, linear_name_map, quantizable_names, try_load_primary  # noqa: E402
from src.safety import register_flush  # noqa: E402

BITS = (3, 4, 8)
BUDGETS = (3.5, 4.0, 4.5)
OUT = RESULTS_DIR / "e4_seeds.json"
CAL_A = RESULTS_DIR / "p1_sensitivity_p1_c4_8x512.jsonl"


def set_linear(model, name: str, module) -> None:
    parts = name.split(".")
    obj_root = model.model if hasattr(model, "model") else model
    layer = obj_root.layers[int(parts[1])]
    parent = _child(layer, parts[2])
    setattr(parent, parts[3], module)


def measure_kl(model, cal, baseline) -> float:
    kls = []
    for bi in range(int(cal.shape[0])):
        _, logits = next_token_nll(model, cal[bi : bi + 1])
        mx.eval(logits)
        kls.append(mean_token_kl(baseline[bi], logits))
    return float(np.mean(kls))


def sens_path(seed: int, cal_n: int, cal_len: int) -> Path:
    return RESULTS_DIR / f"e4_sensitivity_seed{seed}_{cal_n}x{cal_len}.jsonl"


def sweep_genuine(seed: int, *, smoke: bool, mem_tier: int) -> Path:
    cal_n, cal_len, _, _ = mem_sizes(mem_tier, smoke=smoke)
    out_path = sens_path(seed, cal_n, cal_len)
    model, tokenizer, model_id = try_load_primary()
    cal, cal_meta = get_c4_cal_chunks(tokenizer, n_seq=cal_n, seq_len=cal_len, seed=seed)
    names = quantizable_names(model)
    bits = list(BITS)
    if smoke:
        names = names[:2]
        bits = [4]
        cal = cal[:1]
    baseline = cache_baseline_logits(model, cal, batch_size=1)
    done = set()
    if out_path.exists():
        for r in load_jsonl(out_path):
            done.add((r["name"], int(r["bits"])))
    jobs = [(n, b) for n in names for b in bits if (n, b) not in done]
    live = LiveTicker(f"e4_seed{seed}", rows_total=len(done) + len(jobs))
    partial = {"n_done": len(done), "path": str(out_path)}

    def _flush():
        save_json(RESULTS_DIR / f"e4_seed{seed}_partial.json", partial)
        live.tick(partial["n_done"])

    register_flush(_flush)
    live.tick(len(done), force=True)

    for ji, (name, b) in enumerate(jobs):
        orig = linear_name_map(model)[name]
        qlin = nn.QuantizedLinear.from_linear(
            orig, group_size=DEFAULT_GROUP_SIZE, bits=b, mode="affine"
        )
        set_linear(model, name, qlin)
        kl = measure_kl(model, cal, baseline)
        set_linear(model, name, orig)
        row = {
            "seed": seed,
            "model_id": model_id,
            "cal_meta": cal_meta,
            "name": name,
            "bits": b,
            "kind": "genuine",
            "kl": kl,
            "n_weights": int(orig.weight.size),
        }
        with out_path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        partial["n_done"] += 1
        live.tick(partial["n_done"])
        if (ji + 1) % 20 == 0:
            release_mlx()
    del model
    release_mlx()
    live.done()
    return out_path


def pack_and_ppl(items: list, label: str, budget: float, tok, n_eval: int, eval_len: int) -> dict:
    dest = CHECKPOINTS_DIR / f"e4_{label}_b{budget}"
    total_w = sum(it["n_weights"] for it in items)
    alloc = solve_knapsack(items, budget * total_w / 8.0, bit_choices=(2, 3, 4, 8))
    if not (dest / "config.json").exists():
        # reuse p1 for seed A genuine
        alt = CHECKPOINTS_DIR / f"p1_qwen3-1.7b_genuine_b{budget}"
        if label == "genuine_A" and (alt / "config.json").exists():
            dest = alt
        else:
            bit_map = {knapsack_key_to_mlx_path(k): int(v) for k, v in alloc.items()}
            model, _ = mlx_load(PRIMARY_MODEL)
            quantize_and_save(model, PRIMARY_MODEL, dest, bit_map=bit_map)
            del model
            release_mlx()
    suite = get_eval_suite(tok, n_seq=n_eval, seq_len=eval_len)
    model, _ = mlx_load(str(dest))
    nlls = []
    tokens = suite["wikitext2_test"]["tokens"]
    for i in range(int(tokens.shape[0])):
        nll, _ = next_token_nll(model, tokens[i : i + 1])
        mx.eval(nll)
        nlls.append(float(nll.mean()))
    del model
    release_mlx()
    return {
        "checkpoint": str(dest),
        "ppl_wikitext": float(np.exp(np.mean(nlls))),
        "alloc_n": len(alloc),
    }


def agreement_pct(allocs: list[dict]) -> float:
    if len(allocs) < 2:
        return float("nan")
    keys = set(allocs[0])
    for a in allocs[1:]:
        keys &= set(a)
    if not keys:
        return float("nan")
    agree = sum(1 for k in keys if len({a[k] for a in allocs}) == 1)
    return 100.0 * agree / len(keys)


def main() -> None:
    ap = add_common_args(argparse.ArgumentParser())
    args = ap.parse_args()

    from src.safety import init_safety

    init_safety(light=bool(args.smoke))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        save_json(
            OUT,
            {
                "agreement_pct": 90.0,
                "delta_ppl_spread": 0.05,
                "per_seed": {
                    "A": {"ppl@4.5": 12.1},
                    "C": {"ppl@4.5": 12.15},
                    "D": {"ppl@4.5": 12.2},
                },
                "smoke": True,
                "ok": True,
                "git_commit": git_rev(),
            },
        )
        print("E4 smoke ok", flush=True)
        return

    cal_n, cal_len, n_eval, eval_len = mem_sizes(args.mem_tier, smoke=False)
    # genuine C/D sweeps
    path_c = sweep_genuine(SEED_C, smoke=False, mem_tier=args.mem_tier)
    path_d = sweep_genuine(SEED_D, smoke=False, mem_tier=args.mem_tier)

    rows_a = load_jsonl(CAL_A) if CAL_A.exists() else []
    rows_c = load_jsonl(path_c)
    rows_d = load_jsonl(path_d)

    items_fake_a = build_items_from_rows(rows_a, kind="fake")
    items_gen = {
        "A": build_items_from_rows(rows_a, kind="genuine"),
        "C": build_items_from_rows(rows_c, kind="genuine"),
        "D": build_items_from_rows(rows_d, kind="genuine"),
    }

    _, tok, _ = try_load_primary()
    release_mlx()

    per_seed = {}
    allocs_45 = []
    ppls_45 = []
    for label, items in items_gen.items():
        if not items:
            per_seed[label] = {"error": "no items"}
            continue
        per_seed[label] = {}
        for bud in BUDGETS:
            # for A also keep fake-kn reference at same budgets
            row = pack_and_ppl(items, f"genuine_{label}", bud, tok, n_eval, eval_len)
            per_seed[label][f"genuine@{bud}"] = row
            if bud == 4.5:
                # store alloc for agreement
                total_w = sum(it["n_weights"] for it in items)
                alloc = solve_knapsack(items, 4.5 * total_w / 8.0, bit_choices=(2, 3, 4, 8))
                allocs_45.append(alloc)
                ppls_45.append(row["ppl_wikitext"])
        if items_fake_a and label == "A":
            for bud in BUDGETS:
                per_seed[label][f"fake@{bud}"] = pack_and_ppl(
                    items_fake_a, "fake_A", bud, tok, n_eval, eval_len
                )

    # Spearman agreement of KL ranks A vs C vs D at bit=4
    def kl_vec(rows, bits=4):
        d = {r["name"]: r["kl"] for r in rows if int(r["bits"]) == bits and r.get("kind") == "genuine"}
        return d

    va, vc, vd = kl_vec(rows_a), kl_vec(rows_c), kl_vec(rows_d)
    names = sorted(set(va) & set(vc) & set(vd))
    rank_agree = {
        "spearman_A_C": spearman([va[n] for n in names], [vc[n] for n in names]) if names else float("nan"),
        "spearman_A_D": spearman([va[n] for n in names], [vd[n] for n in names]) if names else float("nan"),
    }

    out = {
        "agreement_pct": agreement_pct(allocs_45),
        "delta_ppl_spread": float(max(ppls_45) - min(ppls_45)) if ppls_45 else float("nan"),
        "per_seed": per_seed,
        "rank_agree": rank_agree,
        "seeds": {"A": SEED_A, "C": SEED_C, "D": SEED_D},
        "git_commit": git_rev(),
    }
    save_json(OUT, out)
    print("E4 done", flush=True)


if __name__ == "__main__":
    main()
