#!/usr/bin/env python3
"""P2: non-additivity + restricted iterative re-linearization @ ~4.0 bpw."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm import load as mlx_load

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.safety import init_safety

init_safety(light=False)

from src.config import DEFAULT_GROUP_SIZE, PRIMARY_MODEL, RESULTS_DIR, SEED
from src.data import get_c4_cal_chunks, get_eval_suite
from src.knapsack import solve_knapsack, total_eff_bits
from src.metrics import cache_baseline_logits, mean_token_kl, next_token_nll
from src.mlx_quant import CHECKPOINTS_DIR, knapsack_key_to_mlx_path, quantize_and_save, release_mlx
from src.model_io import _child, linear_name_map, quantizable_names, save_json


def _git() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def set_linear(model, name, module):
    parts = name.split(".")
    obj_root = model.model if hasattr(model, "model") else model
    layer = obj_root.layers[int(parts[1])]
    parent = _child(layer, parts[2])
    attr = parts[3]
    setattr(parent, attr, module)


def load_p1_genuine_items(tag: str = "p1_c4_8x512"):
    path = RESULTS_DIR / f"p1_sensitivity_{tag}.jsonl"
    by = {}
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if r.get("tag") != tag or r.get("kind") != "genuine":
                continue
            by.setdefault(r["name"], {})[int(r["bits"])] = r
    if not by:
        # fallback: p0a fake sensitivity (smoke / early)
        alt = RESULTS_DIR / "sensitivity_c4_8x512.jsonl"
        if alt.exists():
            for line in alt.read_text().splitlines():
                r = json.loads(line)
                by.setdefault(r["name"], {})[int(r["bits"])] = r
    items = []
    for name, bm in by.items():
        kl_by = {b: float(bm[b]["kl"]) for b in bm}
        for need, src, mul in ((2, 3, 1.4), (8, 4, 0.5)):
            if need not in kl_by and src in kl_by:
                kl_by[need] = kl_by[src] * mul
        if 4 not in kl_by and 3 in kl_by:
            kl_by[4] = kl_by[3]
        items.append(
            {
                "name": name,
                "n_weights": int(next(iter(bm.values()))["n_weights"]),
                "n_protect": 0,
                "group_size": DEFAULT_GROUP_SIZE,
                "kl_by_bits": kl_by,
            }
        )
    return items


def predicted_vs_joint(model, cal, baseline, alloc: dict) -> dict:
    """Sum of per-module KLs at chosen bits vs joint KL with all modules quantized."""
    lmap = linear_name_map(model)
    pred = 0.0
    # use stored sensitivity if available — approximate from single-module
    # Joint: quantize all according to alloc
    originals = {}
    for name, bits in alloc.items():
        if name not in lmap:
            continue
        originals[name] = lmap[name]
        set_linear(
            model,
            name,
            nn.QuantizedLinear.from_linear(
                lmap[name], group_size=DEFAULT_GROUP_SIZE, bits=int(bits), mode="affine"
            ),
        )
    kls = []
    for bi in range(int(cal.shape[0])):
        _, logits = next_token_nll(model, cal[bi : bi + 1])
        mx.eval(logits)
        kls.append(mean_token_kl(baseline[bi], logits))
    joint = float(np.mean(kls))
    for name, mod in originals.items():
        set_linear(model, name, mod)
    return {"joint_kl": joint, "n_modules": len(originals)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--budget", type=float, default=4.0)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--boundary", type=int, default=40)
    args = ap.parse_args()

    items = load_p1_genuine_items()
    if args.smoke:
        items = items[:6]
    total_w = sum(it["n_weights"] for it in items)
    budget_bytes = args.budget * total_w / 8.0
    alloc0 = solve_knapsack(items, budget_bytes, bit_choices=(2, 3, 4, 8))
    eb0 = total_eff_bits(alloc0, items)

    model, tokenizer = mlx_load(PRIMARY_MODEL)
    cal_n, cal_len = (1, 128) if args.smoke else (8, 512)
    cal, _ = get_c4_cal_chunks(tokenizer, n_seq=cal_n, seq_len=cal_len, seed=SEED)
    baseline = cache_baseline_logits(model, cal, batch_size=1)

    # predicted = sum selected bit KLs from items
    kl_maps = {it["name"]: it["kl_by_bits"] for it in items}
    pred_sum = float(sum(kl_maps[n][b] for n, b in alloc0.items() if n in kl_maps and b in kl_maps[n]))
    joint = predicted_vs_joint(model, cal, baseline, alloc0)

    out = {
        "git_commit": _git(),
        "budget": args.budget,
        "eff_bits_0": eb0,
        "predicted_sum_kl": pred_sum,
        "joint": joint,
        "additivity_gap": joint["joint_kl"] - pred_sum,
        "rounds": [],
        "hypothesis": "Re-linearizing ±1-bit marginals near decision boundary reduces joint KL vs one-shot MCKP.",
        "success": "Relin alloc beats P1 genuine@4.0 on WikiText size-matched, or gap documented.",
    }

    alloc = dict(alloc0)
    bit_choices = (2, 3, 4, 8)
    for rnd in range(args.rounds if not args.smoke else 1):
        # decision-boundary modules: those where adjacent bit KL delta closest to median cost tradeoff
        # proxy: modules whose chosen bit is 3 or 4 (interior)
        boundary = [n for n, b in alloc.items() if b in (3, 4)]
        boundary = boundary[: args.boundary]
        # re-measure conditional ±1-bit marginal KL inside quantized model
        # hold all others at alloc; flip one module
        originals = {}
        lmap = linear_name_map(model)
        for name, bits in alloc.items():
            if name not in lmap:
                continue
            originals[name] = lmap[name]
            set_linear(
                model,
                name,
                nn.QuantizedLinear.from_linear(
                    lmap[name], group_size=DEFAULT_GROUP_SIZE, bits=int(bits), mode="affine"
                ),
            )
        # refresh map after swaps
        new_kl = {n: dict(kl_maps.get(n, {})) for n in alloc}
        for name in boundary:
            if name not in originals:
                continue
            cur_b = int(alloc[name])
            for nb in bit_choices:
                if nb == cur_b:
                    continue
                # swap only this module
                set_linear(
                    model,
                    name,
                    nn.QuantizedLinear.from_linear(
                        originals[name], group_size=DEFAULT_GROUP_SIZE, bits=nb, mode="affine"
                    ),
                )
                kls = []
                for bi in range(int(cal.shape[0])):
                    _, logits = next_token_nll(model, cal[bi : bi + 1])
                    mx.eval(logits)
                    kls.append(mean_token_kl(baseline[bi], logits))
                # store marginal joint KL as stand-in for conditional kl_by_bits[nb]
                new_kl[name][nb] = float(np.mean(kls))
                # restore current bit
                set_linear(
                    model,
                    name,
                    nn.QuantizedLinear.from_linear(
                        originals[name],
                        group_size=DEFAULT_GROUP_SIZE,
                        bits=cur_b,
                        mode="affine",
                    ),
                )
        # restore full fp linears
        for name, mod in originals.items():
            set_linear(model, name, mod)

        # rebuild items with updated kl maps for boundary modules
        items2 = []
        for it in items:
            kl_by = dict(it["kl_by_bits"])
            if it["name"] in new_kl:
                kl_by.update(new_kl[it["name"]])
            items2.append({**it, "kl_by_bits": kl_by})
        alloc = solve_knapsack(items2, budget_bytes, bit_choices=bit_choices)
        eb = total_eff_bits(alloc, items2)
        out["rounds"].append(
            {
                "round": rnd + 1,
                "n_boundary": len(boundary),
                "eff_bits": eb,
                "n_bit_changes": sum(1 for k in alloc if alloc0.get(k) != alloc.get(k)),
            }
        )
        items = items2

    out["final_alloc"] = alloc
    # Persist additivity before optional pack/eval (eval must not erase core result).
    save_json(RESULTS_DIR / "p2_relin.json", out)

    # pack + eval vs P1 genuine@4.0 if present
    if not args.smoke:
        try:
            dest = CHECKPOINTS_DIR / "p2_qwen3-1.7b_relin_b4.0"
            bit_map = {knapsack_key_to_mlx_path(k): int(v) for k, v in alloc.items()}
            if not (dest / "config.json").exists():
                quantize_and_save(model, PRIMARY_MODEL, dest, bit_map=bit_map)
            del model
            release_mlx()
            _m, tokenizer = mlx_load(PRIMARY_MODEL)
            del _m
            release_mlx()
            suite = get_eval_suite(tokenizer, n_seq=32, seq_len=1024)
            out["eval"] = {}
            for label, path in (
                ("relin", dest),
                ("p1_genuine_4.0", CHECKPOINTS_DIR / "p1_qwen3-1.7b_genuine_b4.0"),
                ("uniform", CHECKPOINTS_DIR / "qwen3-1.7b-uniform-int4"),
            ):
                if not Path(path).exists():
                    continue
                m, _ = mlx_load(str(path))
                out["eval"][label] = {}
                for domain, payload in suite.items():
                    tokens = (
                        payload["tokens"]
                        if isinstance(payload, dict) and "tokens" in payload
                        else payload
                    )
                    nlls = []
                    for i in range(int(tokens.shape[0])):
                        nll, _ = next_token_nll(m, tokens[i : i + 1])
                        mx.eval(nll)
                        nlls.append(float(nll.mean()))
                    out["eval"][label][domain] = float(np.exp(np.mean(nlls)))
                del m
                release_mlx()
            save_json(RESULTS_DIR / "p2_relin.json", out)
        except Exception as e:
            out["eval_error"] = repr(e)
            save_json(RESULTS_DIR / "p2_relin.json", out)
            print(f"P2 eval failed (additivity kept): {e}", flush=True)
    else:
        try:
            del model
        except Exception:
            pass
        release_mlx()
    if args.smoke:
        save_json(RESULTS_DIR / "p2_smoke_ok.json", {"ok": True})
    print("P2 done", flush=True)


if __name__ == "__main__":
    main()
