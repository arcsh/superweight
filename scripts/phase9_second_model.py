#!/usr/bin/env python3
"""Phase 9: second-architecture genuine MLX knapsack vs uniform INT4.

Pipeline: load → sensitivity (fake) → knapsack@4.5 → genuine quant → matched eval.
Default model: HuggingFaceTB/SmolLM2-360M (different family, fits 24GB easily).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mlx_lm import load as mlx_load

from src.config import (
    BIT_WIDTHS,
    CAL_N_SEQ,
    CAL_SEQ_LEN,
    DEFAULT_GROUP_SIZE,
    RESULTS_DIR,
    SECONDARY_MODEL,
    SEED,
)
from src.data import get_cal_eval, tokenize_chunks, _load_wikitext_split
from src.knapsack import predicted_kl, solve_knapsack, total_eff_bits
from src.metrics import cache_baseline_logits, mean_token_kl, next_token_nll, perplexity
from src.mlx_quant import (
    CHECKPOINTS_DIR,
    knapsack_key_to_mlx_path,
    quantize_and_save,
    release_mlx,
    verify_quantized_storage,
)
from src.model_io import (
    append_jsonl,
    get_layers,
    linear_name_map,
    quantizable_names,
    save_json,
)
from src.proxies import weight_error_sq
from src.quantize import fake_quantize_weight, restore_weights

EVAL_N = 32
EVAL_LEN = 1024
EVAL_SEED = SEED + 1


def slug(model_id: str) -> str:
    return model_id.split("/")[-1].lower().replace(".", "")


def sensitivity_path(model_id: str) -> Path:
    return RESULTS_DIR / f"sensitivity_{slug(model_id)}.jsonl"


def load_done(path: Path) -> set:
    done = set()
    if not path.exists():
        return done
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        o = json.loads(line)
        done.add((o["name"], int(o["bits"])))
    return done


def run_sensitivity(model, tokenizer, model_id: str, out: Path) -> None:
    """Per-module KL + weight-error proxy on calibration set. Resumable JSONL."""
    cal, _ = get_cal_eval(tokenizer)
    # smaller models: use full cal
    names = quantizable_names(model)
    lmap = linear_name_map(model)
    done = load_done(out)
    print(f"sensitivity: {len(names)} modules × {BIT_WIDTHS}; done={len(done)}")
    baseline = cache_baseline_logits(model, cal, batch_size=1)

    for name in names:
        mod = lmap[name]
        w = mod.weight
        n_w = int(np.prod(w.shape))
        for bits in BIT_WIDTHS:
            if (name, bits) in done:
                continue
            from src.quantize import apply_per_layer_bits

            originals = apply_per_layer_bits(
                model, {name: bits}, group_size=DEFAULT_GROUP_SIZE, protect_map=None
            )
            # KL vs baseline
            total_kl = 0.0
            n = int(cal.shape[0])
            for i in range(n):
                batch = cal[i : i + 1]
                _, logits = next_token_nll(model, batch)
                mx.eval(logits)
                total_kl += mean_token_kl(baseline[i], logits)
                del logits
            restore_weights(model, originals)
            we = weight_error_sq(w, bits, DEFAULT_GROUP_SIZE)
            row = {
                "model_id": model_id,
                "name": name,
                "bits": bits,
                "kl": total_kl / max(n, 1),
                "weight_err": we,
                "n_weights": n_w,
                "n_protect": 0,
            }
            append_jsonl(out, row)
            done.add((name, bits))
            print(f"  {name} @{bits}: kl={row['kl']:.5f}")
            release_mlx()


def build_items(by_sens: Dict, group_size=DEFAULT_GROUP_SIZE) -> List[dict]:
    items = []
    for name, bm in by_sens.items():
        any_r = next(iter(bm.values()))
        items.append(
            {
                "name": name,
                "n_weights": int(any_r["n_weights"]),
                "n_protect": 0,
                "group_size": group_size,
                "kl_by_bits": {b: float(bm[b]["kl"]) for b in bm},
            }
        )
    items.sort(key=lambda x: x["name"])
    return items


def load_sens(path: Path, model_id: str) -> Dict:
    by = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("model_id") != model_id:
            continue
        by.setdefault(r["name"], {})[int(r["bits"])] = r
    return by


def per_seq_nll_ppl(model, tokens) -> Dict[str, Any]:
    n = int(tokens.shape[0])
    nlls = []
    total_nll = 0.0
    total_tok = 0
    for i in range(n):
        batch = tokens[i : i + 1]
        nll, _ = next_token_nll(model, batch)
        mx.eval(nll)
        nlls.append(float(nll.mean()))
        total_nll += float(nll.sum())
        total_tok += int(nll.size)
        del nll
        if (i + 1) % 8 == 0:
            release_mlx()
    return {
        "ppl": float(np.exp(total_nll / max(total_tok, 1))),
        "mean_nll": float(np.mean(nlls)),
        "per_seq_nll": nlls,
    }


def bootstrap_delta(a, b, n_boot=2000, seed=12345):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    d0 = float(np.exp(a.mean()) - np.exp(b.mean()))
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(a), size=len(a))
        boots.append(float(np.exp(a[idx].mean()) - np.exp(b[idx].mean())))
    boots = np.array(boots)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "delta_ppl": d0,
        "ci95": [float(lo), float(hi)],
        "p_le_0": float(np.mean(boots <= 0)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=SECONDARY_MODEL)
    ap.add_argument("--skip-sensitivity", action="store_true")
    ap.add_argument("--skip-quant", action="store_true")
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--sanity", action="store_true", help="tiny cal/eval smoke")
    args = ap.parse_args()

    model_id = args.model
    tag = slug(model_id)
    out_json = RESULTS_DIR / f"phase9_{tag}.json"
    sens_path = sensitivity_path(model_id)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)

    results: Dict[str, Any] = {
        "model_id": model_id,
        "hypothesis": (
            "Sensitivity-guided knapsack@4.5 beats uniform INT4 on a second, "
            "architecturally different model under genuine MLX quantization."
        ),
        "seed": SEED,
        "stages": {},
    }
    t0 = time.time()

    print(f"=== Load {model_id} ===")
    model, tokenizer = mlx_load(model_id)
    n_layers = len(get_layers(model))
    names = quantizable_names(model)
    results["n_layers"] = n_layers
    results["n_modules"] = len(names)
    print(f"layers={n_layers} modules={len(names)}")

    # --- sensitivity ---
    if not args.skip_sensitivity:
        print("=== Sensitivity ===")
        run_sensitivity(model, tokenizer, model_id, sens_path)
        results["stages"]["sensitivity"] = {"path": str(sens_path), "ok": True}
        save_json(out_json, results)

    by = load_sens(sens_path, model_id)
    if not by:
        raise SystemExit(f"empty sensitivity at {sens_path}")
    items = build_items(by)
    total_w = sum(it["n_weights"] for it in items)
    budget_bytes = 4.5 * total_w / 8.0
    alloc = solve_knapsack(items, budget_bytes, bit_choices=(2, 3, 4, 8))
    results["knapsack"] = {
        "budget_ebpw": 4.5,
        "eff_bits": total_eff_bits(alloc, items),
        "predicted_kl": predicted_kl(alloc, items),
        "alloc": alloc,
        "bit_hist": {str(b): sum(1 for v in alloc.values() if v == b) for b in (2, 3, 4, 8)},
    }
    print(
        f"knapsack@4.5 eff={results['knapsack']['eff_bits']:.3f} "
        f"pred_kl={results['knapsack']['predicted_kl']:.4f} "
        f"hist={results['knapsack']['bit_hist']}"
    )
    save_json(out_json, results)

    # free research model before genuine quant rebuilds
    del model
    release_mlx()

    bit_map = {knapsack_key_to_mlx_path(k): int(v) for k, v in alloc.items()}
    ckpt_u4 = CHECKPOINTS_DIR / f"{tag}-uniform-int4"
    ckpt_kn = CHECKPOINTS_DIR / f"{tag}-knapsack-4.5"
    ckpt_u3 = CHECKPOINTS_DIR / f"{tag}-uniform-int3"

    if not args.skip_quant:
        print("=== Genuine quant uniform INT4 ===")
        m, _ = mlx_load(model_id)
        meta_u4 = quantize_and_save(
            m, model_id, ckpt_u4, uniform_bits=4, group_size=DEFAULT_GROUP_SIZE, embed_bits=4
        )
        del m
        release_mlx()
        print(f"  u4 {meta_u4['checkpoint_bytes']/1e6:.1f}MB bpw={meta_u4['mlx_bits_per_weight']:.3f}")

        print("=== Genuine quant knapsack ===")
        m, _ = mlx_load(model_id)
        meta_kn = quantize_and_save(
            m,
            model_id,
            ckpt_kn,
            bit_map=bit_map,
            group_size=DEFAULT_GROUP_SIZE,
            embed_bits=4,
            default_bits=4,
        )
        del m
        release_mlx()
        print(f"  kn {meta_kn['checkpoint_bytes']/1e6:.1f}MB bpw={meta_kn['mlx_bits_per_weight']:.3f}")

        print("=== Genuine quant uniform INT3 ===")
        m, _ = mlx_load(model_id)
        meta_u3 = quantize_and_save(
            m, model_id, ckpt_u3, uniform_bits=3, group_size=DEFAULT_GROUP_SIZE, embed_bits=3
        )
        del m
        release_mlx()
        print(f"  u3 {meta_u3['checkpoint_bytes']/1e6:.1f}MB bpw={meta_u3['mlx_bits_per_weight']:.3f}")

        results["checkpoints"] = {
            "uniform_int4": {
                "path": str(ckpt_u4),
                "mb": meta_u4["checkpoint_bytes"] / 1e6,
                "mlx_bpw": meta_u4["mlx_bits_per_weight"],
                "verify": meta_u4,
            },
            "knapsack_4_5": {
                "path": str(ckpt_kn),
                "mb": meta_kn["checkpoint_bytes"] / 1e6,
                "mlx_bpw": meta_kn["mlx_bits_per_weight"],
                "verify": meta_kn,
            },
            "uniform_int3": {
                "path": str(ckpt_u3),
                "mb": meta_u3["checkpoint_bytes"] / 1e6,
                "mlx_bpw": meta_u3["mlx_bits_per_weight"],
                "verify": meta_u3,
            },
        }
        # size match check
        results["size_match"] = {
            "u4_mb": results["checkpoints"]["uniform_int4"]["mb"],
            "kn_mb": results["checkpoints"]["knapsack_4_5"]["mb"],
            "rel_diff": abs(
                results["checkpoints"]["uniform_int4"]["mb"]
                - results["checkpoints"]["knapsack_4_5"]["mb"]
            )
            / max(results["checkpoints"]["uniform_int4"]["mb"], 1e-9),
        }
        save_json(out_json, results)

    if args.skip_eval:
        results["elapsed_sec"] = time.time() - t0
        save_json(out_json, results)
        print(f"Wrote {out_json} (eval skipped)")
        return

    print("=== Eval (matched tokens) ===")
    n_eval = 8 if args.sanity else EVAL_N
    # tokenizer from ckpt
    _, tok = mlx_load(str(ckpt_u4))
    test = _load_wikitext_split("test")
    tokens = tokenize_chunks(tok, test, n_eval, EVAL_LEN, seed=EVAL_SEED)
    del tok
    release_mlx()

    methods = {}
    for tag_m, path in (
        ("fp16", model_id),
        ("uniform_int4", str(ckpt_u4)),
        ("knapsack_4_5", str(ckpt_kn)),
        ("uniform_int3", str(ckpt_u3)),
    ):
        print(f"  eval {tag_m}...")
        m, _ = mlx_load(path)
        mx.eval(m.parameters())
        q = per_seq_nll_ppl(m, tokens)
        if tag_m != "fp16":
            q["storage"] = verify_quantized_storage(m)
        methods[tag_m] = q
        print(f"    ppl={q['ppl']:.4f}")
        del m
        release_mlx()
        save_json(out_json, {**results, "methods": methods})

    results["methods"] = methods
    results["eval"] = {"n": n_eval, "seq_len": EVAL_LEN, "seed": EVAL_SEED}
    results["comparison"] = bootstrap_delta(
        methods["uniform_int4"]["per_seq_nll"],
        methods["knapsack_4_5"]["per_seq_nll"],
    )
    results["summary"] = {
        "fp16_ppl": methods["fp16"]["ppl"],
        "u4_ppl": methods["uniform_int4"]["ppl"],
        "kn_ppl": methods["knapsack_4_5"]["ppl"],
        "u3_ppl": methods["uniform_int3"]["ppl"],
        "delta_ppl_u4_minus_kn": methods["uniform_int4"]["ppl"] - methods["knapsack_4_5"]["ppl"],
        "delta_ci95": results["comparison"]["ci95"],
        "u4_mb": results.get("checkpoints", {}).get("uniform_int4", {}).get("mb"),
        "kn_mb": results.get("checkpoints", {}).get("knapsack_4_5", {}).get("mb"),
    }
    results["elapsed_sec"] = time.time() - t0
    save_json(out_json, results)
    print("SUMMARY:", json.dumps(results["summary"], indent=2))
    print(f"Wrote {out_json}")


if __name__ == "__main__":
    main()
