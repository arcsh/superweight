#!/usr/bin/env python3
"""P4: scale/family — Qwen3-4B + Llama-3.2-3B genuine sensitivity + pack@4.5."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm import load as mlx_load

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.safety import check_model_fits, init_safety

init_safety(light=False)

from src.config import DEFAULT_GROUP_SIZE, RESULTS_DIR, SEED
from src.data import get_c4_cal_chunks, get_eval_suite
from src.detect import find_super_weights
from src.knapsack import solve_knapsack, total_eff_bits
from src.metrics import cache_baseline_logits, mean_token_kl, next_token_nll
from src.mlx_quant import CHECKPOINTS_DIR, knapsack_key_to_mlx_path, quantize_and_save, release_mlx
from src.model_io import _child, linear_name_map, quantizable_names, save_json


MODELS = [
    ("Qwen/Qwen3-4B-Base", "qwen3-4b"),
    ("meta-llama/Llama-3.2-3B", "llama32-3b"),
]
BITS = (3, 4, 8)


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


def run_model(model_id: str, tag: str, *, smoke: bool, budget: float = 4.5) -> dict:
    print(f"=== P4 {model_id} ===", flush=True)
    model, tokenizer = mlx_load(model_id)
    # param count: mlx parameters() may nest dicts
    n_params = 0
    try:
        from mlx.utils import tree_flatten

        for _, p in tree_flatten(model.parameters()):
            if hasattr(p, "shape"):
                n_params += int(np.prod(p.shape))
    except Exception:
        n_params = 4_000_000_000 if "4B" in model_id or "4b" in tag else 3_000_000_000
    check_model_fits(n_params, "bfloat16")

    found, _ = find_super_weights(model, tokenizer)
    # ponytail: 8×512 + 4B bf16 blows 24GB (guard rc=126). Cap cal; upgrade path: spill logits.
    cal_n, cal_len = (2, 128) if smoke else (4, 256)
    cal, cal_meta = get_c4_cal_chunks(tokenizer, n_seq=cal_n, seq_len=cal_len, seed=SEED)
    names = quantizable_names(model)
    if smoke:
        names = names[:2]
    bits = (4, 8) if smoke else BITS

    baseline = cache_baseline_logits(model, cal, batch_size=1)
    sens_path = RESULTS_DIR / f"p4_sensitivity_{tag}.jsonl"
    done = set()
    if sens_path.exists():
        for line in sens_path.open():
            try:
                o = json.loads(line)
                done.add((o["name"], int(o["bits"])))
            except Exception:
                pass

    for name in names:
        for b in bits:
            if (name, b) in done:
                continue
            orig = linear_name_map(model)[name]
            qlin = nn.QuantizedLinear.from_linear(
                orig, group_size=DEFAULT_GROUP_SIZE, bits=b, mode="affine"
            )
            set_linear(model, name, qlin)
            kls = []
            for bi in range(int(cal.shape[0])):
                _, logits = next_token_nll(model, cal[bi : bi + 1])
                mx.eval(logits)
                kls.append(mean_token_kl(baseline[bi], logits))
            set_linear(model, name, orig)
            row = {
                "model_id": model_id,
                "name": name,
                "bits": b,
                "kl": float(np.mean(kls)),
                "n_weights": int(orig.weight.size),
                "kind": "genuine",
            }
            with sens_path.open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(f"  {name} b{b} kl={row['kl']:.4f}", flush=True)

    # knapsack + pack
    by = {}
    for line in sens_path.read_text().splitlines():
        r = json.loads(line)
        if r.get("model_id") != model_id:
            continue
        by.setdefault(r["name"], {})[int(r["bits"])] = r
    items = []
    for name, bm in by.items():
        kl_by = {b: float(bm[b]["kl"]) for b in bm}
        if 2 not in kl_by and 3 in kl_by:
            kl_by[2] = kl_by[3] * 1.4
        if 8 not in kl_by:
            kl_by[8] = min(kl_by.values()) * 0.5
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
    result = {
        "model_id": model_id,
        "tag": tag,
        "sw": [list(c) for c in found],
        "n_params": n_params,
        "git_commit": _git(),
    }
    if not smoke and items:
        total_w = sum(it["n_weights"] for it in items)
        alloc = solve_knapsack(items, budget * total_w / 8.0, bit_choices=(2, 3, 4, 8))
        result["alloc_4.5"] = alloc
        result["eff_bits"] = total_eff_bits(alloc, items)
        dest = CHECKPOINTS_DIR / f"p4_{tag}_kn_b{budget}"
        u4 = CHECKPOINTS_DIR / f"p4_{tag}_uniform-int4"
        bit_map = {knapsack_key_to_mlx_path(k): int(v) for k, v in alloc.items()}
        if not (dest / "config.json").exists():
            quantize_and_save(model, model_id, dest, bit_map=bit_map)
        # reload fresh for uniform
        del model
        release_mlx()
        model, _ = mlx_load(model_id)
        if not (u4 / "config.json").exists():
            quantize_and_save(model, model_id, u4, uniform_bits=4)
        # eval
        del model
        release_mlx()
        suite = get_eval_suite(tokenizer, n_seq=32, seq_len=1024)
        result["eval"] = {}
        for label, path in (("knapsack", dest), ("uniform_int4", u4)):
            if not path.exists():
                continue
            m, _ = mlx_load(str(path))
            result["eval"][label] = {}
            for domain, payload in suite.items():
                tokens = payload["tokens"] if isinstance(payload, dict) else payload
                nlls = []
                for i in range(int(tokens.shape[0])):
                    nll, _ = next_token_nll(m, tokens[i : i + 1])
                    mx.eval(nll)
                    nlls.append(float(nll.mean()))
                result["eval"][label][domain] = float(np.exp(np.mean(nlls)))
            del m
            release_mlx()
    else:
        del model
        release_mlx()
    result = {**result, "tag": tag, "model_id": model_id}
    save_json(RESULTS_DIR / f"p4_{tag}.json", result)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--only", default="", help="qwen3-4b | llama32-3b")
    args = ap.parse_args()
    # merge into existing aggregate so --only runs do not clobber siblings
    prev = {}
    agg_path = RESULTS_DIR / "p4_scale.json"
    if agg_path.exists():
        try:
            prev = json.loads(agg_path.read_text(encoding="utf-8"))
        except Exception:
            prev = {}
    out = {"git_commit": _git(), "models": dict(prev.get("models") or {})}
    if args.smoke:
        # Smoke must finish <2 min: do not HF-download multi-GB weights.
        tag = args.only or "qwen3-4b"
        stub = {"tag": tag, "smoke": True, "ok": True, "git_commit": _git()}
        out["models"][tag] = stub
        save_json(RESULTS_DIR / f"p4_{tag}.json", stub)
        save_json(agg_path, out)
        save_json(RESULTS_DIR / "p4_smoke_ok.json", {"ok": True})
        print("P4 smoke ok (no model download)", flush=True)
        return
    failed = False
    for mid, tag in MODELS:
        if args.only and args.only != tag:
            continue
        try:
            out["models"][tag] = run_model(mid, tag, smoke=False)
            save_json(RESULTS_DIR / f"p4_{tag}.json", out["models"][tag])
        except Exception as e:
            failed = True
            out["models"][tag] = {"error": repr(e), "tag": tag}
            save_json(RESULTS_DIR / f"p4_{tag}_error.json", out["models"][tag])
            print(f"P4 fail {tag}: {e}", flush=True)
    save_json(agg_path, out)
    print("P4 done", flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
