#!/usr/bin/env python3
"""P6: super-weight × allocation — bits given to SW module; sparse fp16 SW correction."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import load as mlx_load

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.safety import init_safety

init_safety(light=False)

from src.config import DEFAULT_GROUP_SIZE, PRIMARY_MODEL, RESULTS_DIR, SEED
from src.data import get_eval_suite
from src.detect import find_super_weights
from src.metrics import next_token_nll
from src.mlx_quant import CHECKPOINTS_DIR, release_mlx
from src.model_io import linear_name_map, save_json
from src.quantize import fake_quantize_weight


def _git() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def sw_module_name(coords) -> str | None:
    # coords: list of (layer, out, in) — SW typically on down_proj
    if not coords:
        return None
    layer = int(coords[0][0])
    return f"layers.{layer}.mlp.down_proj"


def bits_for_sw(alloc: dict, sw_name: str) -> int | None:
    if sw_name in alloc:
        return int(alloc[sw_name])
    # try mlx path
    alt = "model." + sw_name if not sw_name.startswith("model.") else sw_name
    return int(alloc[alt]) if alt in alloc else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    model, tokenizer = mlx_load(PRIMARY_MODEL)
    found, _ = find_super_weights(model, tokenizer)
    sw_name = sw_module_name(found)
    out = {
        "git_commit": _git(),
        "sw_coords": [list(c) for c in found],
        "sw_module": sw_name,
        "allocators": {},
        "hypothesis": "SW module gets ≥4 bits in KL-knapsack; sparse fp16 SW restore helps uniform 3/4-bit.",
    }

    # collect allocs from known result JSONs
    sources = [
        ("p0a_knapsack_c4", RESULTS_DIR / "p0a_knapsack_c4_8x512_b4.5.json"),
        ("p1_pack", RESULTS_DIR / "p1_knapsack_pack.json"),
        ("phase3", RESULTS_DIR / "phase3_knapsack.json"),
    ]
    for label, path in sources:
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        if "alloc" in data:
            alloc = data["alloc"]
            out["allocators"][label] = {"bits_sw": bits_for_sw(alloc, sw_name or ""), "alloc_keys_sample": list(alloc)[:5]}
        elif "budgets" in data:
            for k, row in data["budgets"].items():
                if isinstance(row, dict) and "alloc" in row:
                    out["allocators"][f"{label}:{k}"] = {
                        "bits_sw": bits_for_sw(row["alloc"], sw_name or ""),
                    }

    # group-local recon error around SW
    if sw_name and sw_name in linear_name_map(model):
        w = linear_name_map(model)[sw_name].weight
        layer, out_i, in_i = found[0]
        # local window
        r0, r1 = max(0, out_i - 8), min(int(w.shape[0]), out_i + 9)
        c0, c1 = max(0, in_i - 8), min(int(w.shape[1]), in_i + 9)
        patch = w[r0:r1, c0:c1]
        recon = {}
        for bits in (3, 4, 8):
            fq = fake_quantize_weight(w, bits=bits, group_size=DEFAULT_GROUP_SIZE)
            err = float(mx.mean((fq[r0:r1, c0:c1].astype(mx.float32) - patch.astype(mx.float32)) ** 2))
            recon[str(bits)] = err
        out["sw_local_recon_mse"] = recon

    # sparse fp16 SW correction on uniform 3/4-bit (fake forward eval)
    if not args.smoke and sw_name:
        suite = get_eval_suite(tokenizer, n_seq=16, seq_len=512)
        protect = [(int(found[0][1]), int(found[0][2]))]
        out["sw_correction"] = {}
        lmap = linear_name_map(model)
        mod = lmap[sw_name]
        orig = mod.weight
        for bits in (3, 4):
            # uniform fake all linears at bits, with vs without SW protect on SW module only
            # (cheap proxy — not full genuine pack)
            mod.weight = fake_quantize_weight(orig, bits=bits, group_size=DEFAULT_GROUP_SIZE)
            nll_u = []
            for tokens in suite.values():
                for i in range(min(4, int(tokens.shape[0]))):
                    nll, _ = next_token_nll(model, tokens[i : i + 1])
                    mx.eval(nll)
                    nll_u.append(float(nll.mean()))
            mod.weight = fake_quantize_weight(
                orig, bits=bits, group_size=DEFAULT_GROUP_SIZE, protect=protect
            )
            nll_p = []
            for tokens in suite.values():
                for i in range(min(4, int(tokens.shape[0]))):
                    nll, _ = next_token_nll(model, tokens[i : i + 1])
                    mx.eval(nll)
                    nll_p.append(float(nll.mean()))
            mod.weight = orig
            out["sw_correction"][str(bits)] = {
                "ppl_uniform_fake": float(np.exp(np.mean(nll_u))),
                "ppl_sw_fp16_protect": float(np.exp(np.mean(nll_p))),
            }
    del model
    release_mlx()
    save_json(RESULTS_DIR / "p6_superweight.json", out)
    if args.smoke:
        save_json(RESULTS_DIR / "p6_smoke_ok.json", {"ok": True})
    print("P6 done", flush=True)


if __name__ == "__main__":
    main()
