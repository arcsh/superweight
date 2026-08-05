#!/usr/bin/env python3
"""Phase 1: super-weight hunt, validation, ablations, quant interaction."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import (
    DEFAULT_GROUP_SIZE,
    GENERATION_MAX_TOKENS,
    GENERATION_PROMPT,
    OLMO_PUBLISHED_SW,
    RESULTS_DIR,
    SEED,
    VALIDATION_MODEL,
)
from src.data import get_cal_eval
from src.detect import (
    detect_transformers_cpu,
    find_super_weights,
    get_sw_value,
    protect_map_from_coords,
    restore_sw,
    scan_down_proj_spikes,
    set_sw_value,
    zero_sw,
)
from src.metrics import (
    cache_baseline_logits,
    greedy_generate,
    perplexity,
    perplexity_and_kl_vs_baseline,
)
from src.model_io import (
    get_down_proj,
    get_layers,
    linear_name_map,
    quantizable_names,
    save_json,
    try_load_primary,
    try_load_validation,
)
from src.quantize import fake_quantize_model_uniform, restore_weights


def largest_non_sw(model, coords, k):
    """Return k largest-magnitude weight coords that are NOT super weights, across down_projs."""
    sw_set = set(coords)
    cands = []
    layers = get_layers(model)
    for li, layer in enumerate(layers):
        lin, _ = get_down_proj(layer)
        w = np.array(lin.weight.astype(mx.float32))
        flat = np.abs(w).reshape(-1)
        # top few per layer to keep cheap
        top = min(50, flat.size)
        idx = np.argpartition(flat, -top)[-top:]
        for fi in idx:
            r, c = divmod(int(fi), w.shape[1])
            if (li, r, c) not in sw_set:
                cands.append((float(flat[fi]), li, r, c))
    cands.sort(reverse=True)
    return [(li, r, c) for _, li, r, c in cands[:k]]


def random_weights(model, k, seed=SEED):
    rng = np.random.default_rng(seed)
    layers = get_layers(model)
    out = []
    for _ in range(k):
        li = int(rng.integers(0, len(layers)))
        lin, _ = get_down_proj(layers[li])
        w = lin.weight
        r = int(rng.integers(0, int(w.shape[0])))
        c = int(rng.integers(0, int(w.shape[1])))
        out.append((li, r, c))
    return out


def eval_ablation(model, tokenizer, name, coords, baseline_logits, ev, protect_restore=None):
    saved = zero_sw(model, coords)
    # optional SA restore — skip if not feasible (needs activation injection)
    gens = []
    try:
        gens = [
            greedy_generate(model, tokenizer, GENERATION_PROMPT, GENERATION_MAX_TOKENS)
            for _ in range(3)
        ]
    except Exception as e:
        gens = [f"<gen failed: {e}>"] * 3
    ppl, kl = perplexity_and_kl_vs_baseline(model, baseline_logits, ev, batch_size=1)
    restore_sw(model, saved)
    return {"name": name, "coords": [list(c) for c in coords], "ppl": ppl, "kl": kl, "gens": gens}


def match_published(found, published, tol_layer_swap=True):
    """Check if found coords match published (order-insensitive)."""
    fset = set(tuple(c) for c in found)
    pset = set(tuple(c) for c in published)
    exact = fset == pset
    # also allow matching on (out,in) ignoring layer if same channels
    fch = set((r, c) for _, r, c in found)
    pch = set((r, c) for _, r, c in published)
    return {
        "exact": exact,
        "channel_match": fch == pch,
        "found": [list(c) for c in found],
        "published": [list(c) for c in published],
    }


def main():
    np.random.seed(SEED)
    mx.random.seed(SEED)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    out = {"validation": {}, "primary": {}, "quant_interaction": {}}

    # --- VALIDATION ---
    print("=== VALIDATION model ===")
    vmodel, vtok, vid, backend = try_load_validation()
    if backend == "mlx" and vmodel is not None:
        found, meta = find_super_weights(vmodel, vtok)
        scan0 = meta["scans"][0] if meta["scans"] else {}
        out["validation"] = {
            "backend": "mlx",
            "model_id": vid,
            "found": [list(c) for c in found],
            "match": match_published(found, OLMO_PUBLISHED_SW),
            "scan0": {k: (v if not hasattr(v, "tolist") else v) for k, v in scan0.items()},
            "values": meta.get("values", {}),
        }
    else:
        print("Using transformers CPU fallback for validation detection")
        found, meta, _, _ = detect_transformers_cpu(VALIDATION_MODEL)
        out["validation"] = {
            "backend": "transformers",
            "model_id": VALIDATION_MODEL,
            "found": [list(c) for c in found],
            "match": match_published(found, OLMO_PUBLISHED_SW),
            "values": meta.get("values", {}),
            "scan0": meta["scans"][0] if meta["scans"] else {},
        }
        with (ROOT / "DECISIONS.md").open("a") as f:
            f.write("- VALIDATION: mlx-lm load failed or skipped; detection via transformers CPU.\n")

    print("Validation match:", json.dumps(out["validation"].get("match"), indent=2))
    save_json(RESULTS_DIR / "phase1_validation.json", out["validation"])

    # --- PRIMARY ---
    print("=== PRIMARY model ===")
    model, tokenizer, model_id = try_load_primary()
    cal, ev = get_cal_eval(tokenizer)
    # Use 16 eval sequences for ablations to fit time; full eval in phase3
    ev_ab = ev[:16]
    found, meta = find_super_weights(model, tokenizer)
    scan0 = meta["scans"][0]
    save_json(
        RESULTS_DIR / "phase1_primary_sw.json",
        {
            "model_id": model_id,
            "found": [list(c) for c in found],
            "values": meta.get("values", {}),
            "scan0": scan0,
        },
    )
    print("PRIMARY SW:", found)

    # baseline
    ppl_base = perplexity(model, ev_ab, batch_size=1)
    baseline_logits = cache_baseline_logits(model, ev_ab, batch_size=1)
    try:
        gens_base = [
            greedy_generate(model, tokenizer, GENERATION_PROMPT, GENERATION_MAX_TOKENS)
            for _ in range(3)
        ]
    except Exception as e:
        gens_base = [f"<gen failed: {e}>"] * 3

    ablations = [
        {
            "name": "baseline",
            "coords": [],
            "ppl": ppl_base,
            "kl": 0.0,
            "gens": gens_base,
        }
    ]

    if not found:
        with (ROOT / "DECISIONS.md").open("a") as f:
            f.write("- PRIMARY: detector found 0 SW; using largest down_proj weight as proxy SW.\n")
        layers = get_layers(model)
        best = None
        for li, layer in enumerate(layers[:8]):
            lin, _ = get_down_proj(layer)
            w = np.abs(np.array(lin.weight.astype(mx.float32)))
            r, c = divmod(int(w.argmax()), w.shape[1])
            val = float(w[r, c])
            if best is None or val > best[0]:
                best = (val, li, r, c)
        found = [(best[1], best[2], best[3])]

    k = len(found)
    ablations.append(
        eval_ablation(model, tokenizer, "zero_sw", found, baseline_logits, ev_ab)
    )
    mag = largest_non_sw(model, found, k)
    ablations.append(
        eval_ablation(model, tokenizer, "zero_magnitude_control", mag, baseline_logits, ev_ab)
    )
    rnd = random_weights(model, k)
    ablations.append(
        eval_ablation(model, tokenizer, "zero_random_control", rnd, baseline_logits, ev_ab)
    )
    # SA restore: skip with note (needs custom residual injection in MLX)
    ablations.append(
        {
            "name": "zero_sw_restore_sa",
            "skipped": True,
            "reason": "SA restore needs activation injection at first-appearance layer; not wired in MLX path",
        }
    )
    with (ROOT / "DECISIONS.md").open("a") as f:
        f.write("- Ablation (d) SW+SA restore skipped: MLX activation inject not implemented.\n")

    out["primary"] = {
        "model_id": model_id,
        "sw": [list(c) for c in found],
        "ablations": ablations,
        "eval_n": int(ev_ab.shape[0]),
    }
    save_json(RESULTS_DIR / "phase1_ablations.json", out["primary"])

    # --- Quantization interaction ---
    names = quantizable_names(model)
    pm = protect_map_from_coords(found)
    # remap protect keys to actual linear_name_map keys
    lmap = linear_name_map(model)
    pm2 = {}
    for kpath, coords in pm.items():
        if kpath in lmap:
            pm2[kpath] = coords
        else:
            # try match by layer+down
            for nk in lmap:
                if "down_proj" in nk and kpath.split(".")[1] == nk.split(".")[1]:
                    pm2[nk] = coords

    qi = {}
    for bits in (3, 4):
        for protect in (False, True):
            key = f"u{bits}_{'prot' if protect else 'noprot'}"
            originals = fake_quantize_model_uniform(
                model,
                bits=bits,
                group_size=DEFAULT_GROUP_SIZE,
                protect_map=pm2 if protect else None,
                module_filter=names,
            )
            ppl, kl = perplexity_and_kl_vs_baseline(model, baseline_logits, ev_ab, batch_size=1)
            restore_weights(model, originals)
            qi[key] = {"ppl": ppl, "kl": kl, "bits": bits, "protect": protect}
            print(key, qi[key])

    for gs in (64, 128, 256):
        originals = fake_quantize_model_uniform(
            model, bits=4, group_size=gs, protect_map=pm2, module_filter=names
        )
        ppl, kl = perplexity_and_kl_vs_baseline(model, baseline_logits, ev_ab, batch_size=1)
        restore_weights(model, originals)
        qi[f"u4_prot_gs{gs}"] = {"ppl": ppl, "kl": kl, "group_size": gs}
        print(f"u4_prot_gs{gs}", qi[f"u4_prot_gs{gs}"])

    out["quant_interaction"] = qi
    save_json(RESULTS_DIR / "phase1_quant_interaction.json", qi)
    out["elapsed_sec"] = time.time() - t0
    save_json(RESULTS_DIR / "phase1_all.json", out)
    print(f"Phase1 done in {out['elapsed_sec']:.1f}s")


if __name__ == "__main__":
    main()
