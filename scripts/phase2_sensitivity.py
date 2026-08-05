#!/usr/bin/env python3
"""Phase 2: per-layer bit-width sensitivity + cheap proxies."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import BIT_WIDTHS, DEFAULT_GROUP_SIZE, RESULTS_DIR, SEED
from src.data import get_cal_eval
from src.detect import find_super_weights, protect_map_from_coords
from src.metrics import cache_baseline_logits, mean_token_kl, next_token_nll
from src.model_io import linear_name_map, quantizable_names, save_json, try_load_primary
from src.proxies import activation_weighted_error, spearman, weight_error_sq
from src.quantize import fake_quantize_weight, restore_weights
from src.wrapping import finalize_ex2, set_recording, wrap_all_linears


def load_done(path: Path) -> set:
    done = set()
    if not path.exists():
        return done
    with path.open() as f:
        for line in f:
            try:
                o = json.loads(line)
                done.add((o["name"], int(o["bits"])))
            except Exception:
                continue
    return done


def main():
    np.random.seed(SEED)
    mx.random.seed(SEED)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "sensitivity.jsonl"
    t0 = time.time()

    model, tokenizer, model_id = try_load_primary()
    cal, _ = get_cal_eval(tokenizer)
    # time box: if sweep too long, drop 8-bit and/or shrink cal
    bits_list = list(BIT_WIDTHS)
    cal_use = cal
    names = quantizable_names(model)
    n_jobs = len(names) * len(bits_list)
    # rough: ~2s per job on M-series for 8x512 → 28*7*4*2 ≈ 26 min ok; if more drop 8
    with (ROOT / "DECISIONS.md").open("a") as f:
        f.write(f"- Phase2 sweep: {len(names)} modules × {bits_list} bits on cal {tuple(cal_use.shape)}.\n")

    found, _ = find_super_weights(model, tokenizer)
    pm = protect_map_from_coords(found)
    lmap = linear_name_map(model)
    # align protect keys
    pm2 = {}
    for k, coords in pm.items():
        if k in lmap:
            pm2[k] = coords
        else:
            for nk in lmap:
                if "down_proj" in nk and k.split(".")[1] == nk.split(".")[1]:
                    pm2[nk] = coords

    baseline = cache_baseline_logits(model, cal_use, batch_size=1)

    # Collect E[x^2] via wrapping all linears once
    print("Collecting E[x^2]...")
    wrapped = wrap_all_linears(model)
    # Remap: wrap_all may use different paths — also wrap via lmap modules
    # Re-get map after wrap
    lmap = linear_name_map(model)
    # recording on modules that are WrappedLinear
    from src.wrapping import WrappedLinear

    rec = {n: m for n, m in lmap.items() if isinstance(m, WrappedLinear)}
    if not rec:
        # wrap each linear in place via update
        for n, m in list(linear_name_map(model).items()):
            if isinstance(m, WrappedLinear):
                continue
            # path layers.i.mlp.down_proj
            parts = n.split(".")
            # navigate
            obj = model.model if hasattr(model, "model") else model
            # layers
            layer = obj.layers[int(parts[1])]
            parent = layer[parts[2]] if hasattr(layer, "__getitem__") else getattr(layer, parts[2])
            attr = parts[3]
            lin = parent[attr] if hasattr(parent, "__getitem__") else getattr(parent, attr)
            w = WrappedLinear(lin, name=n)
            if hasattr(parent, "update"):
                parent.update({attr: w})
            else:
                setattr(parent, attr, w)
            rec[n] = w
        lmap = linear_name_map(model)

    set_recording(rec, True, collect_ex2=True)
    for i in range(int(cal_use.shape[0])):
        out = model(cal_use[i : i + 1])
        mx.eval(out)
    finalize_ex2(rec)
    set_recording(rec, False, collect_ex2=False)
    ex2_map = {
        n: (w.stats.e_x2.copy() if w.stats.e_x2 is not None else None) for n, w in rec.items()
    }

    done = load_done(out_path)
    jobs = [(n, b) for n in names for b in bits_list if (n, b) not in done]
    print(f"Jobs remaining: {len(jobs)} (done={len(done)})")

    for ji, (name, bits) in enumerate(jobs):
        t1 = time.time()
        mod = lmap[name]
        orig = mod.weight
        prot = pm2.get(name)
        mod.weight = fake_quantize_weight(orig, bits=bits, group_size=DEFAULT_GROUP_SIZE, protect=prot)
        mx.eval(mod.weight)
        # KL on cal
        kls = []
        for bi in range(int(cal_use.shape[0])):
            _, logits = next_token_nll(model, cal_use[bi : bi + 1])
            mx.eval(logits)
            kls.append(mean_token_kl(baseline[bi], logits))
        kl = float(np.mean(kls))
        # proxies
        werr = weight_error_sq(orig, bits, DEFAULT_GROUP_SIZE, protect=prot)
        awerr = None
        if ex2_map.get(name) is not None:
            awerr = activation_weighted_error(
                orig, ex2_map[name], bits, DEFAULT_GROUP_SIZE, protect=prot
            )
        # restore
        mod.weight = orig
        mx.eval(mod.weight)

        row = {
            "model_id": model_id,
            "name": name,
            "bits": bits,
            "kl": kl,
            "weight_error_sq": werr,
            "act_weighted_error": awerr,
            "n_weights": int(orig.size),
            "n_protect": len(prot or []),
        }
        with out_path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        elapsed = time.time() - t1
        eta = elapsed * (len(jobs) - ji - 1)
        if ji % 5 == 0 or ji == len(jobs) - 1:
            print(f"[{ji+1}/{len(jobs)}] {name} b{bits} kl={kl:.6f} ({elapsed:.1f}s, ETA {eta/60:.1f}m)")

    # correlations
    rows = [json.loads(l) for l in out_path.read_text().splitlines() if l.strip()]
    # only this model
    rows = [r for r in rows if r.get("model_id") == model_id]
    kl = [r["kl"] for r in rows]
    we = [r["weight_error_sq"] for r in rows]
    ae = [r["act_weighted_error"] for r in rows if r["act_weighted_error"] is not None]
    ae_kl = [r["kl"] for r in rows if r["act_weighted_error"] is not None]
    corr = {
        "spearman_weight_error": spearman(we, kl),
        "spearman_act_weighted": spearman(ae, ae_kl) if ae else None,
        "n": len(rows),
        "elapsed_sec": time.time() - t0,
        "model_id": model_id,
        "sw": [list(c) for c in found],
    }
    save_json(RESULTS_DIR / "phase2_correlations.json", corr)
    print("Correlations:", corr)


if __name__ == "__main__":
    main()
