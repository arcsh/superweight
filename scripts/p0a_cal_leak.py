#!/usr/bin/env python3
"""P0a: fix calibration leak — C4 cal sensitivity → knapsack@4.5 → genuine pack → multi-domain eval.

Resumable: sensitivity JSONL incremental; skip pack if checkpoint exists.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mlx_lm import load as mlx_load

from src.config import BIT_WIDTHS, DEFAULT_GROUP_SIZE, PRIMARY_MODEL, RESULTS_DIR, SEED
from src.data import get_c4_cal_chunks, get_eval_suite, tokenize_chunks, _load_wikitext_split
from src.detect import find_super_weights, protect_map_from_coords
from src.knapsack import solve_knapsack, total_eff_bits
from src.metrics import cache_baseline_logits, mean_token_kl, next_token_nll
from src.mlx_quant import (
    CHECKPOINTS_DIR,
    actual_alloc_from_model,
    knapsack_key_to_mlx_path,
    quantize_and_save,
    release_mlx,
    verify_quantized_storage,
)
from src.model_io import linear_name_map, quantizable_names, save_json, try_load_primary
from src.proxies import activation_weighted_error, spearman, weight_error_sq
from src.quantize import fake_quantize_weight


EVAL_SEED = SEED + 1
N_BOOT = 5000
BOOT_SEED = 12345


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


def _versions() -> dict:
    import importlib.metadata as m

    out = {}
    for pkg in ("mlx", "mlx-lm", "mlx-metal"):
        try:
            out[pkg] = m.version(pkg)
        except Exception:
            out[pkg] = None
    return out


def load_done(path: Path, model_id: str, cal_tag: str) -> set:
    done = set()
    if not path.exists():
        return done
    with path.open() as f:
        for line in f:
            try:
                o = json.loads(line)
            except Exception:
                continue
            if o.get("model_id") != model_id or o.get("cal_tag") != cal_tag:
                continue
            done.add((o["name"], int(o["bits"])))
    return done


def bootstrap_delta(nll_a: np.ndarray, nll_b: np.ndarray) -> dict:
    n = len(nll_a)
    rng = np.random.default_rng(BOOT_SEED)
    ppl_a = float(np.exp(np.mean(nll_a)))
    ppl_b = float(np.exp(np.mean(nll_b)))
    d = ppl_a - ppl_b
    boots = np.empty(N_BOOT)
    for i in range(N_BOOT):
        idx = rng.integers(0, n, size=n)
        boots[i] = float(np.exp(np.mean(nll_a[idx])) - np.exp(np.mean(nll_b[idx])))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p_le0 = float(np.mean(boots <= 0))
    if p_le0 == 0.0:
        p_report = f"< {1.0 / N_BOOT}"
    else:
        p_report = p_le0
    return {
        "ppl_a": ppl_a,
        "ppl_b": ppl_b,
        "delta_ppl": d,
        "ci95": [float(lo), float(hi)],
        "p_le_0": p_le0,
        "p_le_0_report": p_report,
        "n_boot": N_BOOT,
        "win_frac": float(np.mean(nll_b < nll_a)),
    }


def per_seq_nll(model, tokens: mx.array) -> np.ndarray:
    n = int(tokens.shape[0])
    out = np.zeros(n, dtype=np.float64)
    for i in range(n):
        nll, _ = next_token_nll(model, tokens[i : i + 1])
        mx.eval(nll)
        out[i] = float(nll.mean())
        del nll
        if (i + 1) % 8 == 0:
            release_mlx()
    return out


def run_sensitivity(cal_n: int, cal_len: int) -> Path:
    cal_tag = f"c4_{cal_n}x{cal_len}"
    out_path = RESULTS_DIR / f"sensitivity_{cal_tag}.jsonl"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    np.random.seed(SEED)
    mx.random.seed(SEED)

    model, tokenizer, model_id = try_load_primary()
    cal, cal_meta = get_c4_cal_chunks(tokenizer, n_seq=cal_n, seq_len=cal_len, seed=SEED)
    names = quantizable_names(model)
    bits_list = list(BIT_WIDTHS)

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

    print(f"Caching baseline logits on C4 cal {tuple(cal.shape)}...")
    baseline = cache_baseline_logits(model, cal, batch_size=1)

    # optional E[x^2] for proxies (same wrap pattern as phase2)
    from src.wrapping import WrappedLinear, finalize_ex2, set_recording
    from src.model_io import _child

    print("Collecting E[x^2]...")
    rec = {}
    obj_root = model.model if hasattr(model, "model") else model
    for n, m in list(linear_name_map(model).items()):
        if isinstance(m, WrappedLinear):
            rec[n] = m
            continue
        parts = n.split(".")
        layer = obj_root.layers[int(parts[1])]
        parent = _child(layer, parts[2])
        attr = parts[3]
        lin = _child(parent, attr)
        w = WrappedLinear(lin, name=n)
        if hasattr(parent, "update"):
            parent.update({attr: w})
        else:
            setattr(parent, attr, w)
        rec[n] = w
    lmap = linear_name_map(model)
    set_recording(rec, True, collect_ex2=True)
    for i in range(int(cal.shape[0])):
        out = model(cal[i : i + 1])
        mx.eval(out)
    finalize_ex2(rec)
    set_recording(rec, False, collect_ex2=False)
    ex2_map = {
        n: (w.stats.e_x2.copy() if w.stats.e_x2 is not None else None) for n, w in rec.items()
    }

    done = load_done(out_path, model_id, cal_tag)
    jobs = [(n, b) for n in names for b in bits_list if (n, b) not in done]
    print(f"Sensitivity jobs remaining: {len(jobs)} (done={len(done)}) tag={cal_tag}")

    for ji, (name, bits) in enumerate(jobs):
        t1 = time.time()
        mod = lmap[name]
        orig = mod.weight
        prot = pm2.get(name)
        mod.weight = fake_quantize_weight(
            orig, bits=bits, group_size=DEFAULT_GROUP_SIZE, protect=prot
        )
        mx.eval(mod.weight)
        kls = []
        for bi in range(int(cal.shape[0])):
            _, logits = next_token_nll(model, cal[bi : bi + 1])
            mx.eval(logits)
            kls.append(mean_token_kl(baseline[bi], logits))
        kl = float(np.mean(kls))
        werr = weight_error_sq(orig, bits, DEFAULT_GROUP_SIZE, protect=prot)
        awerr = None
        if ex2_map.get(name) is not None:
            awerr = activation_weighted_error(
                orig, ex2_map[name], bits, DEFAULT_GROUP_SIZE, protect=prot
            )
        mod.weight = orig
        mx.eval(mod.weight)
        row = {
            "model_id": model_id,
            "cal_tag": cal_tag,
            "cal_meta": cal_meta,
            "name": name,
            "bits": bits,
            "kl": kl,
            "weight_error_sq": werr,
            "act_weighted_error": awerr,
            "n_weights": int(orig.size),
            "n_protect": len(prot or []),
            "git_commit": _git_commit(),
            "seed": SEED,
        }
        with out_path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        if ji % 10 == 0 or ji == len(jobs) - 1:
            eta = (time.time() - t1) * (len(jobs) - ji - 1)
            print(f"[{ji+1}/{len(jobs)}] {name} b{bits} kl={kl:.5f} ETA {eta/60:.1f}m")

    # correlations summary
    rows = [
        json.loads(l)
        for l in out_path.read_text().splitlines()
        if l.strip()
    ]
    rows = [r for r in rows if r.get("model_id") == model_id and r.get("cal_tag") == cal_tag]
    corr = {
        "model_id": model_id,
        "cal_tag": cal_tag,
        "n": len(rows),
        "spearman_weight_error": spearman(
            [r["weight_error_sq"] for r in rows], [r["kl"] for r in rows]
        ),
        "sw": [list(c) for c in found],
        "git_commit": _git_commit(),
        "versions": _versions(),
    }
    save_json(RESULTS_DIR / f"p0a_corr_{cal_tag}.json", corr)
    del model
    release_mlx()
    return out_path


def load_sensitivity(path: Path, model_id: str, cal_tag: str) -> dict:
    by = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("model_id") != model_id or r.get("cal_tag") != cal_tag:
            continue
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


def solve_and_save(sens_path: Path, cal_tag: str, budget: float = 4.5) -> Path:
    by = load_sensitivity(sens_path, PRIMARY_MODEL, cal_tag)
    if not by:
        raise RuntimeError(f"empty sensitivity for {cal_tag}")
    items = build_items(by)
    total_w = sum(it["n_weights"] for it in items)
    budget_bytes = budget * total_w / 8.0
    alloc = solve_knapsack(items, budget_bytes, bit_choices=(2, 3, 4, 8))
    eb = total_eff_bits(alloc, items)
    out = {
        "model_id": PRIMARY_MODEL,
        "cal_tag": cal_tag,
        "budget_ebpw": budget,
        "eff_bits": eb,
        "alloc": alloc,
        "n_items": len(items),
        "git_commit": _git_commit(),
        "versions": _versions(),
        "seed": SEED,
        "sensitivity_path": str(sens_path),
        "note": "C4 calibration; fake-quant KL sensitivity; no WikiText train",
    }
    out_path = RESULTS_DIR / f"p0a_knapsack_{cal_tag}_b{budget}.json"
    save_json(out_path, out)
    print(f"Knapsack @{budget}: eff_bits={eb:.4f} → {out_path}")
    return out_path


def pack_checkpoint(kn_path: Path, tag: str) -> dict:
    data = json.loads(kn_path.read_text())
    bit_map = {knapsack_key_to_mlx_path(k): int(v) for k, v in data["alloc"].items()}
    out_dir = CHECKPOINTS_DIR / tag
    if out_dir.exists() and (out_dir / "config.json").exists():
        print(f"Reuse existing checkpoint {out_dir}")
        model, _ = mlx_load(str(out_dir))
        meta = verify_quantized_storage(model)
        meta["checkpoint_dir"] = str(out_dir)
        meta["checkpoint_bytes"] = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file())
        meta["reused"] = True
        del model
        release_mlx()
        return meta

    model, _ = mlx_load(PRIMARY_MODEL)
    meta = quantize_and_save(
        model,
        PRIMARY_MODEL,
        out_dir,
        bit_map=bit_map,
        group_size=DEFAULT_GROUP_SIZE,
        embed_bits=4,
        default_bits=4,
    )
    del model
    release_mlx()
    model2, _ = mlx_load(str(out_dir))
    v = verify_quantized_storage(model2)
    meta["reload_verify"] = v
    meta["actual_alloc"] = actual_alloc_from_model(model2)
    meta["reused"] = False
    del model2
    release_mlx()
    return meta


def eval_domains(ckpt_tags: dict, n_seq: int = 64, seq_len: int = 1024) -> dict:
    """ckpt_tags: {label: checkpoint_dir or 'fp16'}"""
    # load tokenizer from primary
    _, tokenizer = mlx_load(PRIMARY_MODEL)
    release_mlx()
    suite = get_eval_suite(tokenizer, n_seq=n_seq, seq_len=seq_len)
    # also keep wikitext from suite

    results = {
        "git_commit": _git_commit(),
        "versions": _versions(),
        "seed_eval": EVAL_SEED,
        "n_seq": n_seq,
        "seq_len": seq_len,
        "n_boot": N_BOOT,
        "domains": {},
        "checkpoints": {},
    }

    for domain, payload in suite.items():
        tokens = payload["tokens"]
        results["domains"][domain] = {"meta": payload["meta"]}
        nlls = {}
        for label, path in ckpt_tags.items():
            print(f"Eval {label} on {domain}...")
            if path == "fp16":
                model, _ = mlx_load(PRIMARY_MODEL)
            else:
                model, _ = mlx_load(str(path))
            nlls[label] = per_seq_nll(model, tokens)
            results["checkpoints"].setdefault(label, {})
            if path != "fp16":
                results["checkpoints"][label]["path"] = str(path)
            del model
            release_mlx()
            time.sleep(2)

        # pairwise vs uniform_int4 if present
        domain_out = {"ppl": {}, "pairs": {}, "meta": payload["meta"]}
        for label, arr in nlls.items():
            domain_out["ppl"][label] = float(np.exp(np.mean(arr)))
            np.save(RESULTS_DIR / f"p0a_nll_{domain}_{label}.npy", arr)

        if "uniform_int4" in nlls and "knapsack_c4" in nlls:
            domain_out["pairs"]["u4_vs_kn"] = bootstrap_delta(
                nlls["uniform_int4"], nlls["knapsack_c4"]
            )
        results["domains"][domain] = domain_out

    out_path = RESULTS_DIR / "p0a_multidomain_eval.json"
    save_json(out_path, results)
    print(f"Wrote {out_path}")
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["all", "sens", "knapsack", "pack", "eval"], default="all")
    ap.add_argument("--cal-n", type=int, default=8)
    ap.add_argument("--cal-len", type=int, default=512)
    ap.add_argument("--budget", type=float, default=4.5)
    ap.add_argument("--eval-n", type=int, default=64)
    ap.add_argument("--eval-len", type=int, default=1024)
    args = ap.parse_args()

    cal_tag = f"c4_{args.cal_n}x{args.cal_len}"
    sens_path = RESULTS_DIR / f"sensitivity_{cal_tag}.jsonl"
    kn_path = RESULTS_DIR / f"p0a_knapsack_{cal_tag}_b{args.budget}.json"
    ckpt_tag = f"qwen3-1.7b-knapsack-c4-{args.cal_n}x{args.cal_len}-b{args.budget}"

    if args.stage in ("all", "sens"):
        sens_path = run_sensitivity(args.cal_n, args.cal_len)
        time.sleep(120)

    if args.stage in ("all", "knapsack"):
        kn_path = solve_and_save(sens_path, cal_tag, budget=args.budget)

    if args.stage in ("all", "pack"):
        meta = pack_checkpoint(kn_path, ckpt_tag)
        save_json(RESULTS_DIR / f"p0a_pack_{cal_tag}.json", meta)
        time.sleep(120)

    if args.stage in ("all", "eval"):
        u4 = CHECKPOINTS_DIR / "qwen3-1.7b-uniform-int4"
        kn = CHECKPOINTS_DIR / ckpt_tag
        # also compare old WikiText-cal knapsack
        kn_old = CHECKPOINTS_DIR / "qwen3-1.7b-knapsack-4.5"
        tags = {
            "fp16": "fp16",
            "uniform_int4": u4,
            "knapsack_c4": kn,
            "knapsack_wikitext_cal": kn_old,
        }
        eval_domains(tags, n_seq=args.eval_n, seq_len=args.eval_len)


if __name__ == "__main__":
    main()
