#!/usr/bin/env python3
"""P1: Simulated (fake-RTN) vs deployed (genuine MLX) sensitivity gap.

Resumable JSONL. Stages: sweep | analyze | pack | eval | all
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.safety import init_safety, register_flush

init_safety(light=False)

from src.config import DEFAULT_GROUP_SIZE, PRIMARY_MODEL, RESULTS_DIR, SEED
from src.data import get_c4_cal_chunks, get_eval_suite
from src.knapsack import solve_knapsack, total_eff_bits
from src.metrics import cache_baseline_logits, mean_token_kl, next_token_nll
from src.mlx_quant import (
    CHECKPOINTS_DIR,
    knapsack_key_to_mlx_path,
    quantize_and_save,
    release_mlx,
)
from src.model_io import _child, linear_name_map, quantizable_names, save_json, try_load_primary
from src.quantize import fake_quantize_weight


BITS = (3, 4, 5, 6, 8)
N_BOOT = 5000
BOOT_SEED = 12345
EVAL_SEED = SEED + 1


def _git() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def spearman(a, b) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if len(a) < 2:
        return float("nan")
    ra = a.argsort().argsort().astype(np.float64)
    rb = b.argsort().argsort().astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    den = np.sqrt((ra**2).sum() * (rb**2).sum())
    return float((ra * rb).sum() / den) if den > 0 else float("nan")


def kendall_tau(a, b) -> float:
    """O(n^2) Kendall τ — fine for ~200 modules."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    n = len(a)
    if n < 2:
        return float("nan")
    conc = disc = 0
    for i in range(n):
        for j in range(i + 1, n):
            da = np.sign(a[j] - a[i])
            db = np.sign(b[j] - b[i])
            if da == 0 or db == 0:
                continue
            if da == db:
                conc += 1
            else:
                disc += 1
    tot = conc + disc
    return float((conc - disc) / tot) if tot else float("nan")


def load_done(path: Path, tag: str) -> set:
    done = set()
    if not path.exists():
        return done
    for line in path.open():
        try:
            o = json.loads(line)
        except Exception:
            continue
        if o.get("tag") != tag:
            continue
        done.add((o["name"], int(o["bits"]), o["kind"]))
    return done


def set_linear(model, name: str, module) -> None:
    parts = name.split(".")
    obj_root = model.model if hasattr(model, "model") else model
    layer = obj_root.layers[int(parts[1])]
    parent = _child(layer, parts[2])
    attr = parts[3]
    # Must setattr — Module.update() is for parameters, not child modules
    setattr(parent, attr, module)


def get_linear(model, name: str):
    return linear_name_map(model)[name]


def recon_error_fake_vs_mlx(orig_w: mx.array, bits: int, gs: int) -> dict:
    fake = fake_quantize_weight(orig_w, bits=bits, group_size=gs)
    # build a throwaway linear to get MLX dequant
    out_f, in_f = int(orig_w.shape[0]), int(orig_w.shape[1])
    tmp = nn.Linear(in_f, out_f, bias=False)
    tmp.weight = orig_w.astype(tmp.weight.dtype)
    ql = nn.QuantizedLinear.from_linear(tmp, group_size=gs, bits=bits, mode="affine")
    dq = mx.dequantize(
        ql.weight, ql.scales, ql.biases, group_size=gs, bits=bits, mode="affine"
    )
    fake32 = fake.astype(mx.float32)
    dq32 = dq.astype(mx.float32)
    orig32 = orig_w.astype(mx.float32)
    mse_fake = float(mx.mean((fake32 - orig32) ** 2))
    mse_mlx = float(mx.mean((dq32 - orig32) ** 2))
    mse_gap = float(mx.mean((fake32 - dq32) ** 2))
    mx.eval(mx.array(0.0))
    return {
        "mse_fake_vs_fp": mse_fake,
        "mse_mlx_vs_fp": mse_mlx,
        "mse_fake_vs_mlx": mse_gap,
    }


def measure_kl(model, cal, baseline, name: str) -> float:
    kls = []
    for bi in range(int(cal.shape[0])):
        _, logits = next_token_nll(model, cal[bi : bi + 1])
        mx.eval(logits)
        kls.append(mean_token_kl(baseline[bi], logits))
    return float(np.mean(kls))


def stage_sweep(*, smoke: bool, cal_n: int, cal_len: int) -> Path:
    tag = f"p1_c4_{cal_n}x{cal_len}"
    out_path = RESULTS_DIR / f"p1_sensitivity_{tag}.jsonl"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    np.random.seed(SEED)
    mx.random.seed(SEED)

    model, tokenizer, model_id = try_load_primary()
    cal, cal_meta = get_c4_cal_chunks(tokenizer, n_seq=cal_n, seq_len=cal_len, seed=SEED)
    if smoke:
        cal = cal[:1]
        cal_meta = {**cal_meta, "smoke": True, "n_seq_used": 1}

    names = quantizable_names(model)
    if smoke:
        # 2 modules: one attn, one mlp if possible
        pref = [n for n in names if "layers.0." in n][:2]
        names = pref or names[:2]

    bits_list = list(BITS) if not smoke else [4, 8]
    cache_key = f"{model_id.replace('/', '_')}_{tag}.npy"
    cache_path = ROOT / "data" / "logits_cache" / cache_key
    print(f"Caching baseline logits {tuple(cal.shape)} → {cache_path} ...")
    baseline = cache_baseline_logits(model, cal, batch_size=1, disk_path=str(cache_path))

    done = load_done(out_path, tag)
    jobs = []
    for n in names:
        for b in bits_list:
            for kind in ("fake", "genuine"):
                if (n, b, kind) not in done:
                    jobs.append((n, b, kind))
    total_rows = len(done) + len(jobs)
    print(f"P1 sweep remaining {len(jobs)} (done={len(done)}) smoke={smoke}")

    partial = {"path": str(out_path), "n_done": len(done)}
    live_path = RESULTS_DIR / "live_status.json"

    def _write_live(state: str = "running") -> None:
        payload = {
            "job": "p1_sweep",
            "rows_done": partial.get("n_done", 0),
            "rows_total": total_rows,
            "last_progress_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "state": state,
            "pid": os.getpid(),
        }
        try:
            live_path.write_text(json.dumps(payload, indent=2) + "\n")
        except Exception:
            pass

    def _flush():
        save_json(RESULTS_DIR / "p1_sweep_partial.json", partial)
        _write_live()

    register_flush(_flush)
    _write_live("loading")

    lmap = linear_name_map(model)
    _write_live("running")
    last_live = time.time()
    for ji, (name, bits, kind) in enumerate(jobs):
        t1 = time.time()
        orig = get_linear(model, name)
        # keep a fresh Linear clone of weights for restore
        orig_w = orig.weight
        n_weights = int(orig_w.size)
        row = {
            "tag": tag,
            "model_id": model_id,
            "cal_meta": cal_meta,
            "name": name,
            "bits": bits,
            "kind": kind,
            "n_weights": n_weights,
            "git_commit": _git(),
            "seed": SEED,
        }
        if kind == "fake":
            orig.weight = fake_quantize_weight(orig_w, bits=bits, group_size=DEFAULT_GROUP_SIZE)
            mx.eval(orig.weight)
            row["kl"] = measure_kl(model, cal, baseline, name)
            row.update(recon_error_fake_vs_mlx(orig_w, bits, DEFAULT_GROUP_SIZE))
            orig.weight = orig_w
            mx.eval(orig.weight)
        else:
            # genuine: swap in QuantizedLinear
            qlin = nn.QuantizedLinear.from_linear(
                orig, group_size=DEFAULT_GROUP_SIZE, bits=bits, mode="affine"
            )
            set_linear(model, name, qlin)
            row["kl"] = measure_kl(model, cal, baseline, name)
            # recon while quantized
            dq = mx.dequantize(
                qlin.weight,
                qlin.scales,
                qlin.biases,
                group_size=DEFAULT_GROUP_SIZE,
                bits=bits,
                mode="affine",
            )
            fake = fake_quantize_weight(orig_w, bits=bits, group_size=DEFAULT_GROUP_SIZE)
            row["mse_fake_vs_fp"] = float(
                mx.mean((fake.astype(mx.float32) - orig_w.astype(mx.float32)) ** 2)
            )
            row["mse_mlx_vs_fp"] = float(
                mx.mean((dq.astype(mx.float32) - orig_w.astype(mx.float32)) ** 2)
            )
            row["mse_fake_vs_mlx"] = float(
                mx.mean((fake.astype(mx.float32) - dq.astype(mx.float32)) ** 2)
            )
            set_linear(model, name, orig)
        with out_path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        partial["n_done"] = partial.get("n_done", 0) + 1
        if time.time() - last_live >= 60 or ji % 5 == 0:
            _write_live("running")
            last_live = time.time()
        if ji % 5 == 0 or ji == len(jobs) - 1:
            print(
                f"[{ji+1}/{len(jobs)}] {kind} {name} b{bits} kl={row['kl']:.5f} "
                f"({time.time()-t1:.1f}s)",
                flush=True,
            )
        if (ji + 1) % 20 == 0:
            release_mlx()

    _flush()
    del model
    release_mlx()
    return out_path


def stage_analyze(sens_path: Path, tag: str) -> Path:
    rows = [json.loads(l) for l in sens_path.read_text().splitlines() if l.strip()]
    rows = [r for r in rows if r.get("tag") == tag]
    by = {}
    for r in rows:
        by.setdefault((r["name"], int(r["bits"])), {})[r["kind"]] = r

    per_bit = {}
    flips = []
    for bits in sorted({b for _, b in by}):
        pairs = []
        for (name, b), kinds in by.items():
            if b != bits or "fake" not in kinds or "genuine" not in kinds:
                continue
            pairs.append(
                {
                    "name": name,
                    "fake_kl": kinds["fake"]["kl"],
                    "genuine_kl": kinds["genuine"]["kl"],
                    "mse_gap": kinds["genuine"].get("mse_fake_vs_mlx"),
                }
            )
        if not pairs:
            continue
        fake = [p["fake_kl"] for p in pairs]
        gen = [p["genuine_kl"] for p in pairs]
        # rank flips: pairwise order disagree
        n_flip = 0
        n_pair = 0
        for i in range(len(pairs)):
            for j in range(i + 1, len(pairs)):
                df = np.sign(fake[j] - fake[i])
                dg = np.sign(gen[j] - gen[i])
                if df == 0 or dg == 0:
                    continue
                n_pair += 1
                if df != dg:
                    n_flip += 1
                    if len(flips) < 50:
                        flips.append(
                            {
                                "bits": bits,
                                "a": pairs[i]["name"],
                                "b": pairs[j]["name"],
                                "fake_order": "a<b" if df > 0 else "a>b",
                                "gen_order": "a<b" if dg > 0 else "a>b",
                            }
                        )
        # module-type / depth concentration of high |Δrank|
        ranks_f = np.asarray(fake).argsort().argsort()
        ranks_g = np.asarray(gen).argsort().argsort()
        delta_rank = ranks_f - ranks_g
        type_buckets = {}
        depth_buckets = {}
        for p, dr in zip(pairs, delta_rank):
            mt = p["name"].split(".")[-1]
            depth = int(p["name"].split(".")[1])
            type_buckets.setdefault(mt, []).append(abs(int(dr)))
            depth_buckets.setdefault(depth, []).append(abs(int(dr)))
        per_bit[str(bits)] = {
            "n": len(pairs),
            "spearman": spearman(fake, gen),
            "kendall": kendall_tau(fake, gen),
            "flip_rate": (n_flip / n_pair) if n_pair else None,
            "mean_abs_delta_rank": float(np.mean(np.abs(delta_rank))),
            "mean_mse_fake_vs_mlx": float(
                np.mean([p["mse_gap"] for p in pairs if p["mse_gap"] is not None])
            ),
            "type_mean_abs_delta_rank": {k: float(np.mean(v)) for k, v in type_buckets.items()},
            "depth_mean_abs_delta_rank": {
                str(k): float(np.mean(v)) for k, v in sorted(depth_buckets.items())
            },
        }

    out = {
        "tag": tag,
        "model_id": PRIMARY_MODEL,
        "per_bit": per_bit,
        "example_flips": flips[:30],
        "git_commit": _git(),
        "hypothesis": "Genuine MLX KL ranks diverge from fake-RTN; flips concentrate by module type/depth; recon gap explains INT3 fake/genuine mismatch.",
        "success": "Spearman(fake,genuine) reported per bit; flip_rate > 0 at ≤4-bit; mse_fake_vs_mlx elevated at 3-bit.",
        "smoke": "2x128" in tag or "smoke" in tag,
    }
    path = RESULTS_DIR / "p1_fake_vs_genuine_corr.json"
    save_json(path, out)
    return path


def build_items_from_sens(sens_path: Path, tag: str, kind: str) -> list:
    by = {}
    for line in sens_path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("tag") != tag or r.get("kind") != kind:
            continue
        by.setdefault(r["name"], {})[int(r["bits"])] = r
    items = []
    for name, bm in by.items():
        # knapsack bit choices used in solve; map 5/6 into choices if present
        kl_by = {b: float(bm[b]["kl"]) for b in bm}
        # ensure 2 and 8 exist for solver flexibility — if missing, skip or interpolate
        if 4 not in kl_by and 3 in kl_by:
            kl_by[4] = kl_by[3]
        if 2 not in kl_by:
            # use 3-bit as upper bound proxy for 2-bit absence
            kl_by[2] = max(kl_by.values()) * 1.5
        if 8 not in kl_by:
            kl_by[8] = min(kl_by.values()) * 0.5
        any_r = next(iter(bm.values()))
        items.append(
            {
                "name": name,
                "n_weights": int(any_r["n_weights"]),
                "n_protect": 0,
                "group_size": DEFAULT_GROUP_SIZE,
                "kl_by_bits": kl_by,
            }
        )
    items.sort(key=lambda x: x["name"])
    return items


def stage_pack(sens_path: Path, tag: str, budgets: list[float]) -> Path:
    out = {"tag": tag, "budgets": {}, "git_commit": _git()}
    for kind in ("fake", "genuine"):
        items = build_items_from_sens(sens_path, tag, kind)
        if not items:
            continue
        total_w = sum(it["n_weights"] for it in items)
        bit_choices = tuple(sorted({b for it in items for b in it["kl_by_bits"] if b in (2, 3, 4, 5, 6, 8)}))
        # solver historically uses (2,3,4,8) — keep that for pack compatibility with mlx
        bit_choices = (2, 3, 4, 8)
        for bud in budgets:
            budget_bytes = bud * total_w / 8.0
            alloc = solve_knapsack(items, budget_bytes, bit_choices=bit_choices)
            eb = total_eff_bits(alloc, items)
            key = f"{kind}@{bud}"
            out["budgets"][key] = {"alloc": alloc, "eff_bits": eb, "budget_ebpw": bud, "kind": kind}
            # pack genuine MLX checkpoint for this alloc
            bit_map = {knapsack_key_to_mlx_path(k): int(v) for k, v in alloc.items()}
            dest = CHECKPOINTS_DIR / f"p1_qwen3-1.7b_{kind}_b{bud}"
            if not (dest / "config.json").exists():
                print(f"Packing {dest}...", flush=True)
                from mlx_lm import load as mlx_load

                model, _tok = mlx_load(PRIMARY_MODEL)
                quantize_and_save(
                    model,
                    PRIMARY_MODEL,
                    dest,
                    bit_map=bit_map,
                    group_size=DEFAULT_GROUP_SIZE,
                )
                del model
                release_mlx()
            out["budgets"][key]["checkpoint"] = str(dest)
            out["budgets"][key]["bytes"] = sum(
                p.stat().st_size for p in dest.rglob("*") if p.is_file()
            ) if dest.exists() else None
    path = RESULTS_DIR / "p1_knapsack_pack.json"
    save_json(path, out)
    return path


def bootstrap_delta(nll_a: np.ndarray, nll_b: np.ndarray) -> dict:
    n = len(nll_a)
    rng = np.random.default_rng(BOOT_SEED)
    ppl_a = float(np.exp(np.mean(nll_a)))
    ppl_b = float(np.exp(np.mean(nll_b)))
    boots = np.empty(N_BOOT)
    for i in range(N_BOOT):
        idx = rng.integers(0, n, size=n)
        boots[i] = float(np.exp(np.mean(nll_a[idx])) - np.exp(np.mean(nll_b[idx])))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p_le0 = float(np.mean(boots <= 0))
    return {
        "ppl_a": ppl_a,
        "ppl_b": ppl_b,
        "delta_ppl": ppl_a - ppl_b,
        "ci95": [float(lo), float(hi)],
        "p_le_0_report": f"< {1.0/N_BOOT}" if p_le0 == 0 else p_le0,
        "win_frac": float(np.mean(nll_b < nll_a)),
    }


def per_seq_nll(model, tokens) -> np.ndarray:
    n = int(tokens.shape[0])
    out = np.zeros(n, dtype=np.float64)
    for i in range(n):
        nll, _ = next_token_nll(model, tokens[i : i + 1])
        mx.eval(nll)
        out[i] = float(nll.mean())
        if (i + 1) % 8 == 0:
            release_mlx()
    return out


def stage_eval(pack_path: Path, *, n_eval: int, smoke: bool) -> Path:
    from mlx_lm import load as mlx_load

    pack = json.loads(pack_path.read_text())
    # load tokenizer from primary
    _, tokenizer, _ = try_load_primary()
    suite = get_eval_suite(tokenizer, n_seq=n_eval if not smoke else 2, seq_len=1024 if not smoke else 128)
    # also need uniform + fp16 baselines — reuse p0a npy if present
    out = {"git_commit": _git(), "domains": {}, "models": {}}

    # candidates: uniform int4 checkpoint if exists + each packed
    candidates = {}
    u4 = CHECKPOINTS_DIR / "qwen3-1.7b-uniform-int4"
    if u4.exists():
        candidates["uniform_int4"] = u4
    for key, row in pack.get("budgets", {}).items():
        cp = row.get("checkpoint")
        if cp and Path(cp).exists():
            candidates[key] = Path(cp)

    for domain, payload in suite.items():
        tokens = payload["tokens"] if isinstance(payload, dict) else payload
        out["domains"][domain] = {}
        nlls = {}
        for mid, path in candidates.items():
            print(f"Eval {mid} on {domain}...", flush=True)
            model, _ = mlx_load(str(path))
            nll = per_seq_nll(model, tokens)
            npy = RESULTS_DIR / f"p1_nll_{domain}_{mid.replace('@','_')}.npy"
            np.save(npy, nll)
            nlls[mid] = nll
            out["domains"][domain][mid] = {
                "ppl": float(np.exp(np.mean(nll))),
                "npy": str(npy),
            }
            del model
            release_mlx()
        # pairwise vs uniform if present
        if "uniform_int4" in nlls:
            for mid, nll in nlls.items():
                if mid == "uniform_int4":
                    continue
                out["domains"][domain][f"boot_u4_minus_{mid}"] = bootstrap_delta(
                    nlls["uniform_int4"], nll
                )
    path = RESULTS_DIR / "p1_eval.json"
    save_json(path, out)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["sweep", "analyze", "pack", "eval", "all"], default="all")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cal-n", type=int, default=8)
    ap.add_argument("--cal-len", type=int, default=512)
    ap.add_argument("--n-eval", type=int, default=64)
    ap.add_argument("--budgets", default="3.5,4.0,4.5")
    args = ap.parse_args()

    if args.smoke:
        args.cal_n = min(args.cal_n, 2)
        args.cal_len = min(args.cal_len, 128)
        args.n_eval = 2

    tag = f"p1_c4_{args.cal_n}x{args.cal_len}"
    sens = RESULTS_DIR / f"p1_sensitivity_{tag}.jsonl"
    budgets = [float(x) for x in args.budgets.split(",")]

    if args.stage in ("sweep", "all"):
        sens = stage_sweep(smoke=args.smoke, cal_n=args.cal_n, cal_len=args.cal_len)
    if args.stage in ("analyze", "all"):
        if not sens.exists():
            raise SystemExit(f"missing {sens}")
        stage_analyze(sens, tag)
    if args.stage in ("pack", "all") and not args.smoke:
        stage_pack(sens, tag, budgets)
    if args.stage in ("eval", "all") and not args.smoke:
        pack = RESULTS_DIR / "p1_knapsack_pack.json"
        stage_eval(pack, n_eval=args.n_eval, smoke=False)
    if args.smoke and args.stage in ("analyze", "all"):
        # write a tiny smoke marker
        save_json(RESULTS_DIR / "p1_smoke_ok.json", {"ok": True, "tag": tag, "git": _git()})
    print("P1 done", flush=True)


if __name__ == "__main__":
    main()
