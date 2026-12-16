#!/usr/bin/env python3
"""E1: why fake vs genuine diverge — recon MSE + fake-MLX-exact Spearman."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts._e_common import (  # noqa: E402
    LiveTicker,
    add_common_args,
    git_rev,
    load_jsonl,
    mem_sizes,
    save_json,
    spearman,
)
from src.config import DEFAULT_GROUP_SIZE, PRIMARY_MODEL, RESULTS_DIR, SEED  # noqa: E402
from src.data import get_c4_cal_chunks  # noqa: E402
from src.metrics import next_token_nll, spill_ref_logprobs_fp16  # noqa: E402
from src.mlx_quant import release_mlx  # noqa: E402
from src.model_io import _child, linear_name_map, quantizable_names, try_load_primary  # noqa: E402
from src.quantize import fake_quantize_weight  # noqa: E402
from src.safety import register_flush  # noqa: E402
import gc
import shutil

BITS = (3, 4, 5, 6, 8)
OUT_JSONL = RESULTS_DIR / "e1_mechanism.jsonl"
OUT_JSON = RESULTS_DIR / "e1_mechanism.json"


def set_linear(model, name: str, module) -> None:
    parts = name.split(".")
    obj_root = model.model if hasattr(model, "model") else model
    layer = obj_root.layers[int(parts[1])]
    parent = _child(layer, parts[2])
    setattr(parent, parts[3], module)


def mlx_dequant(orig_w: mx.array, bits: int, gs: int) -> tuple[mx.array, mx.array, mx.array]:
    out_f, in_f = int(orig_w.shape[0]), int(orig_w.shape[1])
    tmp = nn.Linear(in_f, out_f, bias=False)
    tmp.weight = orig_w.astype(tmp.weight.dtype)
    ql = nn.QuantizedLinear.from_linear(tmp, group_size=gs, bits=bits, mode="affine")
    # round scales/biases to storage dtype (fake-MLX-exact)
    scales = ql.scales.astype(ql.scales.dtype)
    biases = ql.biases.astype(ql.biases.dtype)
    dq = mx.dequantize(ql.weight, scales, biases, group_size=gs, bits=bits, mode="affine")
    return dq, scales, biases


def recon_mse(orig_w: mx.array, bits: int, gs: int) -> dict:
    fake = fake_quantize_weight(orig_w, bits=bits, group_size=gs)
    dq, _, _ = mlx_dequant(orig_w, bits, gs)
    o32 = orig_w.astype(mx.float32)
    f32 = fake.astype(mx.float32)
    d32 = dq.astype(mx.float32)
    return {
        "mse_fake_vs_fp": float(mx.mean((f32 - o32) ** 2)),
        "mse_mlx_vs_fp": float(mx.mean((d32 - o32) ** 2)),
        "mse_fake_vs_mlx": float(mx.mean((f32 - d32) ** 2)),
    }


def measure_kl(model, cal, baseline_paths: list[str]) -> float:
    """Streaming KL vs spilled fp16 ref log-probs — never hold full-vocab batch in RAM."""
    kls = []
    for bi, path in enumerate(baseline_paths):
        log_p = mx.array(np.load(path).astype(np.float32))
        _, logits = next_token_nll(model, cal[bi : bi + 1])
        mx.eval(logits)
        log_q = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        mx.eval(log_q)
        p = mx.exp(log_p)
        kl = mx.sum(p * (log_p - log_q), axis=-1)
        mx.eval(kl)
        kls.append(float(kl.mean()))
        del log_p, logits, log_q, p, kl
        try:
            mx.clear_cache()
        except Exception:
            pass
        gc.collect()
    return float(np.mean(kls)) if kls else 0.0


def load_done(path: Path) -> set:
    done = set()
    for r in load_jsonl(path):
        done.add((r["name"], int(r["bits"]), r["kind"]))
    return done


def summarize(rows: list[dict]) -> dict:
    by_bit: dict = {}
    mse_acc: dict = {str(b): [] for b in BITS}
    for r in rows:
        b = str(int(r["bits"]))
        by_bit.setdefault(b, {}).setdefault(r["name"], {})[r["kind"]] = r
        if r["kind"] == "genuine" and "mse_fake_vs_mlx" in r:
            mse_acc[b].append(r["mse_fake_vs_mlx"])

    spearman_by_bit = {}
    for b, mods in by_bit.items():
        exact, gen = [], []
        for kinds in mods.values():
            if "fake_mlx_exact" in kinds and "genuine" in kinds:
                exact.append(kinds["fake_mlx_exact"]["kl"])
                gen.append(kinds["genuine"]["kl"])
        spearman_by_bit[b] = spearman(exact, gen) if exact else float("nan")

    mse_summary = {
        b: {
            "n": len(v),
            "mean_mse_fake_vs_mlx": float(np.mean(v)) if v else None,
        }
        for b, v in mse_acc.items()
    }
    return {"spearman_by_bit": spearman_by_bit, "mse_summary": mse_summary}


def main() -> None:
    ap = add_common_args(argparse.ArgumentParser())
    args = ap.parse_args()

    from src.safety import init_safety

    init_safety(light=bool(args.smoke))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        stub_rows = [
            {
                "name": "layers.0.mlp.down_proj",
                "bits": 4,
                "kind": k,
                "kl": 0.01 if k != "genuine" else 0.012,
                "n_weights": 1000,
                "mse_fake_vs_fp": 1e-6,
                "mse_mlx_vs_fp": 1e-6,
                "mse_fake_vs_mlx": 1e-8,
            }
            for k in ("fake", "fake_mlx_exact", "genuine")
        ]
        with OUT_JSONL.open("w") as f:
            for r in stub_rows:
                f.write(json.dumps(r) + "\n")
        summ = summarize(stub_rows)
        save_json(
            OUT_JSON,
            {**summ, "smoke": True, "ok": True, "git_commit": git_rev()},
        )
        print("E1 smoke ok", flush=True)
        return

    cal_n, cal_len, _, _ = mem_sizes(args.mem_tier, smoke=False)
    np.random.seed(SEED)
    mx.random.seed(SEED)

    model, tokenizer, model_id = try_load_primary()
    cal, cal_meta = get_c4_cal_chunks(tokenizer, n_seq=cal_n, seq_len=cal_len, seed=SEED)
    names = quantizable_names(model)
    bits_list = list(BITS)
    # §0.7 B: spill ref log-probs; never cache full-vocab logits for the eval set
    spill_dir = RESULTS_DIR / "tmp" / f"e1_ref_logprob_t{args.mem_tier}"
    if spill_dir.exists():
        shutil.rmtree(spill_dir, ignore_errors=True)
    baseline_paths = spill_ref_logprobs_fp16(
        model, cal, str(spill_dir), max_seq=int(cal.shape[0])
    )
    release_mlx()
    gc.collect()

    done = load_done(OUT_JSONL)
    jobs = []
    for n in names:
        for b in bits_list:
            for kind in ("fake", "fake_mlx_exact", "genuine"):
                if (n, b, kind) not in done:
                    jobs.append((n, b, kind))
    total = len(done) + len(jobs)
    live = LiveTicker("e1_mechanism", rows_total=total)
    live.tick(len(done), force=True)

    partial = {"n_done": len(done)}

    def _flush():
        partial["n_done"] = partial.get("n_done", 0)
        save_json(RESULTS_DIR / "e1_mechanism_partial.json", partial)
        live.tick(partial["n_done"])

    register_flush(_flush)

    for ji, (name, bits, kind) in enumerate(jobs):
        orig = linear_name_map(model)[name]
        orig_w = orig.weight
        row = {
            "tag": "e1",
            "model_id": model_id,
            "cal_meta": cal_meta,
            "name": name,
            "bits": bits,
            "kind": kind,
            "n_weights": int(orig_w.size),
            "git_commit": git_rev(),
            "seed": SEED,
        }
        row.update(recon_mse(orig_w, bits, DEFAULT_GROUP_SIZE))
        if kind == "fake":
            orig.weight = fake_quantize_weight(orig_w, bits=bits, group_size=DEFAULT_GROUP_SIZE)
            mx.eval(orig.weight)
            row["kl"] = measure_kl(model, cal, baseline_paths)
            orig.weight = orig_w
            mx.eval(orig.weight)
        elif kind == "fake_mlx_exact":
            dq, _, _ = mlx_dequant(orig_w, bits, DEFAULT_GROUP_SIZE)
            orig.weight = dq.astype(orig_w.dtype)
            mx.eval(orig.weight)
            row["kl"] = measure_kl(model, cal, baseline_paths)
            orig.weight = orig_w
            mx.eval(orig.weight)
        else:
            qlin = nn.QuantizedLinear.from_linear(
                orig, group_size=DEFAULT_GROUP_SIZE, bits=bits, mode="affine"
            )
            set_linear(model, name, qlin)
            row["kl"] = measure_kl(model, cal, baseline_paths)
            set_linear(model, name, orig)

        with OUT_JSONL.open("a") as f:
            f.write(json.dumps(row) + "\n")
        partial["n_done"] = partial.get("n_done", 0) + 1
        live.tick(partial["n_done"])
        if (ji + 1) % 10 == 0:
            release_mlx()
            gc.collect()
            print(f"E1 [{ji+1}/{len(jobs)}] {kind} {name} b{bits} kl={row['kl']:.5f}", flush=True)

    rows = load_jsonl(OUT_JSONL)
    summ = summarize(rows)
    save_json(
        OUT_JSON,
        {
            **summ,
            "model_id": PRIMARY_MODEL,
            "n_rows": len(rows),
            "git_commit": git_rev(),
            "mem_tier": args.mem_tier,
        },
    )
    del model
    release_mlx()
    shutil.rmtree(spill_dir, ignore_errors=True)
    live.done()
    print("E1 done", summ.get("spearman_by_bit"), flush=True)


if __name__ == "__main__":
    main()
