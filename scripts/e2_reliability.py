#!/usr/bin/env python3
"""E2: split-set reliability — cal B (seed 1042) vs A; disattenuated Spearman."""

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
    SEED_B,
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
from src.metrics import cache_baseline_logits, mean_token_kl, next_token_nll  # noqa: E402
from src.mlx_quant import release_mlx  # noqa: E402
from src.model_io import _child, linear_name_map, quantizable_names, try_load_primary  # noqa: E402
from src.quantize import fake_quantize_weight  # noqa: E402
from src.safety import register_flush  # noqa: E402

BITS = (3, 4, 5, 6, 8)
CAL_B_JSONL = RESULTS_DIR / "p1_sensitivity_calB.jsonl"
OUT_JSON = RESULTS_DIR / "e2_reliability.json"
CAL_A_JSONL = RESULTS_DIR / "p1_sensitivity_p1_c4_8x512.jsonl"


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


def load_done(path: Path) -> set:
    done = set()
    for r in load_jsonl(path):
        done.add((r["name"], int(r["bits"]), r["kind"]))
    return done


def index_sens(rows: list[dict], *, tag_filter=None) -> dict:
    """(name, bits, kind) -> kl"""
    out = {}
    for r in rows:
        if tag_filter and r.get("tag") != tag_filter and "calB" not in str(r.get("tag", "")):
            # accept calB rows without strict tag
            if tag_filter == "calB" and r.get("cal_seed") != SEED_B:
                continue
        out[(r["name"], int(r["bits"]), r["kind"])] = float(r["kl"])
    return out


def compute_reliability(rows_a: list[dict], rows_b: list[dict]) -> dict:
    idx_a = {(r["name"], int(r["bits"]), r["kind"]): float(r["kl"]) for r in rows_a}
    idx_b = {(r["name"], int(r["bits"]), r["kind"]): float(r["kl"]) for r in rows_b}
    per_bit = {}
    for bits in BITS:
        fake_a, fake_b, gen_a, gen_b = [], [], [], []
        names = set()
        for (name, b, kind), kl in idx_a.items():
            if b != bits:
                continue
            names.add(name)
        for name in sorted(names):
            fa = idx_a.get((name, bits, "fake"))
            fb = idx_b.get((name, bits, "fake"))
            ga = idx_a.get((name, bits, "genuine"))
            gb = idx_b.get((name, bits, "genuine"))
            if fa is not None and fb is not None:
                fake_a.append(fa)
                fake_b.append(fb)
            if ga is not None and gb is not None:
                gen_a.append(ga)
                gen_b.append(gb)
        rel_f = spearman(fake_a, fake_b) if len(fake_a) >= 2 else float("nan")
        rel_g = spearman(gen_a, gen_b) if len(gen_a) >= 2 else float("nan")
        # raw Spearman(fake,genuine) on set A
        fake_raw, gen_raw = [], []
        for name in sorted(names):
            fa = idx_a.get((name, bits, "fake"))
            ga = idx_a.get((name, bits, "genuine"))
            if fa is not None and ga is not None:
                fake_raw.append(fa)
                gen_raw.append(ga)
        raw = spearman(fake_raw, gen_raw) if len(fake_raw) >= 2 else float("nan")
        # disattenuated = raw / sqrt(rel_f * rel_g)
        denom = np.sqrt(max(rel_f, 0) * max(rel_g, 0)) if np.isfinite(rel_f) and np.isfinite(rel_g) else 0
        dis = float(raw / denom) if denom > 1e-12 and np.isfinite(raw) else float("nan")
        # high-KL: top quartile by genuine on A
        if gen_raw:
            thr = float(np.percentile(gen_raw, 75))
            hf, hg = [], []
            for name in sorted(names):
                fa = idx_a.get((name, bits, "fake"))
                ga = idx_a.get((name, bits, "genuine"))
                if fa is None or ga is None or ga < thr:
                    continue
                hf.append(fa)
                hg.append(ga)
            high = spearman(hf, hg) if len(hf) >= 2 else float("nan")
        else:
            high = float("nan")
        per_bit[str(bits)] = {
            "reliability_fake": rel_f,
            "reliability_genuine": rel_g,
            "raw_spearman": raw,
            "disattenuated": dis,
            "high_kl_spearman": high,
            "n_fake": len(fake_a),
            "n_genuine": len(gen_a),
        }
    return {"per_bit": per_bit}


def sweep_cal_b(*, smoke: bool, mem_tier: int) -> Path:
    cal_n, cal_len, _, _ = mem_sizes(mem_tier, smoke=smoke)
    tag = f"calB_{cal_n}x{cal_len}"
    model, tokenizer, model_id = try_load_primary()
    cal, cal_meta = get_c4_cal_chunks(tokenizer, n_seq=cal_n, seq_len=cal_len, seed=SEED_B)
    names = quantizable_names(model)
    bits_list = list(BITS)
    if smoke:
        names = names[:2]
        bits_list = [4, 8]
        cal = cal[:1]
    baseline = cache_baseline_logits(model, cal, batch_size=1)
    done = load_done(CAL_B_JSONL)
    jobs = []
    for n in names:
        for b in bits_list:
            for kind in ("fake", "genuine"):
                if (n, b, kind) not in done:
                    jobs.append((n, b, kind))
    live = LiveTicker("e2_reliability", rows_total=len(done) + len(jobs))
    live.tick(len(done), force=True)
    partial = {"n_done": len(done)}

    def _flush():
        save_json(RESULTS_DIR / "e2_partial.json", partial)
        live.tick(partial["n_done"])

    register_flush(_flush)

    for ji, (name, bits, kind) in enumerate(jobs):
        orig = linear_name_map(model)[name]
        orig_w = orig.weight
        row = {
            "tag": tag,
            "cal_seed": SEED_B,
            "model_id": model_id,
            "cal_meta": cal_meta,
            "name": name,
            "bits": bits,
            "kind": kind,
            "n_weights": int(orig_w.size),
            "git_commit": git_rev(),
        }
        if kind == "fake":
            orig.weight = fake_quantize_weight(orig_w, bits=bits, group_size=DEFAULT_GROUP_SIZE)
            mx.eval(orig.weight)
            row["kl"] = measure_kl(model, cal, baseline)
            orig.weight = orig_w
            mx.eval(orig.weight)
        else:
            qlin = nn.QuantizedLinear.from_linear(
                orig, group_size=DEFAULT_GROUP_SIZE, bits=bits, mode="affine"
            )
            set_linear(model, name, qlin)
            row["kl"] = measure_kl(model, cal, baseline)
            set_linear(model, name, orig)
        with CAL_B_JSONL.open("a") as f:
            f.write(json.dumps(row) + "\n")
        partial["n_done"] += 1
        live.tick(partial["n_done"])
        if (ji + 1) % 20 == 0:
            release_mlx()
    del model
    release_mlx()
    live.done()
    return CAL_B_JSONL


def main() -> None:
    ap = add_common_args(argparse.ArgumentParser())
    args = ap.parse_args()

    from src.safety import init_safety

    init_safety(light=bool(args.smoke))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        # tiny A/B stubs
        names = ["layers.0.mlp.down_proj", "layers.0.self_attn.q_proj"]
        rows_a, rows_b = [], []
        rng = np.random.default_rng(0)
        for name in names:
            for b in (4, 8):
                for kind in ("fake", "genuine"):
                    base = float(rng.random())
                    rows_a.append({"name": name, "bits": b, "kind": kind, "kl": base})
                    rows_b.append({"name": name, "bits": b, "kind": kind, "kl": base + 0.01 * rng.random()})
        with CAL_B_JSONL.open("w") as f:
            for r in rows_b:
                f.write(json.dumps({**r, "cal_seed": SEED_B, "tag": "calB_smoke"}) + "\n")
        out = compute_reliability(rows_a, rows_b)
        out.update({"smoke": True, "ok": True, "git_commit": git_rev()})
        save_json(OUT_JSON, out)
        print("E2 smoke ok", flush=True)
        return

    sweep_cal_b(smoke=False, mem_tier=args.mem_tier)
    rows_b = load_jsonl(CAL_B_JSONL)
    if not CAL_A_JSONL.exists():
        # fallback: any p1 sensitivity
        alts = sorted(RESULTS_DIR.glob("p1_sensitivity_*.jsonl"))
        if not alts:
            raise SystemExit("missing cal A sensitivity jsonl")
        rows_a = load_jsonl(alts[0])
    else:
        rows_a = load_jsonl(CAL_A_JSONL)
    out = compute_reliability(rows_a, rows_b)
    out.update({"model_id": PRIMARY_MODEL, "cal_b_seed": SEED_B, "git_commit": git_rev()})
    save_json(OUT_JSON, out)
    print("E2 done", flush=True)


if __name__ == "__main__":
    main()
