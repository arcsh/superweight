#!/usr/bin/env python3
"""E7: Qwen3-4B genuine 8×512 {3,4,8}; kn@4.5 vs U4; mixed_4_6 vs budget-matched."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm import load as mlx_load

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts._e_common import (  # noqa: E402
    LiveTicker,
    add_common_args,
    build_items_from_rows,
    dir_bytes,
    git_rev,
    load_jsonl,
    mb_of,
    mem_sizes,
    save_json,
)
from src.config import DEFAULT_GROUP_SIZE, RESULTS_DIR, SEED  # noqa: E402
from src.data import get_c4_cal_chunks, get_eval_suite  # noqa: E402
from src.knapsack import solve_knapsack, total_eff_bits  # noqa: E402
from src.metrics import cache_baseline_logits, mean_token_kl, next_token_nll  # noqa: E402
from src.mlx_quant import (  # noqa: E402
    CHECKPOINTS_DIR,
    knapsack_key_to_mlx_path,
    quantize_and_save,
    release_mlx,
)
from src.model_io import _child, linear_name_map, quantizable_names  # noqa: E402
from src.safety import check_model_fits, register_flush  # noqa: E402

MODEL_ID = "Qwen/Qwen3-4B-Base"
TAG = "qwen4b"
BITS = (3, 4, 8)
OUT = RESULTS_DIR / "e7_qwen4b.json"
SENS = RESULTS_DIR / f"e7_sensitivity_{TAG}.jsonl"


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


def eval_wt(path: Path, tok, n_eval: int, eval_len: int) -> float:
    suite = get_eval_suite(tok, n_seq=n_eval, seq_len=eval_len)
    model, _ = mlx_load(str(path))
    tokens = suite["wikitext2_test"]["tokens"]
    nlls = []
    for i in range(int(tokens.shape[0])):
        nll, _ = next_token_nll(model, tokens[i : i + 1])
        mx.eval(nll)
        nlls.append(float(nll.mean()))
    del model
    release_mlx()
    return float(np.exp(np.mean(nlls)))


def main() -> None:
    ap = add_common_args(argparse.ArgumentParser())
    args = ap.parse_args()

    from src.safety import init_safety

    init_safety(light=bool(args.smoke))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        save_json(
            OUT,
            {
                "model_id": MODEL_ID,
                "kn_4.5": {"ppl_wikitext": 9.26, "mb": 2000},
                "u4": {"ppl_wikitext": 9.0, "mb": 2100},
                "kn_loses": True,
                "bit_hist": {"3": 10, "4": 50, "8": 40},
                "diagnosis": "smoke stub",
                "smoke": True,
                "ok": True,
                "git_commit": git_rev(),
            },
        )
        print("E7 smoke ok", flush=True)
        return

    # prefer full 8×512; mem-tier may shrink (document in result)
    cal_n, cal_len, n_eval, eval_len = mem_sizes(args.mem_tier, smoke=False)
    # 4B + 8×512 often OOMs → default tier0 still try; on failure shrink
    model, tokenizer = mlx_load(MODEL_ID)
    check_model_fits(4_000_000_000, "bfloat16")
    try:
        cal, cal_meta = get_c4_cal_chunks(tokenizer, n_seq=cal_n, seq_len=cal_len, seed=SEED)
        baseline = cache_baseline_logits(model, cal, batch_size=1)
    except Exception as e:
        print(f"E7 cal shrink after {e}", flush=True)
        cal_n, cal_len = 4, 256
        cal, cal_meta = get_c4_cal_chunks(tokenizer, n_seq=cal_n, seq_len=cal_len, seed=SEED)
        baseline = cache_baseline_logits(model, cal, batch_size=1)
        cal_meta = {**cal_meta, "shrunk_reason": repr(e)}

    names = quantizable_names(model)
    done = {(r["name"], int(r["bits"])) for r in load_jsonl(SENS)}
    jobs = [(n, b) for n in names for b in BITS if (n, b) not in done]
    live = LiveTicker("e7_qwen4b_fix", rows_total=len(done) + len(jobs) + 5)
    partial = {"n_done": len(done)}

    def _flush():
        save_json(RESULTS_DIR / "e7_partial.json", partial)
        live.tick(partial["n_done"])

    register_flush(_flush)
    live.tick(len(done), force=True)

    for name, b in jobs:
        orig = linear_name_map(model)[name]
        qlin = nn.QuantizedLinear.from_linear(
            orig, group_size=DEFAULT_GROUP_SIZE, bits=b, mode="affine"
        )
        set_linear(model, name, qlin)
        kl = measure_kl(model, cal, baseline)
        set_linear(model, name, orig)
        with SENS.open("a") as f:
            f.write(
                json.dumps(
                    {
                        "model_id": MODEL_ID,
                        "name": name,
                        "bits": b,
                        "kind": "genuine",
                        "kl": kl,
                        "n_weights": int(orig.weight.size),
                    }
                )
                + "\n"
            )
        partial["n_done"] += 1
        live.tick(partial["n_done"])
        if partial["n_done"] % 20 == 0:
            release_mlx()

    items = build_items_from_rows(load_jsonl(SENS), kind="genuine")
    total_w = sum(it["n_weights"] for it in items)
    alloc = solve_knapsack(items, 4.5 * total_w / 8.0, bit_choices=(2, 3, 4, 8))
    bit_hist = dict(Counter(str(v) for v in alloc.values()))

    kn = CHECKPOINTS_DIR / f"e7_{TAG}_kn_b4.5"
    if not (kn / "config.json").exists():
        bit_map = {knapsack_key_to_mlx_path(k): int(v) for k, v in alloc.items()}
        quantize_and_save(model, MODEL_ID, kn, bit_map=bit_map)

    u4 = CHECKPOINTS_DIR / f"e7_{TAG}_uniform-int4"
    # reuse p4 if present
    p4_u4 = CHECKPOINTS_DIR / "p4_qwen3-4b_uniform-int4"
    p4_kn = CHECKPOINTS_DIR / "p4_qwen3-4b_kn_b4.5"
    if (p4_u4 / "config.json").exists() and not (u4 / "config.json").exists():
        u4 = p4_u4
    if (p4_kn / "config.json").exists() and not (kn / "config.json").exists():
        kn = p4_kn
    if not (u4 / "config.json").exists():
        del model
        release_mlx()
        model, tokenizer = mlx_load(MODEL_ID)
        quantize_and_save(model, MODEL_ID, u4, uniform_bits=4)

    kn_ppl = eval_wt(kn, tokenizer, n_eval, eval_len)
    u4_ppl = eval_wt(u4, tokenizer, n_eval, eval_len)
    kn_loses = kn_ppl > u4_ppl

    result = {
        "model_id": MODEL_ID,
        "cal_meta": cal_meta,
        "kn_4.5": {
            "ppl_wikitext": kn_ppl,
            "mb": mb_of(kn),
            "bytes": dir_bytes(kn),
            "eff_bits": total_eff_bits(alloc, items),
            "checkpoint": str(kn),
        },
        "u4": {
            "ppl_wikitext": u4_ppl,
            "mb": mb_of(u4),
            "bytes": dir_bytes(u4),
            "checkpoint": str(u4),
        },
        "kn_loses": kn_loses,
        "bit_hist": bit_hist,
        "git_commit": git_rev(),
    }
    if kn_loses:
        # diagnosis: more 3-bit mass? compare to uniform effective
        n3 = int(bit_hist.get("3", 0))
        n8 = int(bit_hist.get("8", 0))
        result["diagnosis"] = (
            f"kn@4.5 PPL {kn_ppl:.3f} > U4 {u4_ppl:.3f}; "
            f"bit_hist={bit_hist} (n3={n3}, n8={n8}); "
            "likely over-aggressive 3-bit on sensitive modules or cal noise."
        )

    # mixed_4_6 + budget-matched
    mixed = CHECKPOINTS_DIR / f"e7_{TAG}_mixed_4_6"
    try:
        if not (mixed / "config.json").exists():
            mixed.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "mlx_lm",
                    "convert",
                    "--hf-path",
                    MODEL_ID,
                    "--mlx-path",
                    str(mixed),
                    "-q",
                    "--q-group-size",
                    str(DEFAULT_GROUP_SIZE),
                    "--quant-predicate",
                    "mixed_4_6",
                ],
                cwd=str(ROOT),
                check=False,
            )
        if (mixed / "config.json").exists():
            result["mixed_4_6"] = {
                "ppl_wikitext": eval_wt(mixed, tokenizer, n_eval, eval_len),
                "mb": mb_of(mixed),
                "bytes": dir_bytes(mixed),
            }
            target = float(dir_bytes(mixed))
            alloc_m = solve_knapsack(items, target, bit_choices=(2, 3, 4, 8))
            dest_m = CHECKPOINTS_DIR / f"e7_{TAG}_kn_matched_mixed"
            if not (dest_m / "config.json").exists():
                del model
                release_mlx()
                model, tokenizer = mlx_load(MODEL_ID)
                bit_map = {knapsack_key_to_mlx_path(k): int(v) for k, v in alloc_m.items()}
                quantize_and_save(model, MODEL_ID, dest_m, bit_map=bit_map)
            result["kn_matched_mixed"] = {
                "ppl_wikitext": eval_wt(dest_m, tokenizer, n_eval, eval_len),
                "mb": mb_of(dest_m),
                "bytes": dir_bytes(dest_m),
                "bit_hist": dict(Counter(str(v) for v in alloc_m.values())),
            }
    except Exception as e:
        result["mixed_4_6"] = {"error": repr(e)}

    try:
        del model
    except Exception:
        pass
    release_mlx()
    save_json(OUT, result)
    live.done()
    print("E7 done kn_loses=", kn_loses, flush=True)


if __name__ == "__main__":
    main()
