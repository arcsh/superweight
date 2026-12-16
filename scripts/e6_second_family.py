#!/usr/bin/env python3
"""E6: SmolLM2-1.7B genuine sens {3,4,8}; kn vs U; mixed_4_6 + budget-matched kn."""

from __future__ import annotations

import argparse
import json
import sys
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

MODEL_ID = "HuggingFaceTB/SmolLM2-1.7B"
TAG = "smol17"
BITS = (3, 4, 8)
OUT = RESULTS_DIR / "e6_smol17.json"
SENS = RESULTS_DIR / f"e6_sensitivity_{TAG}.jsonl"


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


def eval_ppl(path: Path, tok, n_eval: int, eval_len: int) -> dict:
    suite = get_eval_suite(tok, n_seq=n_eval, seq_len=eval_len)
    model, _ = mlx_load(str(path))
    out = {}
    for domain, payload in suite.items():
        if domain == "code_humaneval_mbpp":
            continue
        tokens = payload["tokens"]
        nlls = []
        for i in range(int(tokens.shape[0])):
            nll, _ = next_token_nll(model, tokens[i : i + 1])
            mx.eval(nll)
            nlls.append(float(nll.mean()))
        out[domain] = float(np.exp(np.mean(nlls)))
    del model
    release_mlx()
    return out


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
                "kn_4.5": {"ppl_wikitext": 20.0, "mb": 800},
                "u4": {"ppl_wikitext": 21.0, "mb": 820},
                "kn_4.0": {"ppl_wikitext": 22.0, "mb": 750},
                "mixed_4_6": {"skipped": "smoke"},
                "kn_matched_mixed": {"skipped": "smoke"},
                "smoke": True,
                "ok": True,
                "git_commit": git_rev(),
            },
        )
        print("E6 smoke ok", flush=True)
        return

    # mem-tier: Smol 1.7B ≈ primary; tier>=1 shrinks cal
    cal_n, cal_len, n_eval, eval_len = mem_sizes(max(args.mem_tier, 0), smoke=False)
    if args.mem_tier >= 1:
        cal_n, cal_len = min(cal_n, 4), min(cal_len, 256)

    model, tokenizer = mlx_load(MODEL_ID)
    check_model_fits(1_700_000_000, "bfloat16")
    cal, cal_meta = get_c4_cal_chunks(tokenizer, n_seq=cal_n, seq_len=cal_len, seed=SEED)
    names = quantizable_names(model)
    baseline = cache_baseline_logits(model, cal, batch_size=1)

    done = {(r["name"], int(r["bits"])) for r in load_jsonl(SENS)}
    jobs = [(n, b) for n in names for b in BITS if (n, b) not in done]
    live = LiveTicker("e6_second_family", rows_total=len(done) + len(jobs) + 6)
    partial = {"n_done": len(done)}

    def _flush():
        save_json(RESULTS_DIR / "e6_partial.json", partial)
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
        row = {
            "model_id": MODEL_ID,
            "name": name,
            "bits": b,
            "kind": "genuine",
            "kl": kl,
            "n_weights": int(orig.weight.size),
            "cal_meta": cal_meta,
        }
        with SENS.open("a") as f:
            f.write(json.dumps(row) + "\n")
        partial["n_done"] += 1
        live.tick(partial["n_done"])

    items = build_items_from_rows(load_jsonl(SENS), kind="genuine")
    total_w = sum(it["n_weights"] for it in items)
    result = {"model_id": MODEL_ID, "tag": TAG, "git_commit": git_rev(), "cal_meta": cal_meta}

    # kn @ ~4.5 and ~4.0
    for bud, key in ((4.5, "kn_4.5"), (4.0, "kn_4.0")):
        alloc = solve_knapsack(items, bud * total_w / 8.0, bit_choices=(2, 3, 4, 8))
        dest = CHECKPOINTS_DIR / f"e6_{TAG}_{key}"
        if not (dest / "config.json").exists():
            bit_map = {knapsack_key_to_mlx_path(k): int(v) for k, v in alloc.items()}
            quantize_and_save(model, MODEL_ID, dest, bit_map=bit_map)
        result[key] = {
            "eff_bits": total_eff_bits(alloc, items),
            "mb": mb_of(dest),
            "bytes": dir_bytes(dest),
            "checkpoint": str(dest),
            "eval": eval_ppl(dest, tokenizer, n_eval, eval_len),
        }
        live.tick(partial["n_done"] + 1)

    # uniform 4
    u4 = CHECKPOINTS_DIR / f"e6_{TAG}_uniform-int4"
    if not (u4 / "config.json").exists():
        # need fresh fp model
        del model
        release_mlx()
        model, tokenizer = mlx_load(MODEL_ID)
        quantize_and_save(model, MODEL_ID, u4, uniform_bits=4)
    result["u4"] = {
        "mb": mb_of(u4),
        "bytes": dir_bytes(u4),
        "checkpoint": str(u4),
        "eval": eval_ppl(u4, tokenizer, n_eval, eval_len),
    }

    # mixed_4_6 if convertible
    mixed = CHECKPOINTS_DIR / f"e6_{TAG}_mixed_4_6"
    result["mixed_4_6"] = {"checkpoint": str(mixed)}
    try:
        if not (mixed / "config.json").exists():
            import subprocess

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
            result["mixed_4_6"].update(
                {
                    "mb": mb_of(mixed),
                    "bytes": dir_bytes(mixed),
                    "eval": eval_ppl(mixed, tokenizer, n_eval, eval_len),
                }
            )
            # budget-matched knapsack to mixed bytes
            target_bytes = dir_bytes(mixed)
            alloc_m = solve_knapsack(items, float(target_bytes), bit_choices=(2, 3, 4, 8))
            dest_m = CHECKPOINTS_DIR / f"e6_{TAG}_kn_matched_mixed"
            if not (dest_m / "config.json").exists():
                del model
                release_mlx()
                model, tokenizer = mlx_load(MODEL_ID)
                bit_map = {knapsack_key_to_mlx_path(k): int(v) for k, v in alloc_m.items()}
                quantize_and_save(model, MODEL_ID, dest_m, bit_map=bit_map)
            result["kn_matched_mixed"] = {
                "mb": mb_of(dest_m),
                "bytes": dir_bytes(dest_m),
                "target_bytes": target_bytes,
                "eval": eval_ppl(dest_m, tokenizer, n_eval, eval_len),
            }
        else:
            result["mixed_4_6"]["error"] = "convert failed"
            result["kn_matched_mixed"] = {"skipped": "no mixed_4_6"}
    except Exception as e:
        result["mixed_4_6"]["error"] = repr(e)
        result["kn_matched_mixed"] = {"skipped": repr(e)}

    try:
        del model
    except Exception:
        pass
    release_mlx()
    # flatten ppl_wikitext for convenience
    for k in ("kn_4.5", "kn_4.0", "u4", "mixed_4_6", "kn_matched_mixed"):
        ev = (result.get(k) or {}).get("eval") or {}
        if "wikitext2_test" in ev:
            result[k]["ppl_wikitext"] = ev["wikitext2_test"]
    save_json(OUT, result)
    live.done()
    print("E6 done", flush=True)


if __name__ == "__main__":
    main()
