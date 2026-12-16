#!/usr/bin/env python3
"""E3: size-matched Pareto frontier for Qwen3-1.7B (MB, bpw, PPL)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import load as mlx_load

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts._e_common import (  # noqa: E402
    LiveTicker,
    add_common_args,
    bootstrap_delta,
    bpw_from_bytes,
    dir_bytes,
    git_rev,
    mb_of,
    mem_sizes,
    save_json,
)
from src.config import DEFAULT_GROUP_SIZE, PRIMARY_MODEL, RESULTS_DIR, SEED  # noqa: E402
from src.data import get_eval_suite  # noqa: E402
from src.knapsack import solve_knapsack, total_eff_bits  # noqa: E402
from src.metrics import next_token_nll  # noqa: E402
from src.mlx_quant import (  # noqa: E402
    CHECKPOINTS_DIR,
    knapsack_key_to_mlx_path,
    quantize_and_save,
    release_mlx,
)
from src.model_io import try_load_primary  # noqa: E402
from scripts._e_common import build_items_from_rows, load_jsonl  # noqa: E402

OUT = RESULTS_DIR / "e3_pareto.json"
SENS = RESULTS_DIR / "p1_sensitivity_p1_c4_8x512.jsonl"
N_PARAMS_1_7B = 1_720_000_000  # approx; refine from model if loaded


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


def ensure_pack(kind: str, budget: float, items: list) -> Path:
    dest = CHECKPOINTS_DIR / f"e3_qwen3-1.7b_{kind}_b{budget}"
    # reuse p1 packs if present
    alt = CHECKPOINTS_DIR / f"p1_qwen3-1.7b_{kind}_b{budget}"
    if (alt / "config.json").exists():
        return alt
    if (dest / "config.json").exists():
        return dest
    total_w = sum(it["n_weights"] for it in items)
    alloc = solve_knapsack(items, budget * total_w / 8.0, bit_choices=(2, 3, 4, 8))
    bit_map = {knapsack_key_to_mlx_path(k): int(v) for k, v in alloc.items()}
    model, _ = mlx_load(PRIMARY_MODEL)
    quantize_and_save(model, PRIMARY_MODEL, dest, bit_map=bit_map, group_size=DEFAULT_GROUP_SIZE)
    del model
    release_mlx()
    return dest


def main() -> None:
    ap = add_common_args(argparse.ArgumentParser())
    args = ap.parse_args()

    from src.safety import init_safety

    init_safety(light=bool(args.smoke))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        points = [
            {"method": "uniform_int4", "mb": 900.0, "bpw": 4.2, "ppl_wikitext": 12.4, "ppl_c4": 17.0},
            {"method": "genuine@4.5", "mb": 905.0, "bpw": 4.5, "ppl_wikitext": 12.1, "ppl_c4": 17.5},
            {"method": "fake@4.5", "mb": 905.0, "bpw": 4.5, "ppl_wikitext": 11.9, "ppl_c4": 17.2},
        ]
        matched = [
            {
                "mb_a": 900.0,
                "mb_b": 905.0,
                "delta_ppl": 0.3,
                "ci_lo": 0.1,
                "ci_hi": 0.5,
                "a": "uniform_int4",
                "b": "genuine@4.5",
            }
        ]
        save_json(
            OUT,
            {
                "points": points,
                "matched_pairs": matched,
                "smoke": True,
                "ok": True,
                "git_commit": git_rev(),
            },
        )
        print("E3 smoke ok", flush=True)
        return

    _, _, n_eval, eval_len = mem_sizes(args.mem_tier, smoke=False)
    live = LiveTicker("e3_pareto", rows_total=12)
    live.tick(0, force=True)

    # Prefer existing p1 eval numbers; pack missing only if needed
    p1_eval = RESULTS_DIR / "p1_eval.json"
    p1_pack = RESULTS_DIR / "p1_knapsack_pack.json"
    points = []
    nlls_wt: dict[str, np.ndarray] = {}
    nlls_c4: dict[str, np.ndarray] = {}
    sizes: dict[str, Path] = {}

    # catalog checkpoints
    u4 = CHECKPOINTS_DIR / "qwen3-1.7b-uniform-int4"
    if u4.exists():
        sizes["uniform_int4"] = u4
    for recipe in ("mixed_2_6", "mixed_3_4", "mixed_3_6", "mixed_4_6"):
        p = CHECKPOINTS_DIR / f"qwen3-1.7b-{recipe}"
        if p.exists():
            sizes[recipe] = p
    if p1_pack.exists():
        pack = json.loads(p1_pack.read_text())
        for key, row in (pack.get("budgets") or {}).items():
            cp = row.get("checkpoint")
            if cp and Path(cp).exists():
                sizes[key] = Path(cp)

    # if genuine packs missing and sens exists, build them
    if SENS.exists():
        rows = load_jsonl(SENS)
        for kind in ("fake", "genuine"):
            items = build_items_from_rows(rows, kind=kind)
            if not items:
                continue
            for bud in (3.5, 4.0, 4.5):
                key = f"{kind}@{bud}"
                if key not in sizes:
                    try:
                        sizes[key] = ensure_pack(kind, bud, items)
                    except Exception as e:
                        print(f"E3 pack skip {key}: {e}", flush=True)

    # n_params from fp16 checkpoint bytes / 2 if possible
    n_params = N_PARAMS_1_7B
    try:
        _, tok, _ = try_load_primary()
        del _
        release_mlx()
    except Exception:
        tok = None
        from mlx_lm import load as _load

        _, tok = _load(PRIMARY_MODEL)
        release_mlx()

    suite = get_eval_suite(tok, n_seq=n_eval, seq_len=eval_len)
    # reuse saved nlls from p1 when present
    for mid, path in list(sizes.items()):
        live.tick(live.rows_done + 1)
        wt_npy = RESULTS_DIR / f"p1_nll_wikitext2_test_{mid.replace('@', '_')}.npy"
        c4_npy = RESULTS_DIR / f"p1_nll_c4_heldout_{mid.replace('@', '_')}.npy"
        # also p0b naming
        if not wt_npy.exists():
            wt_npy = RESULTS_DIR / f"p0b_nll_wikitext2_test_{mid}.npy"
        if not c4_npy.exists():
            c4_npy = RESULTS_DIR / f"p0b_nll_c4_heldout_{mid}.npy"

        if wt_npy.exists() and c4_npy.exists():
            nll_wt = np.load(wt_npy)
            nll_c4 = np.load(c4_npy)
        else:
            print(f"E3 eval {mid}...", flush=True)
            model, _ = mlx_load(str(path))
            nll_wt = per_seq_nll(model, suite["wikitext2_test"]["tokens"])
            nll_c4 = per_seq_nll(model, suite["c4_heldout"]["tokens"])
            np.save(RESULTS_DIR / f"e3_nll_wt_{mid.replace('@', '_')}.npy", nll_wt)
            np.save(RESULTS_DIR / f"e3_nll_c4_{mid.replace('@', '_')}.npy", nll_c4)
            del model
            release_mlx()

        nbytes = dir_bytes(path)
        points.append(
            {
                "method": mid,
                "mb": mb_of(path),
                "bpw": bpw_from_bytes(nbytes, n_params),
                "ppl_wikitext": float(np.exp(np.mean(nll_wt))),
                "ppl_c4": float(np.exp(np.mean(nll_c4))),
                "bytes": nbytes,
                "path": str(path),
            }
        )
        nlls_wt[mid] = nll_wt
        nlls_c4[mid] = nll_c4

    # matched pairs: |mb_a - mb_b| / mean <= 0.5%
    matched = []
    keys = list(nlls_wt.keys())
    for i, a in enumerate(keys):
        for b in keys[i + 1 :]:
            pa = next(p for p in points if p["method"] == a)
            pb = next(p for p in points if p["method"] == b)
            mean_mb = 0.5 * (pa["mb"] + pb["mb"])
            if mean_mb <= 0:
                continue
            if abs(pa["mb"] - pb["mb"]) / mean_mb > 0.005:
                continue
            boot = bootstrap_delta(nlls_wt[a], nlls_wt[b])
            matched.append(
                {
                    "a": a,
                    "b": b,
                    "mb_a": pa["mb"],
                    "mb_b": pb["mb"],
                    "delta_ppl": boot["delta_ppl"],
                    "ci_lo": boot["ci_lo"],
                    "ci_hi": boot["ci_hi"],
                    "domain": "wikitext2_test",
                }
            )

    # also pull p1_eval domain ppls if points empty
    if not points and p1_eval.exists():
        ev = json.loads(p1_eval.read_text())
        for domain, models in (ev.get("domains") or {}).items():
            for mid, row in models.items():
                if not isinstance(row, dict) or "ppl" not in row:
                    continue
                # fill later — skip incomplete

    save_json(
        OUT,
        {
            "points": points,
            "matched_pairs": matched,
            "n_params": n_params,
            "git_commit": git_rev(),
        },
    )
    live.done()
    print(f"E3 done points={len(points)} matched={len(matched)}", flush=True)


if __name__ == "__main__":
    main()
