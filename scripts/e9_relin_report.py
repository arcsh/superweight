#!/usr/bin/env python3
"""E9: extract P2 relin PPL vs P1 genuine at matched size; pack+eval if missing."""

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
    dir_bytes,
    git_rev,
    mb_of,
    mem_sizes,
    save_json,
)
from src.config import PRIMARY_MODEL, RESULTS_DIR  # noqa: E402
from src.data import get_eval_suite  # noqa: E402
from src.metrics import next_token_nll  # noqa: E402
from src.mlx_quant import CHECKPOINTS_DIR, knapsack_key_to_mlx_path, quantize_and_save, release_mlx  # noqa: E402

P2 = RESULTS_DIR / "p2_relin.json"
OUT = RESULTS_DIR / "e9_relin.json"


def eval_domains(path: Path, tok, n_eval: int, eval_len: int) -> dict:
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
                "relin": {"ppl_wikitext": 14.5, "mb": 880},
                "p1_genuine_4.0": {"ppl_wikitext": 14.7, "mb": 880},
                "delta_ppl": -0.2,
                "additivity_gap": 0.01,
                "smoke": True,
                "ok": True,
                "git_commit": git_rev(),
            },
        )
        print("E9 smoke ok", flush=True)
        return

    live = LiveTicker("e9_relin_report", rows_total=3)
    live.tick(0, force=True)

    if not P2.exists():
        # run p2 quickly via import? spawn
        import subprocess

        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "p2_relin.py"), "--budget", "4.0"],
            cwd=str(ROOT),
            check=False,
        )

    p2 = json.loads(P2.read_text()) if P2.exists() else {}
    relin_cp = CHECKPOINTS_DIR / "p2_qwen3-1.7b_relin_b4.0"
    p1_cp = CHECKPOINTS_DIR / "p1_qwen3-1.7b_genuine_b4.0"

    # pack relin if alloc present but checkpoint missing
    if p2.get("final_alloc") and not (relin_cp / "config.json").exists():
        live.tick(1, force=True)
        bit_map = {knapsack_key_to_mlx_path(k): int(v) for k, v in p2["final_alloc"].items()}
        model, _ = mlx_load(PRIMARY_MODEL)
        quantize_and_save(model, PRIMARY_MODEL, relin_cp, bit_map=bit_map)
        del model
        release_mlx()

    _, _, n_eval, eval_len = mem_sizes(args.mem_tier, smoke=False)
    from src.model_io import try_load_primary

    _, tok, _ = try_load_primary()
    release_mlx()

    out = {
        "additivity_gap": p2.get("additivity_gap", None),
        "budget": p2.get("budget", 4.0),
        "git_commit": git_rev(),
    }
    # required_keys always present even if p2 empty
    if "additivity_gap" not in out:
        out["additivity_gap"] = None

    # reuse p2 eval if present
    if isinstance(p2.get("eval"), dict) and "relin" in p2["eval"]:
        out["relin"] = {
            "eval": p2["eval"]["relin"],
            "ppl_wikitext": p2["eval"]["relin"].get("wikitext2_test"),
            "mb": mb_of(relin_cp) if relin_cp.exists() else None,
            "bytes": dir_bytes(relin_cp) if relin_cp.exists() else None,
            "checkpoint": str(relin_cp),
        }
        if "p1_genuine_4.0" in p2["eval"]:
            out["p1_genuine_4.0"] = {
                "eval": p2["eval"]["p1_genuine_4.0"],
                "ppl_wikitext": p2["eval"]["p1_genuine_4.0"].get("wikitext2_test"),
                "mb": mb_of(p1_cp) if p1_cp.exists() else None,
                "checkpoint": str(p1_cp),
            }
    else:
        live.tick(2, force=True)
        if relin_cp.exists():
            ev = eval_domains(relin_cp, tok, n_eval, eval_len)
            out["relin"] = {
                "eval": ev,
                "ppl_wikitext": ev.get("wikitext2_test"),
                "mb": mb_of(relin_cp),
                "bytes": dir_bytes(relin_cp),
                "checkpoint": str(relin_cp),
            }
        if p1_cp.exists():
            ev = eval_domains(p1_cp, tok, n_eval, eval_len)
            out["p1_genuine_4.0"] = {
                "eval": ev,
                "ppl_wikitext": ev.get("wikitext2_test"),
                "mb": mb_of(p1_cp),
                "bytes": dir_bytes(p1_cp),
                "checkpoint": str(p1_cp),
            }

    r = (out.get("relin") or {}).get("ppl_wikitext")
    g = (out.get("p1_genuine_4.0") or {}).get("ppl_wikitext")
    if r is not None and g is not None:
        out["delta_ppl"] = float(r) - float(g)

    save_json(OUT, out)
    live.done()
    print("E9 done", flush=True)


if __name__ == "__main__":
    main()
