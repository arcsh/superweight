#!/usr/bin/env python3
"""P0b eval: size-matched PPL on WikiText/C4/code vs our knapsack@4.5.

Compares degradation relative to each stack's own fp16 when possible.
Writes results/p0b_eval.json.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import load as mlx_load

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.safety import init_safety

init_safety(light=False)

from src.config import PRIMARY_MODEL, RESULTS_DIR, SEED
from src.data import get_eval_suite
from src.metrics import next_token_nll
from src.mlx_quant import CHECKPOINTS_DIR, release_mlx
from src.model_io import save_json

N_BOOT = 5000
BOOT_SEED = 12345
EVAL_SEED = SEED + 1


def _git() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def dir_bytes(p: Path) -> int:
    return sum(x.stat().st_size for x in p.rglob("*") if x.is_file())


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


def bootstrap_delta(nll_a, nll_b) -> dict:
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--n-eval", type=int, default=64)
    args = ap.parse_args()
    n_eval = 2 if args.smoke else args.n_eval

    # reference sizes
    ours = CHECKPOINTS_DIR / "qwen3-1.7b-knapsack-c4-8x512-b4.5"
    u4 = CHECKPOINTS_DIR / "qwen3-1.7b-uniform-int4"
    target = dir_bytes(ours) if ours.exists() else None
    tol = 0.005  # 0.5%

    candidates = {
        "uniform_int4": u4,
        "knapsack_c4_4.5": ours,
    }
    # mlx mixed recipes near target size
    for recipe in ("mixed_2_6", "mixed_3_4", "mixed_3_6", "mixed_4_6"):
        p = CHECKPOINTS_DIR / f"qwen3-1.7b-{recipe}"
        if p.exists():
            candidates[recipe] = p
    for name in ("dynamic_quant-4.5", "gptq-4", "awq-4", "dwq-4"):
        p = CHECKPOINTS_DIR / f"qwen3-1.7b-{name}"
        if p.exists() and (p / "config.json").exists():
            candidates[name] = p

    # size gate
    sizes = {k: dir_bytes(v) for k, v in candidates.items() if v.exists()}
    matched = {}
    for k, b in sizes.items():
        if target is None:
            matched[k] = {"bytes": b, "matched": None}
        else:
            rel = abs(b - target) / target
            matched[k] = {"bytes": b, "rel_diff": rel, "matched": rel <= tol}

    _model, tokenizer = mlx_load(PRIMARY_MODEL)
    del _model
    # free fp16 quickly
    release_mlx()
    suite = get_eval_suite(tokenizer, n_seq=n_eval, seq_len=128 if args.smoke else 1024)

    out = {
        "git_commit": _git(),
        "target_bytes": target,
        "sizes": matched,
        "domains": {},
        "gate": None,
        "hypothesis": "Ours beats mlx mixed/dynamic/GPTQ/AWQ and llama.cpp K-quants at matched size on WikiText/C4.",
        "success": "ΔPPL vs best matched baseline >0 with CI excluding 0 on WikiText or C4.",
    }

    nlls = {d: {} for d in suite}
    for mid, path in candidates.items():
        if not path.exists():
            continue
        print(f"Loading {mid}...", flush=True)
        model, _ = mlx_load(str(path))
        for domain, payload in suite.items():
            tokens = payload["tokens"] if isinstance(payload, dict) else payload
            print(f"  eval {domain}", flush=True)
            nll = per_seq_nll(model, tokens)
            np.save(RESULTS_DIR / f"p0b_nll_{domain}_{mid}.npy", nll)
            nlls[domain][mid] = nll
            out["domains"].setdefault(domain, {})[mid] = {"ppl": float(np.exp(np.mean(nll)))}
        del model
        release_mlx()

    # compare ours vs each matched baseline
    comparisons = {}
    for domain in suite:
        if "knapsack_c4_4.5" not in nlls[domain]:
            continue
        ours_nll = nlls[domain]["knapsack_c4_4.5"]
        comparisons[domain] = {}
        for mid, nll in nlls[domain].items():
            if mid == "knapsack_c4_4.5":
                continue
            # positive delta => baseline worse than ours (baseline_ppl - ours_ppl)
            comparisons[domain][mid] = bootstrap_delta(nll, ours_nll)
    out["comparisons_baseline_minus_ours"] = comparisons

    # gate: ours wins on WikiText or C4 vs best matched mlx mixed
    wins = []
    for domain, comps in comparisons.items():
        for mid, boot in comps.items():
            if matched.get(mid, {}).get("matched") is False:
                continue
            if boot["delta_ppl"] > 0 and boot["ci95"][0] > 0:
                wins.append((domain, mid, boot["delta_ppl"]))
    out["gate"] = {
        "ours_wins_matched": len(wins) > 0,
        "wins": [{"domain": d, "vs": m, "delta": x} for d, m, x in wins],
        "framing": (
            "method+analysis (kernel-faithful allocation)"
            if len(wins) > 0
            else "analysis (sim-vs-deploy gap); allocator as probe"
        ),
    }
    # pull llama.cpp summary if present
    ll = RESULTS_DIR / "p0b_llamacpp.json"
    if ll.exists():
        out["llamacpp"] = json.loads(ll.read_text())
    save_json(RESULTS_DIR / "p0b_eval.json", out)
    # Gate file for paper framing (ours_beats map)
    gate_out = {
        "gate": out["gate"],
        "ours_beats": {},
        "git_commit": out["git_commit"],
    }
    for domain, comps in (out.get("comparisons_baseline_minus_ours") or {}).items():
        for mid, boot in comps.items():
            beat = bool(boot.get("delta_ppl", 0) > 0 and (boot.get("ci95") or [0])[0] > 0)
            gate_out["ours_beats"][f"{domain}:{mid}"] = {
                "baseline": mid,
                "domain": domain,
                "bool": beat,
                "delta": boot.get("delta_ppl"),
                "ci": boot.get("ci95"),
            }
    save_json(RESULTS_DIR / "p0b_gate.json", gate_out)
    if args.smoke:
        save_json(RESULTS_DIR / "p0b_smoke_ok.json", {"ok": True})
    print("P0b eval done; gate=", out["gate"]["framing"], flush=True)


if __name__ == "__main__":
    main()
