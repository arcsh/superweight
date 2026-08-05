#!/usr/bin/env python3
"""Phase 0: harness + sanity gates."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import DEFAULT_GROUP_SIZE, RESULTS_DIR, SEED
from src.data import get_cal_eval
from src.metrics import cache_baseline_logits, perplexity, perplexity_and_kl_vs_baseline
from src.model_io import linear_name_map, quantizable_names, save_json, try_load_primary
from src.quantize import fake_quantize_model_uniform, restore_weights


def main():
    np.random.seed(SEED)
    mx.random.seed(SEED)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    model, tokenizer, model_id = try_load_primary()
    print(f"Loaded {model_id}")

    cal, ev = get_cal_eval(tokenizer)
    # Use smaller batch for memory; eval may be slow — keep full eval for reported numbers
    # For sanity gates use first 8 eval sequences to stay in time box, then note full eval later
    ev_gate = ev[:8]
    print(f"cal={tuple(cal.shape)} eval_gate={tuple(ev_gate.shape)} full_eval={tuple(ev.shape)}")

    print("Computing baseline ppl...")
    ppl_base = perplexity(model, ev_gate, batch_size=1)
    print(f"baseline ppl (gate subset)={ppl_base:.4f}")
    baseline_logits = cache_baseline_logits(model, ev_gate, batch_size=1)

    names = quantizable_names(model)
    print(f"quantizable linears: {len(names)}")

    results = {
        "model_id": model_id,
        "baseline_ppl_gate": ppl_base,
        "gate_n_seq": int(ev_gate.shape[0]),
        "gate_seq_len": int(ev_gate.shape[1]),
        "n_linears": len(names),
        "uniform": {},
        "sanity": {},
    }

    # Uniform fake quant sweeps
    for bits in (8, 4, 3, 2):
        print(f"uniform {bits}-bit...")
        originals = fake_quantize_model_uniform(
            model, bits=bits, group_size=DEFAULT_GROUP_SIZE, module_filter=names
        )
        ppl, kl = perplexity_and_kl_vs_baseline(model, baseline_logits, ev_gate, batch_size=1)
        restore_weights(model, originals)
        results["uniform"][str(bits)] = {"ppl": ppl, "kl": kl}
        print(f"  ppl={ppl:.4f} kl={kl:.6f}")

    # Reproducibility check
    originals = fake_quantize_model_uniform(
        model, bits=4, group_size=DEFAULT_GROUP_SIZE, module_filter=names
    )
    ppl_a, kl_a = perplexity_and_kl_vs_baseline(model, baseline_logits, ev_gate, batch_size=1)
    restore_weights(model, originals)
    originals = fake_quantize_model_uniform(
        model, bits=4, group_size=DEFAULT_GROUP_SIZE, module_filter=names
    )
    ppl_b, kl_b = perplexity_and_kl_vs_baseline(model, baseline_logits, ev_gate, batch_size=1)
    restore_weights(model, originals)
    results["repro_4bit"] = {"ppl_a": ppl_a, "ppl_b": ppl_b, "kl_a": kl_a, "kl_b": kl_b}

    # Sanity gates
    u = results["uniform"]
    gates = {}
    gates["baseline_plausible"] = 5.0 < ppl_base < 80.0
    gates["u8_near_baseline"] = abs(u["8"]["ppl"] - ppl_base) / ppl_base < 0.02 and u["8"]["kl"] < 0.05
    gates["ordering"] = u["8"]["ppl"] < u["4"]["ppl"] < u["3"]["ppl"] < u["2"]["ppl"]
    gates["repro"] = abs(ppl_a - ppl_b) < 1e-6 and abs(kl_a - kl_b) < 1e-9
    results["sanity"] = gates
    results["elapsed_sec"] = time.time() - t0

    # Also store full-eval baseline (may take a while)
    print("Full eval baseline ppl...")
    ppl_full = perplexity(model, ev, batch_size=1)
    results["baseline_ppl_eval"] = ppl_full
    print(f"baseline ppl (full eval)={ppl_full:.4f}")

    save_json(RESULTS_DIR / "phase0_sanity.json", results)
    print("SANITY GATES:", json.dumps(gates, indent=2))
    if not all(gates.values()):
        print("WARNING: some sanity gates failed — inspect before trusting later phases")
        # still continue per anti-stuck; log
        with (ROOT / "DECISIONS.md").open("a") as f:
            f.write(f"- Phase0 sanity failures: {gates}\n")
    else:
        print("All sanity gates PASSED")
    print(f"Done phase0 in {results['elapsed_sec']:.1f}s")


if __name__ == "__main__":
    main()
