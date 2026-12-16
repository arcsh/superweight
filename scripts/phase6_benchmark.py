#!/usr/bin/env python3
"""Phase 6: genuine quantized model benchmarks (size, mem, throughput, ppl, KL)."""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import mlx.core as mx
import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mlx_lm import load as mlx_load
from mlx_lm import stream_generate

from src.config import DATA_DIR, PRIMARY_MODEL, RESULTS_DIR, SEED
from src.data import tokenize_chunks, _load_wikitext_split
from src.metrics import mean_token_kl, next_token_nll
from src.mlx_quant import CHECKPOINTS_DIR, dir_size_bytes, release_mlx, verify_quantized_storage
from src.model_io import save_json

# Match phase3 held-out size for quality comparison fairness
EVAL_N = 32
EVAL_LEN = 1024
THROUGHPUT_PROMPT_TOKENS = 512
THROUGHPUT_GEN_TOKENS = 128
N_TRIALS = 5
WARMUP = 1
BASELINE_LOGITS_DIR = RESULTS_DIR / "_baseline_logits_fp16"


def rss_gb() -> float:
    return psutil.Process().memory_info().rss / 1e9


def median_mad(xs: List[float]) -> Dict[str, float]:
    if not xs:
        return {"median": float("nan"), "mad": float("nan"), "n": 0, "values": []}
    med = float(statistics.median(xs))
    mad = float(statistics.median([abs(x - med) for x in xs]))
    return {"median": med, "mad": mad, "n": len(xs), "values": [float(x) for x in xs]}


def load_eval_tokens(tokenizer) -> mx.array:
    """Identical WikiText-2 test chunks for every method (seed SEED+1)."""
    test = _load_wikitext_split("test")
    return tokenize_chunks(tokenizer, test, EVAL_N, EVAL_LEN, seed=SEED + 1)


def measure_load(path: str) -> Dict[str, Any]:
    release_mlx()
    mx.reset_peak_memory()
    rss0 = rss_gb()
    t0 = time.perf_counter()
    model, tok = mlx_load(path)
    mx.eval(model.parameters())
    load_s = time.perf_counter() - t0
    rss1 = rss_gb()
    peak_mx = mx.get_peak_memory() / 1e9
    return {
        "model": model,
        "tokenizer": tok,
        "load_seconds": load_s,
        "rss_before_gb": rss0,
        "rss_after_gb": rss1,
        "rss_delta_gb": rss1 - rss0,
        "mlx_peak_during_load_gb": peak_mx,
    }


def measure_throughput(model, tokenizer, n_trials: int = N_TRIALS) -> Dict[str, Any]:
    """Warmup then timed stream_generate runs. Prefill vs decode separated by mlx-lm."""
    # Fixed synthetic prompt length for reproducibility
    prompt_ids = list(range(1000, 1000 + THROUGHPUT_PROMPT_TOKENS))
    # Disable EOS so we always generate exactly N tokens
    tokenizer._eos_token_ids = set()

    def one_run():
        mx.reset_peak_memory()
        t_start = time.perf_counter()
        ttft = None
        last = None
        n = 0
        for resp in stream_generate(
            model,
            tokenizer,
            prompt=prompt_ids,
            max_tokens=THROUGHPUT_GEN_TOKENS,
        ):
            if ttft is None:
                ttft = time.perf_counter() - t_start
            last = resp
            n += 1
        mx.eval(mx.array(0))  # fence
        return {
            "ttft_s": float(ttft) if ttft is not None else float("nan"),
            "prompt_tps": float(last.prompt_tps),
            "generation_tps": float(last.generation_tps),
            "prompt_tokens": int(last.prompt_tokens),
            "generation_tokens": int(last.generation_tokens),
            "peak_memory_gb": float(last.peak_memory),
            "wall_s": time.perf_counter() - t_start,
        }

    print(f"  throughput warmup x{WARMUP}...")
    for _ in range(WARMUP):
        one_run()

    runs = []
    for i in range(n_trials):
        r = one_run()
        runs.append(r)
        print(
            f"  trial {i+1}/{n_trials}: prefill={r['prompt_tps']:.1f} tok/s "
            f"decode={r['generation_tps']:.1f} tok/s ttft={r['ttft_s']*1000:.1f}ms "
            f"peak={r['peak_memory_gb']:.2f}GB"
        )

    def col(k):
        return median_mad([r[k] for r in runs])

    return {
        "prompt_tokens": THROUGHPUT_PROMPT_TOKENS,
        "generation_tokens": THROUGHPUT_GEN_TOKENS,
        "warmup": WARMUP,
        "trials": n_trials,
        "prefill_tps": col("prompt_tps"),
        "decode_tps": col("generation_tps"),
        "ttft_s": col("ttft_s"),
        "peak_memory_gb": col("peak_memory_gb"),
        "wall_s": col("wall_s"),
        "runs": runs,
    }


def save_baseline_logits_to_disk(model, tokens: mx.array, out_dir: Path) -> float:
    """Write per-sequence fp16 logits to disk (avoids holding ~10GB in RAM). Returns ppl."""
    if out_dir.exists():
        import shutil

        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = int(tokens.shape[0])
    total_nll = 0.0
    total_tok = 0
    for i in range(n):
        batch = tokens[i : i + 1]
        nll, logits = next_token_nll(model, batch)
        mx.eval(nll, logits)
        total_nll += float(nll.sum())
        total_tok += int(nll.size)
        # logits [1, T-1, V] → float16 numpy (cast off bf16 first)
        arr = np.asarray(logits.astype(mx.float32), dtype=np.float16)
        np.save(out_dir / f"logits_{i:04d}.npy", arr)
        del logits, nll, arr
        release_mlx()
        if (i + 1) % 4 == 0:
            print(f"  baseline logits {i+1}/{n}")
    return float(np.exp(total_nll / max(total_tok, 1)))


def measure_quality(model, tokens: mx.array, baseline_dir: Optional[Path]) -> Dict[str, float]:
    n = int(tokens.shape[0])
    total_nll = 0.0
    total_tok = 0
    kls: List[float] = []
    for i in range(n):
        batch = tokens[i : i + 1]
        nll, logits = next_token_nll(model, batch)
        mx.eval(nll, logits)
        total_nll += float(nll.sum())
        total_tok += int(nll.size)
        if baseline_dir is not None:
            base = mx.array(np.load(baseline_dir / f"logits_{i:04d}.npy").astype(np.float32))
            kls.append(mean_token_kl(base, logits))
            del base
        del nll, logits
        if (i + 1) % 8 == 0:
            release_mlx()
    ppl = float(np.exp(total_nll / max(total_tok, 1)))
    return {"ppl": ppl, "kl": float(np.mean(kls)) if kls else None}


def benchmark_checkpoint(
    tag: str,
    path: Path,
    tokens: mx.array,
    baseline_dir: Optional[Path],
) -> Dict[str, Any]:
    print(f"\n=== Benchmark {tag} ({path}) ===")
    out: Dict[str, Any] = {
        "tag": tag,
        "path": str(path),
        "checkpoint_bytes": dir_size_bytes(path) if path.exists() else None,
        "checkpoint_mb": None,
    }
    if out["checkpoint_bytes"] is not None:
        out["checkpoint_mb"] = out["checkpoint_bytes"] / 1e6

    loaded = measure_load(str(path))
    model, tok = loaded["model"], loaded["tokenizer"]
    out["load"] = {k: v for k, v in loaded.items() if k not in ("model", "tokenizer")}
    out["storage_verify"] = verify_quantized_storage(model)

    # Quality first (before throughput resets peak mem stories)
    print("  quality (ppl/kl)...")
    t0 = time.perf_counter()
    mx.reset_peak_memory()
    rss_q0 = rss_gb()
    qual = measure_quality(model, tokens, baseline_dir)
    mx.eval(mx.array(0))
    out["quality"] = {
        **qual,
        "eval_n": EVAL_N,
        "eval_seq_len": EVAL_LEN,
        "seconds": time.perf_counter() - t0,
        "rss_during_gb": rss_gb(),
        "rss_delta_from_load_gb": rss_gb() - rss_q0,
        "mlx_peak_gb": mx.get_peak_memory() / 1e9,
    }
    print(f"  ppl={qual['ppl']:.4f} kl={qual['kl']}")

    print("  throughput...")
    out["throughput"] = measure_throughput(model, tok)

    del model, tok
    release_mlx()
    return out


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    phase5 = RESULTS_DIR / "phase5_genuine_quant.json"
    if not phase5.exists():
        raise SystemExit("Run phase5_genuine_quant.py first")

    p5 = json.loads(phase5.read_text())
    ckpts = {
        "uniform_int4": CHECKPOINTS_DIR / "qwen3-1.7b-uniform-int4",
        "knapsack_4_5": CHECKPOINTS_DIR / "qwen3-1.7b-knapsack-4.5",
    }
    if p5.get("int3_ok") and (CHECKPOINTS_DIR / "qwen3-1.7b-uniform-int3").exists():
        ckpts["uniform_int3"] = CHECKPOINTS_DIR / "qwen3-1.7b-uniform-int3"

    # Baseline fp16 logits for KL — spill to disk (VRAM/RAM safe on 24GB)
    print("=== FP16 baseline logits ===")
    loaded = measure_load(PRIMARY_MODEL)
    model_fp, tok_fp = loaded["model"], loaded["tokenizer"]
    tokens = load_eval_tokens(tok_fp)
    (DATA_DIR / "phase6_eval_meta.json").write_text(
        json.dumps(
            {
                "n": EVAL_N,
                "seq_len": EVAL_LEN,
                "seed": SEED + 1,
                "split": "test",
                "dataset": "Salesforce/wikitext wikitext-2-raw-v1",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"saving baseline logits on {tuple(tokens.shape)} → {BASELINE_LOGITS_DIR}")
    t0 = time.perf_counter()
    baseline_ppl = save_baseline_logits_to_disk(model_fp, tokens, BASELINE_LOGITS_DIR)
    print(f"baseline ppl={baseline_ppl:.4f} ({time.perf_counter()-t0:.1f}s)")
    baseline_load = {k: v for k, v in loaded.items() if k not in ("model", "tokenizer")}
    del model_fp, tok_fp, loaded
    release_mlx()

    results: Dict[str, Any] = {
        "model_id": PRIMARY_MODEL,
        "seed": SEED,
        "eval": {"n": EVAL_N, "seq_len": EVAL_LEN, "seed": SEED + 1},
        "throughput_config": {
            "prompt_tokens": THROUGHPUT_PROMPT_TOKENS,
            "generation_tokens": THROUGHPUT_GEN_TOKENS,
            "trials": N_TRIALS,
            "warmup": WARMUP,
        },
        "baseline_fp16": {
            "ppl": baseline_ppl,
            "load": baseline_load,
            "logits_dir": str(BASELINE_LOGITS_DIR),
            "note": "bf16/fp16 weights via mlx-lm load; KL reference logits spilled to disk",
        },
        "methods": {},
    }

    out_path = RESULTS_DIR / "phase6_benchmark.json"
    for tag, path in ckpts.items():
        if not path.exists():
            results["methods"][tag] = {"error": f"missing checkpoint {path}"}
            save_json(out_path, results)
            continue
        results["methods"][tag] = benchmark_checkpoint(
            tag, path, tokens, BASELINE_LOGITS_DIR
        )
        save_json(out_path, results)
        print(f"  checkpointed results → {out_path}")

    # Head-to-head summary
    u4 = results["methods"].get("uniform_int4", {})
    kn = results["methods"].get("knapsack_4_5", {})
    summary = {}
    if u4 and kn and "quality" in u4 and "quality" in kn:
        summary = {
            "uniform_int4_ppl": u4["quality"]["ppl"],
            "knapsack_4_5_ppl": kn["quality"]["ppl"],
            "delta_ppl_uniform_minus_knapsack": u4["quality"]["ppl"] - kn["quality"]["ppl"],
            "uniform_int4_kl": u4["quality"]["kl"],
            "knapsack_4_5_kl": kn["quality"]["kl"],
            "uniform_int4_mb": u4.get("checkpoint_mb"),
            "knapsack_4_5_mb": kn.get("checkpoint_mb"),
            "uniform_int4_decode_tps_median": u4.get("throughput", {}).get("decode_tps", {}).get(
                "median"
            ),
            "knapsack_4_5_decode_tps_median": kn.get("throughput", {}).get("decode_tps", {}).get(
                "median"
            ),
            "uniform_int4_prefill_tps_median": u4.get("throughput", {}).get("prefill_tps", {}).get(
                "median"
            ),
            "knapsack_4_5_prefill_tps_median": kn.get("throughput", {}).get("prefill_tps", {}).get(
                "median"
            ),
        }
    results["summary"] = summary
    save_json(out_path, results)
    print("\nSUMMARY:", json.dumps(summary, indent=2))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
