#!/usr/bin/env python3
"""E10: retry mlx-lm dynamic quant with reduced mem; SKIPPED path writes reason."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts._e_common import LiveTicker, add_common_args, dir_bytes, git_rev, save_json  # noqa: E402
from src.config import PRIMARY_MODEL, RESULTS_DIR, SEED  # noqa: E402
from src.mlx_quant import CHECKPOINTS_DIR, release_mlx  # noqa: E402

OUT = RESULTS_DIR / "e10_dynamic.json"
PRIOR = RESULTS_DIR / "p0b_dynamic_quant_4.5.json"
TARGET_BPW = 4.5


def main() -> None:
    ap = add_common_args(argparse.ArgumentParser())
    ap.add_argument("--force-skip", action="store_true", help="write SKIPPED without running")
    args = ap.parse_args()

    from src.safety import init_safety

    init_safety(light=bool(args.smoke))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    live = LiveTicker("e10_dynamic_retry", rows_total=1)
    live.tick(0, force=True)

    dest = CHECKPOINTS_DIR / f"qwen3-1.7b-dynamic_quant-{TARGET_BPW}"
    if (dest / "config.json").exists():
        save_json(
            OUT,
            {
                "status": "ok",
                "reused": True,
                "path": str(dest),
                "bytes": dir_bytes(dest),
                "target_bpw": TARGET_BPW,
                "git_commit": git_rev(),
            },
        )
        live.done()
        print("E10 reused existing dynamic quant", flush=True)
        return

    if args.smoke:
        save_json(
            OUT,
            {
                "status": "SKIPPED",
                "skipped": True,
                "reason": "smoke: dynamic_quant not run",
                "target_bpw": TARGET_BPW,
                "ok": True,
                "smoke": True,
                "git_commit": git_rev(),
            },
        )
        live.done()
        print("E10 smoke SKIPPED stub", flush=True)
        return

    # prior failures (swap_growth) → optional skip unless mem-tier suggests retry
    prior_fails = 0
    if PRIOR.exists():
        try:
            prev = json.loads(PRIOR.read_text())
            if prev.get("rc") not in (0, None) and not (dest / "config.json").exists():
                prior_fails = 1
        except Exception:
            pass

    if args.force_skip or (args.mem_tier >= 2 and prior_fails):
        reason = (
            "force-skip"
            if args.force_skip
            else "mem-tier=2 + prior dynamic_quant failure; defer as future work"
        )
        save_json(
            OUT,
            {
                "status": "SKIPPED",
                "skipped": True,
                "reason": reason,
                "target_bpw": TARGET_BPW,
                "prior": str(PRIOR) if PRIOR.exists() else None,
                "git_commit": git_rev(),
            },
        )
        live.done()
        print("E10 SKIPPED:", reason, flush=True)
        return

    # reduced-mem retry: lower MLX limits + grad-checkpoint
    os.environ["SAFETY_MEM_LIMIT_GB"] = "10" if args.mem_tier >= 1 else "12"
    os.environ["SAFETY_CACHE_LIMIT_GB"] = "1"
    dest.mkdir(parents=True, exist_ok=True)
    log = RESULTS_DIR / "e10_dynamic_quant.log"
    cmd = [
        sys.executable,
        "-m",
        "mlx_lm",
        "dynamic_quant",
        "--model",
        PRIMARY_MODEL,
        "--mlx-path",
        str(dest),
        "--target-bpw",
        str(TARGET_BPW),
        "--seed",
        str(SEED),
        "--grad-checkpoint",
    ]
    with log.open("w") as f:
        f.write("CMD: " + " ".join(cmd) + "\n")
        f.flush()
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=str(ROOT))
    release_mlx()

    if p.returncode != 0 or not (dest / "config.json").exists():
        save_json(
            OUT,
            {
                "status": "SKIPPED",
                "skipped": True,
                "reason": f"dynamic_quant failed rc={p.returncode} (likely RAM/swap on 24GB)",
                "rc": p.returncode,
                "log": str(log),
                "target_bpw": TARGET_BPW,
                "git_commit": git_rev(),
            },
        )
        live.done()
        print("E10 SKIPPED after failure", flush=True)
        return

    save_json(
        OUT,
        {
            "status": "ok",
            "path": str(dest),
            "bytes": dir_bytes(dest),
            "rc": 0,
            "log": str(log),
            "target_bpw": TARGET_BPW,
            "git_commit": git_rev(),
        },
    )
    live.done()
    print("E10 done", flush=True)


if __name__ == "__main__":
    main()
