#!/usr/bin/env python3
"""E8: lm-eval downstream (arc_*, piqa, winogrande, hellaswag) limit 1000."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts._e_common import LiveTicker, add_common_args, git_rev, save_json  # noqa: E402
from src.config import PRIMARY_MODEL, RESULTS_DIR  # noqa: E402
from src.mlx_quant import CHECKPOINTS_DIR  # noqa: E402

TASKS = ["arc_easy", "arc_challenge", "piqa", "winogrande", "hellaswag"]
LIMIT = 1000
OUT = RESULTS_DIR / "e8_downstream.json"


def parse_acc(log_text: str) -> dict:
    """Best-effort parse of lm-eval / mlx_lm.evaluate accuracy lines."""
    out = {}
    # patterns like: arc_easy: acc 0.XX  or  "acc,none": 0.XX
    for m in re.finditer(
        r"(?P<task>arc_easy|arc_challenge|piqa|winogrande|hellaswag)[^\n]{0,80}?"
        r"(?P<metric>acc(?:_norm)?)[^\d\n]{0,20}(?P<val>0\.\d+|\d+\.\d+)",
        log_text,
        flags=re.I,
    ):
        out[m.group("task")] = {
            "metric": m.group("metric"),
            "value": float(m.group("val")),
        }
    for m in re.finditer(r'"(acc(?:_norm)?(?:,none)?)"\s*:\s*([0-9.]+)', log_text):
        out.setdefault("_raw", {})[m.group(1)] = float(m.group(2))
    return out


def run_one(model_path: str, tasks: list[str], limit: int, log: Path) -> dict:
    # Prefer lm_eval harness if installed; else mlx_lm.evaluate per-task
    log.parent.mkdir(parents=True, exist_ok=True)
    try:
        import lm_eval  # noqa: F401

        cmd = [
            sys.executable,
            "-m",
            "lm_eval",
            "--model",
            "hf",
            "--model_args",
            f"pretrained={model_path},trust_remote_code=True",
            "--tasks",
            ",".join(tasks),
            "--limit",
            str(limit),
            "--batch_size",
            "1",
        ]
    except ImportError:
        # fall back: one mlx_lm.evaluate call per task (like p5)
        results = {}
        for task in tasks:
            tlog = log.with_suffix(f".{task}.log")
            cmd = [
                sys.executable,
                "-m",
                "mlx_lm",
                "evaluate",
                "--model",
                model_path,
                "--tasks",
                task,
                "--limit",
                str(limit),
            ]
            with tlog.open("w") as f:
                f.write("CMD: " + " ".join(cmd) + "\n")
                f.flush()
                p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=str(ROOT))
            txt = tlog.read_text(errors="ignore")
            results[task] = {"rc": p.returncode, "parsed": parse_acc(txt), "log": str(tlog)}
        return {"backend": "mlx_lm.evaluate", "tasks": results}

    with log.open("w") as f:
        f.write("CMD: " + " ".join(cmd) + "\n")
        f.flush()
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=str(ROOT))
    txt = log.read_text(errors="ignore")
    return {
        "backend": "lm_eval",
        "rc": p.returncode,
        "parsed": parse_acc(txt),
        "log": str(log),
        "tail": txt[-2000:],
    }


def candidate_models() -> dict[str, str]:
    models = {
        "fp16": PRIMARY_MODEL,
        "U4": str(CHECKPOINTS_DIR / "qwen3-1.7b-uniform-int4"),
        "kn_4.5": str(CHECKPOINTS_DIR / "p1_qwen3-1.7b_genuine_b4.5"),
        "mixed_4_6": str(CHECKPOINTS_DIR / "qwen3-1.7b-mixed_4_6"),
    }
    # best kn@4.5 fallbacks
    for alt in (
        CHECKPOINTS_DIR / "qwen3-1.7b-knapsack-c4-8x512-b4.5",
        CHECKPOINTS_DIR / "p1_qwen3-1.7b_fake_b4.5",
    ):
        if not Path(models["kn_4.5"]).exists() and (alt / "config.json").exists():
            models["kn_4.5"] = str(alt)
    # kn matched to mixed size if e3 produced one
    matched = CHECKPOINTS_DIR / "e3_qwen3-1.7b_genuine_b4.5"
    if (matched / "config.json").exists():
        models["kn_matched"] = str(matched)
    else:
        models["kn_matched"] = models["kn_4.5"]
    return models


def main() -> None:
    ap = add_common_args(argparse.ArgumentParser())
    args = ap.parse_args()

    from src.safety import init_safety

    init_safety(light=bool(args.smoke))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    tasks = TASKS
    limit = LIMIT
    models = candidate_models()
    if args.smoke:
        tasks = ["arc_easy"]
        limit = 5
        models = {"U4": models["U4"]}

    live = LiveTicker("e8_downstream", rows_total=len(models) * len(tasks))
    live.tick(0, force=True)
    out = {
        "git_commit": git_rev(),
        "tasks": tasks,
        "limit": limit,
        "results": {},
    }
    done = 0
    for mid, path in models.items():
        if mid != "fp16" and not Path(path).exists():
            out["results"][mid] = {"skipped": "missing checkpoint", "path": path}
            done += len(tasks)
            live.tick(done)
            continue
        print(f"E8 {mid} ...", flush=True)
        log = RESULTS_DIR / f"e8_{mid}.log"
        out["results"][mid] = run_one(path, tasks, limit, log)
        out["results"][mid]["path"] = path
        done += len(tasks)
        live.tick(done)
        save_json(OUT, out)  # incremental

    if args.smoke:
        out["smoke"] = True
        out["ok"] = True
    save_json(OUT, out)
    live.done()
    print("E8 done", flush=True)


if __name__ == "__main__":
    main()
