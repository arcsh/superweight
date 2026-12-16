#!/usr/bin/env python3
"""P5: mlx_lm.evaluate downstream — ARC-e/c, PIQA, WinoGrande, HellaSwag, MMLU."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.safety import init_safety

init_safety(light=False)

from src.config import PRIMARY_MODEL, RESULTS_DIR
from src.mlx_quant import CHECKPOINTS_DIR
from src.model_io import save_json


TASKS = [
    ("arc_easy", 1000),
    ("arc_challenge", 1000),
    ("piqa", 1000),
    ("winogrande", 1000),
    ("hellaswag", 1000),
    ("mmlu", 1500),
]


def _git() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def run_eval(model_path: str, task: str, limit: int, log: Path) -> dict:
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
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as f:
        f.write("CMD: " + " ".join(cmd) + "\n")
        f.flush()
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=str(ROOT))
    txt = log.read_text(errors="ignore")
    return {"rc": p.returncode, "log": str(log), "tail": txt[-1500:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    models = {
        "fp16": PRIMARY_MODEL,
        "uniform_int4": str(CHECKPOINTS_DIR / "qwen3-1.7b-uniform-int4"),
        "knapsack_c4_4.5": str(CHECKPOINTS_DIR / "qwen3-1.7b-knapsack-c4-8x512-b4.5"),
    }
    # best p0b baseline if eval gate picked one
    p0b = RESULTS_DIR / "p0b_eval.json"
    if p0b.exists():
        gate = json.loads(p0b.read_text()).get("gate") or {}
        # attach first matched competitor path if listed in sizes
        models["p0b_mixed_4_6"] = str(CHECKPOINTS_DIR / "qwen3-1.7b-mixed_4_6")

    tasks = TASKS
    if args.smoke:
        tasks = [("arc_easy", 5)]
        models = {"uniform_int4": models["uniform_int4"]}

    out = {"git_commit": _git(), "results": {}, "limits": {t: lim for t, lim in tasks}}
    for mid, path in models.items():
        if mid != "fp16" and not Path(path).exists():
            out["results"][mid] = {"skipped": "missing checkpoint"}
            continue
        out["results"][mid] = {}
        for task, limit in tasks:
            log = RESULTS_DIR / f"p5_{mid}_{task}.log"
            print(f"P5 {mid} {task} limit={limit}", flush=True)
            out["results"][mid][task] = run_eval(path, task, limit, log)
    save_json(RESULTS_DIR / "p5_downstream.json", out)
    if args.smoke:
        save_json(RESULTS_DIR / "p5_smoke_ok.json", {"ok": True})
    print("P5 done", flush=True)


if __name__ == "__main__":
    main()
