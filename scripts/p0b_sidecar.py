#!/usr/bin/env python3
"""Non-invasive P0b runner — does NOT edit p0b_baselines.py / queue.yaml.

Same checkpoint tags + results/*.json paths the other agent expects.
Fix vs broken stage_mixed: never mkdir the mlx dest (convert creates it).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import DEFAULT_GROUP_SIZE, PRIMARY_MODEL, RESULTS_DIR, SEED
from src.mlx_quant import CHECKPOINTS_DIR

LOCK = RESULTS_DIR / ".p0b_sidecar.lock"
PY = str(ROOT / ".venv" / "bin" / "python")
if not Path(PY).exists():
    PY = sys.executable


def _git() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def _dir_bytes(p: Path) -> int:
    if not p.exists():
        return 0
    return sum(x.stat().st_size for x in p.rglob("*") if x.is_file())


def _ready(dest: Path) -> bool:
    return dest.exists() and (dest / "config.json").exists()


def _clear_incomplete(dest: Path) -> None:
    """Remove empty / failed dest so mlx_lm convert can create it."""
    if not dest.exists():
        return
    if _ready(dest):
        return
    shutil.rmtree(dest)


def run_cmd(cmd: list[str], log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("RUN:", " ".join(cmd), flush=True)
    with log_path.open("w") as f:
        f.write("CMD: " + " ".join(cmd) + "\n")
        f.flush()
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=str(ROOT))
    return int(p.returncode)


def acquire_lock() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if LOCK.exists():
        try:
            meta = json.loads(LOCK.read_text())
            pid = int(meta.get("pid", -1))
            os.kill(pid, 0)
            raise SystemExit(f"sidecar already running pid={pid}")
        except ProcessLookupError:
            pass
        except SystemExit:
            raise
        except Exception:
            pass
    LOCK.write_text(json.dumps({"pid": os.getpid(), "git": _git(), "t": time.time()}))


def release_lock() -> None:
    try:
        LOCK.unlink(missing_ok=True)
    except Exception:
        pass


def stage_mixed(cooldown: float) -> dict:
    out = {"git_commit": _git(), "runner": "p0b_sidecar", "recipes": {}}
    for recipe in ("mixed_2_6", "mixed_3_4", "mixed_3_6", "mixed_4_6"):
        dest = CHECKPOINTS_DIR / f"qwen3-1.7b-{recipe}"
        if _ready(dest):
            print(f"skip existing {dest}", flush=True)
            out["recipes"][recipe] = {
                "path": str(dest),
                "bytes": _dir_bytes(dest),
                "reused": True,
            }
            continue
        _clear_incomplete(dest)
        # ponytail: do NOT mkdir dest — mlx_lm.convert refuses existing paths
        log = RESULTS_DIR / f"p0b_convert_{recipe}.log"
        rc = run_cmd(
            [
                PY,
                "-m",
                "mlx_lm",
                "convert",
                "--hf-path",
                PRIMARY_MODEL,
                "--mlx-path",
                str(dest),
                "-q",
                "--q-group-size",
                str(DEFAULT_GROUP_SIZE),
                "--quant-predicate",
                recipe,
            ],
            log,
        )
        out["recipes"][recipe] = {
            "path": str(dest),
            "bytes": _dir_bytes(dest) if dest.exists() else None,
            "rc": rc,
            "log": str(log),
            "reused": False,
        }
        if rc != 0:
            _clear_incomplete(dest)
        time.sleep(cooldown)
    (RESULTS_DIR / "p0b_mixed_recipes.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


def stage_dynamic(target_bpw: float, cooldown: float) -> dict:
    dest = CHECKPOINTS_DIR / f"qwen3-1.7b-dynamic_quant-{target_bpw}"
    out = {
        "git_commit": _git(),
        "runner": "p0b_sidecar",
        "target_bpw": target_bpw,
        "path": str(dest),
    }
    if _ready(dest):
        out["reused"] = True
        out["bytes"] = _dir_bytes(dest)
    else:
        _clear_incomplete(dest)
        log = RESULTS_DIR / f"p0b_dynamic_quant_{target_bpw}.log"
        rc = run_cmd(
            [
                PY,
                "-m",
                "mlx_lm",
                "dynamic_quant",
                "--model",
                PRIMARY_MODEL,
                "--mlx-path",
                str(dest),
                "--target-bpw",
                str(target_bpw),
                "--seed",
                str(SEED),
                "--grad-checkpoint",
            ],
            log,
        )
        out.update({"rc": rc, "log": str(log), "bytes": _dir_bytes(dest), "reused": False})
        if rc != 0:
            _clear_incomplete(dest)
        time.sleep(cooldown)
    (RESULTS_DIR / f"p0b_dynamic_quant_{target_bpw}.json").write_text(
        json.dumps(out, indent=2) + "\n"
    )
    return out


def stage_ptq(cooldown: float) -> dict:
    out = {"git_commit": _git(), "runner": "p0b_sidecar", "methods": {}}
    specs = [
        ("gptq", ["gptq", "--bits", "4", "--group-size", "64"]),
        ("awq", ["awq", "--bits", "4", "--group-size", "64"]),
        ("dwq", ["dwq", "--bits", "4", "--group-size", "64"]),
    ]
    for name, extra in specs:
        dest = CHECKPOINTS_DIR / f"qwen3-1.7b-{name}-4"
        log = RESULTS_DIR / f"p0b_{name}.log"
        if _ready(dest):
            out["methods"][name] = {
                "path": str(dest),
                "bytes": _dir_bytes(dest),
                "reused": True,
            }
            continue
        _clear_incomplete(dest)
        cmd = [
            PY,
            "-m",
            "mlx_lm",
            *extra,
            "--model",
            PRIMARY_MODEL,
            "--mlx-path",
            str(dest),
            "--seed",
            str(SEED),
        ]
        rc = run_cmd(cmd, log)
        out["methods"][name] = {
            "path": str(dest),
            "bytes": _dir_bytes(dest) if dest.exists() else None,
            "rc": rc,
            "log": str(log),
            "reused": False,
            "cmd": cmd,
        }
        if rc != 0:
            _clear_incomplete(dest)
        time.sleep(cooldown)
    (RESULTS_DIR / "p0b_gptq_awq_dwq.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--stage",
        choices=["mixed", "dynamic", "ptq", "mlx", "all"],
        default="mlx",
        help="mlx = mixed+dynamic+ptq (no optiq/llamacpp; leave those to their scripts)",
    )
    ap.add_argument("--target-bpw", type=float, default=4.5)
    ap.add_argument("--cooldown", type=float, default=60.0)
    args = ap.parse_args()

    acquire_lock()
    try:
        status = {"runner": "p0b_sidecar", "stages": {}}
        if args.stage in ("mixed", "mlx", "all"):
            status["stages"]["mixed"] = stage_mixed(args.cooldown)
        if args.stage in ("dynamic", "mlx", "all"):
            status["stages"]["dynamic"] = stage_dynamic(args.target_bpw, args.cooldown)
        if args.stage in ("ptq", "mlx", "all"):
            status["stages"]["ptq"] = stage_ptq(args.cooldown)
        (RESULTS_DIR / "p0b_sidecar_status.json").write_text(json.dumps(status, indent=2) + "\n")
        print("sidecar done", flush=True)
    finally:
        release_lock()


if __name__ == "__main__":
    main()
