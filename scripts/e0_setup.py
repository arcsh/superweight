#!/usr/bin/env python3
"""E0: env setup — lm-eval, tectonic warm compile, HF prefetch. 20min/step."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts._e_common import (  # noqa: E402
    LiveTicker,
    add_common_args,
    git_rev,
    save_json,
)
from src.config import RESULTS_DIR  # noqa: E402

STEP_CAP_S = 20 * 60


def _run_capped(cmd: list[str], log: Path, timeout_s: float = STEP_CAP_S) -> dict:
    log.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    try:
        with log.open("w") as f:
            f.write("CMD: " + " ".join(cmd) + "\n")
            f.flush()
            p = subprocess.run(
                cmd,
                stdout=f,
                stderr=subprocess.STDOUT,
                cwd=str(ROOT),
                timeout=timeout_s,
            )
        return {
            "rc": int(p.returncode),
            "elapsed_s": time.time() - t0,
            "timeout": False,
            "log": str(log),
        }
    except subprocess.TimeoutExpired:
        return {
            "rc": -1,
            "elapsed_s": time.time() - t0,
            "timeout": True,
            "log": str(log),
        }
    except Exception as e:
        return {
            "rc": -2,
            "elapsed_s": time.time() - t0,
            "timeout": False,
            "error": repr(e),
            "log": str(log),
        }


def main() -> None:
    ap = add_common_args(argparse.ArgumentParser())
    args = ap.parse_args()

    from src.safety import init_safety

    init_safety(light=bool(args.smoke))

    live = LiveTicker("e0_setup", rows_total=4)
    live.tick(0, state="running", force=True)
    steps: dict = {}

    if args.smoke:
        out = {
            "ok": True,
            "steps": {"smoke": {"rc": 0, "note": "stub"}},
            "lm_eval_ok": True,
            "model_prefetch_ok": True,
            "smoke": True,
            "git_commit": git_rev(),
        }
        save_json(RESULTS_DIR / "e0_setup.json", out)
        live.done()
        print("E0 smoke ok", flush=True)
        return

    # 1) pip install lm-eval
    live.tick(1, force=True)
    py = str(ROOT / ".venv" / "bin" / "python")
    if not Path(py).exists():
        py = sys.executable
    steps["pip_lm_eval"] = _run_capped(
        [py, "-m", "pip", "install", "-q", "lm-eval"],
        RESULTS_DIR / "e0_pip_lm_eval.log",
    )
    lm_eval_ok = steps["pip_lm_eval"].get("rc") == 0
    if not lm_eval_ok:
        # already installed?
        try:
            import importlib

            importlib.import_module("lm_eval")
            lm_eval_ok = True
            steps["pip_lm_eval"]["already_present"] = True
        except Exception:
            pass

    # 2) tectonic warm compile
    live.tick(2, force=True)
    tex = ROOT / "paper" / "main.tex"
    if tex.exists():
        steps["tectonic"] = _run_capped(
            ["tectonic", "-X", "compile", str(tex)],
            RESULTS_DIR / "e0_tectonic.log",
        )
    else:
        steps["tectonic"] = {"rc": 0, "skipped": "no paper/main.tex"}

    # 3) prefetch SmolLM2 + C4 shard (subprocess, 20min cap)
    live.tick(3, force=True)
    prefetch_py = RESULTS_DIR / "_e0_prefetch.py"
    prefetch_py.write_text(
        "\n".join(
            [
                "from huggingface_hub import snapshot_download",
                "snapshot_download('HuggingFaceTB/SmolLM2-1.7B',",
                " allow_patterns=['*.json','*.safetensors','tokenizer*','*.txt','*.model'])",
                "from datasets import load_dataset",
                "ds=load_dataset('allenai/c4','en',split='validation',streaming=True)",
                "n=0",
                "for _ in ds:",
                " n+=1",
                " if n>=50: break",
                "print(n)",
            ]
        ),
        encoding="utf-8",
    )
    steps["prefetch_model_c4"] = _run_capped(
        [py, str(prefetch_py)],
        RESULTS_DIR / "e0_prefetch.log",
    )
    model_prefetch_ok = steps["prefetch_model_c4"].get("rc") == 0

    # 4) lm-eval task prefetch (tiny)
    live.tick(4, force=True)
    if lm_eval_ok:
        steps["lm_eval_tasks"] = _run_capped(
            [
                py,
                "-c",
                "from lm_eval import tasks; tasks.get_task_dict(['arc_easy']); print('ok')",
            ],
            RESULTS_DIR / "e0_lm_eval_tasks.log",
            timeout_s=min(STEP_CAP_S, 600),
        )
    else:
        steps["lm_eval_tasks"] = {"rc": 1, "skipped": "lm_eval missing"}

    ok = bool(lm_eval_ok or model_prefetch_ok)
    out = {
        "ok": ok,
        "steps": steps,
        "lm_eval_ok": bool(lm_eval_ok),
        "model_prefetch_ok": bool(model_prefetch_ok),
        "git_commit": git_rev(),
    }
    save_json(RESULTS_DIR / "e0_setup.json", out)
    live.done()
    print("E0 done", out, flush=True)


if __name__ == "__main__":
    main()
