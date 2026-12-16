#!/usr/bin/env python3
"""P0b: strong baselines at matched size — mlx-lm recipes + GPTQ/AWQ/DWQ + llama.cpp.

Each sub-stage is independently runnable. Writes results/p0b_*.json.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.safety import init_safety

init_safety(light=False)

from src.config import DEFAULT_GROUP_SIZE, PRIMARY_MODEL, RESULTS_DIR, SEED
from src.mlx_quant import CHECKPOINTS_DIR, release_mlx
from src.model_io import save_json

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def _git() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def _versions() -> dict:
    import importlib.metadata as m

    out = {}
    for pkg in ("mlx", "mlx-lm", "mlx-metal"):
        try:
            out[pkg] = m.version(pkg)
        except Exception:
            out[pkg] = None
    return out


def _dir_bytes(p: Path) -> int:
    return sum(x.stat().st_size for x in p.rglob("*") if x.is_file())


def run_cmd(cmd: list[str], log_path: Path, estimate_s: float = 0) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("RUN:", " ".join(cmd), flush=True)
    with log_path.open("w") as f:
        f.write("CMD: " + " ".join(cmd) + "\n")
        f.flush()
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=str(ROOT))
    return int(p.returncode)


def stage_mixed_recipes():
    """mlx_lm.convert --quant-predicate mixed_* at default group size."""
    out = {"git_commit": _git(), "versions": _versions(), "recipes": {}}
    recipes = ["mixed_2_6", "mixed_3_4", "mixed_3_6", "mixed_4_6"]
    for recipe in recipes:
        tag = f"qwen3-1.7b-{recipe}"
        dest = CHECKPOINTS_DIR / tag
        if dest.exists() and (dest / "config.json").exists():
            print(f"skip existing {dest}")
            out["recipes"][recipe] = {
                "path": str(dest),
                "bytes": _dir_bytes(dest),
                "reused": True,
            }
            continue
        dest.mkdir(parents=True, exist_ok=True)
        log = RESULTS_DIR / f"p0b_convert_{recipe}.log"
        rc = run_cmd(
            [
                sys.executable,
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
        release_mlx()
        time.sleep(120)
    save_json(RESULTS_DIR / "p0b_mixed_recipes.json", out)
    return out


def stage_dynamic_quant(target_bpw: float = 4.5):
    dest = CHECKPOINTS_DIR / f"qwen3-1.7b-dynamic_quant-{target_bpw}"
    log = RESULTS_DIR / f"p0b_dynamic_quant_{target_bpw}.log"
    out = {
        "git_commit": _git(),
        "versions": _versions(),
        "target_bpw": target_bpw,
        "path": str(dest),
    }
    if dest.exists() and (dest / "config.json").exists():
        out["reused"] = True
        out["bytes"] = _dir_bytes(dest)
        save_json(RESULTS_DIR / f"p0b_dynamic_quant_{target_bpw}.json", out)
        return out
    dest.mkdir(parents=True, exist_ok=True)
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
        str(target_bpw),
        "--seed",
        str(SEED),
        "--grad-checkpoint",
    ]
    rc = run_cmd(cmd, log)
    out["rc"] = rc
    out["log"] = str(log)
    out["bytes"] = _dir_bytes(dest) if dest.exists() else None
    out["reused"] = False
    save_json(RESULTS_DIR / f"p0b_dynamic_quant_{target_bpw}.json", out)
    release_mlx()
    return out


def stage_gptq_awq_dwq():
    """Run mlx_lm gptq/awq/dwq at 4-bit gs=64 if not present."""
    out = {"git_commit": _git(), "versions": _versions(), "methods": {}}
    specs = [
        ("gptq", ["gptq", "--bits", "4", "--group-size", "64"]),
        ("awq", ["awq", "--bits", "4", "--group-size", "64"]),
        ("dwq", ["dwq", "--bits", "4", "--group-size", "64"]),
    ]
    for name, extra in specs:
        tag = f"qwen3-1.7b-{name}-4"
        dest = CHECKPOINTS_DIR / tag
        log = RESULTS_DIR / f"p0b_{name}.log"
        if dest.exists() and (dest / "config.json").exists():
            out["methods"][name] = {
                "path": str(dest),
                "bytes": _dir_bytes(dest),
                "reused": True,
            }
            continue
        dest.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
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
        # dwq/awq may have different flags — let failure be logged
        rc = run_cmd(cmd, log)
        out["methods"][name] = {
            "path": str(dest),
            "bytes": _dir_bytes(dest) if dest.exists() else None,
            "rc": rc,
            "log": str(log),
            "reused": False,
            "cmd": cmd,
        }
        release_mlx()
        time.sleep(120)
    save_json(RESULTS_DIR / "p0b_gptq_awq_dwq.json", out)
    return out


def stage_mlx_optiq():
    out = {"git_commit": _git(), "attempt": "pip install mlx-optiq"}
    try:
        r = subprocess.run(
            [sys.executable, "-m", "pip", "install", "mlx-optiq"],
            capture_output=True,
            text=True,
            timeout=120,
        )
        out["pip_rc"] = r.returncode
        out["pip_stdout_tail"] = (r.stdout or "")[-500:]
        out["pip_stderr_tail"] = (r.stderr or "")[-500:]
        out["available"] = r.returncode == 0
    except Exception as e:
        out["available"] = False
        out["error"] = str(e)
    save_json(RESULTS_DIR / "p0b_mlx_optiq.json", out)
    return out


def stage_llamacpp():
    """Convert → GGUF f16 → Q4_K_M/S Q3_K_M ± imatrix; llama-perplexity on WikiText test."""
    out = {"git_commit": _git(), "versions": _versions(), "quants": {}}
    gguf_dir = CHECKPOINTS_DIR / "llamacpp_qwen3_1.7b"
    gguf_dir.mkdir(parents=True, exist_ok=True)
    f16 = gguf_dir / "qwen3-1.7b-f16.gguf"
    log = RESULTS_DIR / "p0b_llamacpp.log"

    # Ensure convert script exists
    convert = None
    for cand in (
        Path("/opt/homebrew/opt/llama.cpp/bin"),
        Path("/opt/homebrew/Cellar/llama.cpp"),
    ):
        pass
    # HF → GGUF via python convert if available in llama.cpp share
    convert_py = None
    for p in Path("/opt/homebrew/Cellar/llama.cpp").rglob("convert_hf_to_gguf.py"):
        convert_py = p
        break
    if convert_py is None:
        # clone into third_party if missing
        tp = ROOT / "third_party" / "llama.cpp"
        if not tp.exists():
            subprocess.run(
                [
                    "git",
                    "clone",
                    "--depth",
                    "1",
                    "https://github.com/ggerganov/llama.cpp.git",
                    str(tp),
                ],
                check=False,
            )
        convert_py = tp / "convert_hf_to_gguf.py"

    out["convert_py"] = str(convert_py) if convert_py else None
    if not f16.exists():
        # Prefer downloading HF snapshot then convert
        from huggingface_hub import snapshot_download

        hf = snapshot_download(
            PRIMARY_MODEL,
            allow_patterns=["*.json", "*.safetensors", "tokenizer*", "*.txt", "*.model"],
        )
        cmd = [sys.executable, str(convert_py), hf, "--outfile", str(f16), "--outtype", "f16"]
        rc = run_cmd(cmd, log)
        out["convert_rc"] = rc
    out["f16_bytes"] = f16.stat().st_size if f16.exists() else None

    # imatrix from C4 cal text
    c4_txt = ROOT / "data" / "c4_cal_for_imatrix.txt"
    if not c4_txt.exists():
        # build from cached c4 docs if present
        docs = ROOT / "data" / "c4_en_validation_docs_1000_s42.json"
        if docs.exists():
            import json as _j

            arr = _j.loads(docs.read_text())
            c4_txt.write_text("\n\n".join(arr[:64]), encoding="utf-8")
    imatrix = gguf_dir / "c4_imatrix.dat"
    if c4_txt.exists() and f16.exists() and not imatrix.exists():
        run_cmd(
            [
                "llama-imatrix",
                "-m",
                str(f16),
                "-f",
                str(c4_txt),
                "-o",
                str(imatrix),
                "--chunks",
                "32",
            ],
            RESULTS_DIR / "p0b_imatrix.log",
        )

    quants = ["Q4_K_M", "Q4_K_S", "Q3_K_M"]
    wt = ROOT / "data" / "wikitext2_test.txt"
    for q in quants:
        for use_im in (False, True):
            key = f"{q}" + ("_imatrix" if use_im else "")
            gpath = gguf_dir / f"qwen3-1.7b-{key}.gguf"
            if not gpath.exists() and f16.exists():
                cmd = ["llama-quantize"]
                if use_im and imatrix.exists():
                    cmd += ["--imatrix", str(imatrix)]
                cmd += [str(f16), str(gpath), q]
                run_cmd(cmd, RESULTS_DIR / f"p0b_quantize_{key}.log")
            entry = {
                "path": str(gpath),
                "bytes": gpath.stat().st_size if gpath.exists() else None,
                "exists": gpath.exists(),
            }
            if gpath.exists() and wt.exists():
                plog = RESULTS_DIR / f"p0b_ppl_{key}.log"
                # llama-perplexity -m model -f file
                run_cmd(
                    [
                        "llama-perplexity",
                        "-m",
                        str(gpath),
                        "-f",
                        str(wt),
                        "-c",
                        "1024",
                        "--chunks",
                        "64",
                    ],
                    plog,
                )
                entry["ppl_log"] = str(plog)
                # parse final PPL if present
                try:
                    txt = plog.read_text(errors="ignore")
                    for line in txt.splitlines()[::-1]:
                        if "Final estimate" in line or "perplexity" in line.lower():
                            entry["ppl_line"] = line.strip()
                            break
                except Exception:
                    pass
            out["quants"][key] = entry
            time.sleep(30)

    # f16 reference PPL
    if f16.exists() and wt.exists():
        plog = RESULTS_DIR / "p0b_ppl_f16.log"
        run_cmd(
            ["llama-perplexity", "-m", str(f16), "-f", str(wt), "-c", "1024", "--chunks", "64"],
            plog,
        )
        out["f16_ppl_log"] = str(plog)

    save_json(RESULTS_DIR / "p0b_llamacpp.json", out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--stage",
        choices=["optiq", "mixed", "dynamic", "ptq", "llamacpp", "all"],
        default="all",
    )
    ap.add_argument("--target-bpw", type=float, default=4.5)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        save_json(RESULTS_DIR / "p0b_baselines_smoke_ok.json", {"ok": True, "stage": args.stage})
        print("p0b smoke ok", flush=True)
        return

    if args.stage in ("all", "optiq"):
        stage_mlx_optiq()
    if args.stage in ("all", "mixed"):
        stage_mixed_recipes()
    if args.stage in ("all", "dynamic"):
        stage_dynamic_quant(args.target_bpw)
        time.sleep(120)
    if args.stage in ("all", "ptq"):
        stage_gptq_awq_dwq()
    if args.stage in ("all", "llamacpp"):
        stage_llamacpp()


if __name__ == "__main__":
    main()
