#!/usr/bin/env python3
"""E5: convert p0b_llamacpp.json → e5_llamacpp.json with mb/bpw/degradation vs f16."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts._e_common import (  # noqa: E402
    add_common_args,
    bpw_from_bytes,
    git_rev,
    parse_ppl_line,
    save_json,
)
from src.config import RESULTS_DIR  # noqa: E402

SRC = RESULTS_DIR / "p0b_llamacpp.json"
OUT = RESULTS_DIR / "e5_llamacpp.json"
N_PARAMS = 1_720_000_000


def main() -> None:
    ap = add_common_args(argparse.ArgumentParser())
    args = ap.parse_args()

    from src.safety import init_safety

    init_safety(light=True)  # convert-only; always light

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if args.smoke and not SRC.exists():
        save_json(
            OUT,
            {
                "rows": [
                    {
                        "method": "Q4_K_M",
                        "mb": 1056.0,
                        "bpw": 5.1,
                        "ppl": 9.81,
                        "degradation_vs_f16": 0.38,
                    }
                ],
                "f16_ppl": 9.43,
                "smoke": True,
                "ok": True,
                "git_commit": git_rev(),
            },
        )
        print("E5 smoke ok", flush=True)
        return

    if not SRC.exists():
        save_json(
            OUT,
            {
                "rows": [],
                "error": "missing results/p0b_llamacpp.json",
                "ok": False,
                "git_commit": git_rev(),
            },
        )
        raise SystemExit("missing p0b_llamacpp.json — no new compute in E5")

    src = json.loads(SRC.read_text(encoding="utf-8"))
    f16_ppl = None
    f16_log = src.get("f16_ppl_log")
    if f16_log and Path(f16_log).exists():
        f16_ppl = parse_ppl_line(Path(f16_log).read_text(errors="ignore"))
    f16_bytes = src.get("f16_bytes") or 0

    rows = []
    for name, q in (src.get("quants") or {}).items():
        ppl = parse_ppl_line(q.get("ppl_line") or "")
        nbytes = int(q.get("bytes") or 0)
        deg = (ppl - f16_ppl) if (ppl is not None and f16_ppl is not None) else None
        rows.append(
            {
                "method": name,
                "mb": nbytes / (1024 * 1024) if nbytes else None,
                "bpw": bpw_from_bytes(nbytes, N_PARAMS) if nbytes else None,
                "ppl": ppl,
                "degradation_vs_f16": deg,
                "bytes": nbytes,
                "path": q.get("path"),
            }
        )

    save_json(
        OUT,
        {
            "rows": rows,
            "f16_ppl": f16_ppl,
            "f16_bytes": f16_bytes,
            "f16_mb": (f16_bytes / (1024 * 1024)) if f16_bytes else None,
            "source": str(SRC),
            "ok": True,
            "git_commit": git_rev(),
        },
    )
    print(f"E5 done rows={len(rows)}", flush=True)


if __name__ == "__main__":
    main()
