"""Shared helpers for overnight queue-v2 experiment scripts (e0–e10)."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
LIVE = RESULTS / "live_status.json"

# Cal seeds: A=42 (primary), B=1042 (reliability), C/D for seed stability
SEED_A = 42
SEED_B = 1042
SEED_C = 2042
SEED_D = 3042

# mem-tier → (cal_n, cal_len, n_eval, eval_len)
MEM_TIER = {
    0: (8, 512, 64, 1024),
    1: (4, 256, 32, 1024),
    2: (2, 128, 16, 512),
}


def add_common_args(ap: argparse.ArgumentParser) -> argparse.ArgumentParser:
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--mem-tier", type=int, choices=(0, 1, 2), default=0)
    return ap


def mem_sizes(mem_tier: int, *, smoke: bool) -> tuple[int, int, int, int]:
    if smoke:
        return 1, 64, 2, 64
    return MEM_TIER.get(int(mem_tier), MEM_TIER[0])


def git_rev() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


def write_live(
    job: str,
    *,
    rows_done: int = 0,
    rows_total: int = 0,
    state: str = "running",
    **extra: Any,
) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    payload = {
        "job": job,
        "rows_done": rows_done,
        "rows_total": rows_total,
        "last_progress_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "state": state,
        "pid": os.getpid(),
        **extra,
    }
    try:
        LIVE.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    except Exception:
        pass


class LiveTicker:
    """Write live_status.json every ~interval_s during long loops."""

    def __init__(self, job: str, rows_total: int = 0, interval_s: float = 45.0):
        self.job = job
        self.rows_total = rows_total
        self.rows_done = 0
        self.interval_s = interval_s
        self._last = 0.0

    def tick(self, rows_done: Optional[int] = None, state: str = "running", force: bool = False):
        if rows_done is not None:
            self.rows_done = rows_done
        now = time.time()
        if force or (now - self._last) >= self.interval_s:
            write_live(
                self.job,
                rows_done=self.rows_done,
                rows_total=self.rows_total,
                state=state,
            )
            self._last = now

    def done(self):
        write_live(
            self.job,
            rows_done=self.rows_done,
            rows_total=self.rows_total,
            state="done",
        )


def spearman(a, b) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if len(a) < 2:
        return float("nan")
    ra = a.argsort().argsort().astype(np.float64)
    rb = b.argsort().argsort().astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    den = np.sqrt((ra**2).sum() * (rb**2).sum())
    return float((ra * rb).sum() / den) if den > 0 else float("nan")


def bootstrap_delta(nll_a: np.ndarray, nll_b: np.ndarray, n_boot: int = 5000, seed: int = 12345) -> dict:
    n = len(nll_a)
    rng = np.random.default_rng(seed)
    ppl_a = float(np.exp(np.mean(nll_a)))
    ppl_b = float(np.exp(np.mean(nll_b)))
    boots = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[i] = float(np.exp(np.mean(nll_a[idx])) - np.exp(np.mean(nll_b[idx])))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "ppl_a": ppl_a,
        "ppl_b": ppl_b,
        "delta_ppl": ppl_a - ppl_b,
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "ci95": [float(lo), float(hi)],
    }


def dir_bytes(p: Path) -> int:
    if not p.exists():
        return 0
    return sum(x.stat().st_size for x in p.rglob("*") if x.is_file())


def mb_of(p: Path) -> float:
    return dir_bytes(p) / (1024.0 * 1024.0)


def bpw_from_bytes(nbytes: int, n_params: int) -> float:
    if n_params <= 0:
        return float("nan")
    return (nbytes * 8.0) / float(n_params)


def parse_ppl_line(text: str) -> Optional[float]:
    m = re.search(r"PPL\s*=\s*([0-9.]+)", text or "")
    return float(m.group(1)) if m else None


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str) + "\n", encoding="utf-8")


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except Exception:
            continue
    return rows


def build_items_from_rows(rows: list[dict], *, kind: Optional[str] = None) -> list:
    """Build knapsack items from sensitivity JSONL rows (name/bits/kl/n_weights)."""
    from src.config import DEFAULT_GROUP_SIZE

    by: dict = {}
    for r in rows:
        if kind is not None and r.get("kind") != kind:
            continue
        by.setdefault(r["name"], {})[int(r["bits"])] = r
    items = []
    for name, bm in by.items():
        kl_by = {b: float(bm[b]["kl"]) for b in bm}
        if 2 not in kl_by and 3 in kl_by:
            kl_by[2] = kl_by[3] * 1.4
        if 4 not in kl_by and 3 in kl_by:
            kl_by[4] = kl_by[3]
        if 8 not in kl_by:
            kl_by[8] = min(kl_by.values()) * 0.5
        items.append(
            {
                "name": name,
                "n_weights": int(next(iter(bm.values()))["n_weights"]),
                "n_protect": 0,
                "group_size": DEFAULT_GROUP_SIZE,
                "kl_by_bits": kl_by,
            }
        )
    items.sort(key=lambda x: x["name"])
    return items
