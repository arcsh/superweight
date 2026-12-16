#!/usr/bin/env python3
"""CLI: python scripts/validate_result.py <job_id> — check required keys / finite / PPL sanity."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUEUE_V2 = ROOT / "scripts" / "queue_v2.yaml"
QUEUE_V1 = ROOT / "scripts" / "queue.yaml"


def load_jobs() -> list[dict]:
    for path in (QUEUE_V2, QUEUE_V1):
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        try:
            import yaml

            data = yaml.safe_load(text)
            return list(data.get("jobs") or data)
        except ImportError:
            # minimal fallback: not available
            pass
        except Exception:
            pass
    return []


def finite_ok(obj, path="$") -> list[str]:
    bad = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(finite_ok(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(finite_ok(v, f"{path}[{i}]"))
    elif isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            bad.append(path)
    return bad


def ppl_sanity(obj, path="$") -> list[str]:
    """Flag absurd PPLs outside (1, 1e6)."""
    bad = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            lk = str(k).lower()
            # only absolute PPL fields (not delta_ppl / *_ppl_spread)
            is_ppl = lk == "ppl" or lk.startswith("ppl_") or lk.endswith("_ppl")
            if isinstance(v, (int, float)) and is_ppl and "delta" not in lk:
                if math.isfinite(float(v)) and not (1.0 < float(v) < 1e6):
                    bad.append(f"{path}.{k}={v}")
            else:
                bad.extend(ppl_sanity(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(ppl_sanity(v, f"{path}[{i}]"))
    return bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("job_id")
    args = ap.parse_args()
    jobs = {j["id"]: j for j in load_jobs()}
    job = jobs.get(args.job_id)
    if not job:
        print(f"UNKNOWN job_id={args.job_id}", file=sys.stderr)
        return 2

    outs = job.get("outputs") or []
    req = job.get("required_keys") or []
    errors = []
    for rel in outs:
        p = ROOT / rel
        if not p.exists() or p.stat().st_size < 8:
            errors.append(f"missing/empty {rel}")
            continue
        if p.suffix == ".json":
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except Exception as e:
                errors.append(f"{rel} invalid json: {e}")
                continue
            for k in req:
                if k not in data:
                    errors.append(f"{rel} missing key {k}")
            for path in finite_ok(data):
                # skip known optional nan fields (sparse bits / reliability)
                pl = path.lower()
                if any(
                    s in pl
                    for s in (
                        "spearman",
                        "disattenuat",
                        "reliability",
                        "delta_ppl_spread",
                        "agreement_pct",
                        "additivity_gap",
                    )
                ):
                    continue
                errors.append(f"non-finite {rel}:{path}")
            for path in ppl_sanity(data):
                errors.append(f"ppl sanity {rel}:{path}")
            for k, v in (job.get("required_values") or {}).items():
                if data.get(k) != v:
                    errors.append(f"{rel} required_values {k}!={v}")
        elif p.suffix == ".jsonl":
            n = sum(1 for line in p.open() if line.strip())
            min_lines = int(job.get("min_jsonl_lines") or 1)
            if n < min_lines:
                errors.append(f"{rel} lines={n} < min={min_lines}")

    # SKIPPED outputs with skipped:true still OK for e10
    if errors and args.job_id == "e10_dynamic":
        for rel in outs:
            p = ROOT / rel
            if p.exists() and p.suffix == ".json":
                data = json.loads(p.read_text())
                if data.get("skipped") or data.get("status") == "SKIPPED":
                    if "reason" in data or "skipped" in data:
                        print(f"OK {args.job_id} (SKIPPED path)")
                        return 0

    if errors:
        print(f"FAIL {args.job_id}:")
        for e in errors:
            print(f"  - {e}")
        return 1
    print(f"OK {args.job_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
