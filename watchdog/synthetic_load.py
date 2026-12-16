#!/usr/bin/env python3
"""Lightweight synthetic workload for watchdog smoke tests.

Allocates a modest numpy/list buffer and burns some CPU for --seconds.
Does not aim to stress the machine — only to exercise process association.
"""

from __future__ import annotations

import argparse
import os
import time


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--seconds", type=float, default=6.0)
    p.add_argument("--mb", type=int, default=64, help="allocate this many MiB")
    args = p.parse_args()

    print(f"[synthetic] pid={os.getpid()} alloc={args.mb}MiB burn={args.seconds}s", flush=True)
    buf = bytearray(args.mb * 1024 * 1024)
    # Touch pages so RSS reflects allocation
    for i in range(0, len(buf), 4096):
        buf[i] = 1

    end = time.time() + args.seconds
    n = 0
    while time.time() < end:
        # Busy-ish loop with occasional sleep so CPU isn't pegged forever
        x = 0
        for i in range(200_000):
            x += i * i
        n += 1
        if n % 5 == 0:
            time.sleep(0.05)
        if n % 20 == 0:
            print(f"[synthetic] tick n={n} checksum={x}", flush=True)

    print(f"[synthetic] done n={n}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
