#!/usr/bin/env python3
"""Start supervisor.sh _run in a new session; print PID. Used by supervisor.sh start."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "logs" / "supervisor.log"
LOG.parent.mkdir(parents=True, exist_ok=True)

log_fh = open(LOG, "a", buffering=1)
env = os.environ.copy()
p = subprocess.Popen(
    ["bash", str(ROOT / "scripts" / "supervisor.sh"), "_run"],
    stdin=subprocess.DEVNULL,
    stdout=log_fh,
    stderr=subprocess.STDOUT,
    cwd=str(ROOT),
    env=env,
    start_new_session=True,
)
print(p.pid)
sys.stdout.flush()
