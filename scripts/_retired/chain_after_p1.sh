#!/usr/bin/env bash
# Wait for orphan p1_sweep to finish, then start full run_queue (resumes / skips done).
set -euo pipefail
cd "$(dirname "$0")/.."
LOG=logs/overnight_queue.log
mkdir -p logs

echo "[chain] $(date -u +%Y-%m-%dT%H:%M:%SZ) waiting for p1_sim_vs_deploy to exit pid=$$" | tee -a "$LOG"
while pgrep -f 'scripts/p1_sim_vs_deploy.py' >/dev/null 2>&1; do
  sleep 60
done

# clear stale running marker so queue can re-evaluate
.venv/bin/python - <<'PY'
import json
from pathlib import Path
from datetime import datetime, timezone
p = Path("results/queue_state.json")
st = json.loads(p.read_text()) if p.exists() else {}
st["started_at"] = datetime.now(timezone.utc).isoformat()
st["k_hours"] = float((__import__("os").environ.get("K_HOURS") or "16"))
st["note"] = "chain_after_p1: resume queue after orphan p1 finished"
jobs = st.setdefault("jobs", {})
if jobs.get("p1_sweep", {}).get("status") == "running":
    jobs["p1_sweep"] = {
        "status": "failed",
        "summary": "parent queue died; orphan finished; queue will validate/resume",
        "finished": datetime.now(timezone.utc).isoformat(),
    }
p.write_text(json.dumps(st, indent=2))
print("state updated")
PY

echo "[chain] $(date -u +%Y-%m-%dT%H:%M:%SZ) starting run_queue" | tee -a "$LOG"
export K_HOURS="${K_HOURS:-16}"
exec /usr/bin/caffeinate -dimsu .venv/bin/python scripts/run_queue.py --k-hours "$K_HOURS"
