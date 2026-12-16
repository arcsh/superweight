# RESUME — FINAL MISSION handoff

Updated: 2026-12-16T16:08:52Z

## Current phase
**Phase 2 complete → entering Phase 3 soak**

## Deadline
Not started. K_HOURS=16 clock starts at Phase 4 `supervisor.sh start`.

## What's running
Nothing. Selftests CLEAN.

## Exact next action
1. Phase 3: `QUEUE_ONLY=p1_sweep scripts/supervisor.sh start` for 20 min soak.
2. Every 5 min: `python scripts/status.py`; require JSONL growth, heartbeat <15s, RAM>5GB.
3. On pass: stop, record rows/sec, commit, Phase 4.

## Open problems
- P1 JSONL at 343/~1960 — resume during soak/Phase4.

## Continuity
Read RESUME.md; continue FINAL_PROMPT_finish_paper.md.
