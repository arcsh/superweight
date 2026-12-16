# RESUME — FINAL MISSION handoff

Updated: 2026-12-16T15:55Z (UTC)

## Current phase
**Phase 1 complete → entering Phase 2**

## Deadline
Not started. K_HOURS=16 clock starts at Phase 4 `supervisor.sh start`.

## What's running
Nothing. Quiesce CLEAN. No supervisor/queue/guard.

## Exact next action
1. Implement Phase 2a–2e (thermal policy, dead-man 300s, supervisor.sh, status.py, logits disk cache, selftests T12–T16).
2. Pass all selftests; commit `watchdog v3: sane thermal, robust heartbeat, single supervisor`.
3. Phase 3 soak 20 min with p1_sweep only.

## Open problems
- P1 sweep partial: 343 / ~1960 rows in `results/p1_sensitivity_p1_c4_8x512.jsonl` — DO NOT DELETE.
- Old thermal policy paused on fair/moderate (too aggressive) — fix in 2a.
- Babysitters retired to `scripts/_retired/`.

## Key paths
- Prompt: `FINAL_PROMPT_finish_paper.md`
- Done check: `python scripts/check_done.py`
- Inventory: `STATE_AT_RESUME.md`
- Queue backup: `results/queue_state.prev.json`
- Queue reset: `results/queue_state.json` (empty jobs)

## Continuity command for fresh agent
Read `RESUME.md` and continue `FINAL_PROMPT_finish_paper.md` from the phase it names.
