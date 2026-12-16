# Watchdog SELFTEST

Generated: 2026-12-16T19:34:13.610939+00:00
Host: Apple Silicon guard self-tests

| Test | Result | Elapsed | Expected | Actual |
|---|---|---:|---|---|
| T17 stall kill | PASS | 6.27s | killed_stall True | killed_stall=True child_rc=-15 |
| T18 progress-aware wall | PASS | 20.34s | prog rc=0, stall rc=124 | prog=0 stall=124 |
| T19 swap+RAM gate | PASS | 0.04s | healthy not kill; low kill | rc=0 healthy_kill False low_kill True
 |
| T20 SIGTERM flush | PASS | 1.58s | rows>=5 flushed | rows=15 rc=143 |
| T21 mem-tier bump | PASS | 0.0s | tier=1 and flag present | tier=1 cmd=['.venv/bin/python', 'scripts/e3_pareto.py', '--mem-tier', '1'] |
| T22 no hang | PASS | 0.08s | timeout/clean empty stdin | push=done
 stdin=empty |

**Overall: PASS** (6/6)

## T17 stall kill
- cmd: `ProgressWatchdog stall`
- expected: killed_stall True
- actual: killed_stall=True child_rc=-15

## T18 progress-aware wall
- cmd: `progressing vs stalled past 3x est`
- expected: prog rc=0, stall rc=124
- actual: prog=0 stall=124

## T19 swap+RAM gate
- cmd: `healthy vs low RAM swap growth`
- expected: healthy not kill; low kill
- actual: rc=0 healthy_kill False low_kill True


## T20 SIGTERM flush
- cmd: `SIGTERM mid-write JSONL`
- expected: rows>=5 flushed
- actual: rows=15 rc=143

## T21 mem-tier bump
- cmd: `next_mem_tier(0,126)+inject`
- expected: tier=1 and flag present
- actual: tier=1 cmd=['.venv/bin/python', 'scripts/e3_pareto.py', '--mem-tier', '1']

## T22 no hang
- cmd: `bad push timeout + stdin DEVNULL`
- expected: timeout/clean empty stdin
- actual: push=done
 stdin=empty


## Note (overnight make-it-a-paper)
- T17–T22: PASS (this file).
- guard.py/safety.py changed for §0.7 C; T17–T22 cover stall, progress-aware wall, swap+RAM, SIGTERM flush, mem-tier, no-hang.
- Prior T1–T16 PASS recorded in previous SELFTEST (thermal v3, deadman, supervisor single/stop).
