# Watchdog SELFTEST

Generated: 2026-12-16T15:02:12.177145+00:00
Host: Apple Silicon guard self-tests

| Test | Result | Elapsed | Expected | Actual |
|---|---|---:|---|---|
| self-check | PASS | 0.11s | rc=0 | rc=0 |
| estimate-s mandatory | PASS | 0.01s | rc=2 refuse without --estimate-s | rc=2 stderr=guard: --estimate-s SEC is mandatory (refusing unguarded wall clock) |
| memory kill | PASS | 9.13s | SIGTERM/rc=126 within ~20-40s; mem released | rc=126 elapsed=9.1s avail 10.1->10.2GB |
| process-group kill | PASS | 14.63s | rc=124, PG_EMPTY, no leftovers | rc=124 PG_EMPTY=True pgrep='' |
| wall-time kill | PASS | 21.42s | rc=124 at ~18s (3x) | rc=124 elapsed=21.4s wall_trip=True |
| dead-man switch | PASS | 25.49s | job self-exit within 75s (exit 3) | wrapper_rc=-9 orphans='' out='_min_gb=3.0\nsafety: mlx memory_limit=15032385536\nalive\nsafety: dead-man: heartbeat age  |
| thermal pause | PASS | 47.1s | state T then CONT; job rc=0 | rc=0 state_during='S' |
| power path | PASS | 36.66s | pause on battery, resume on AC, rc=0 | rc=0 state_batt='S' |
| MLX cap | PASS | 2.21s | clean exit (hard error or soft-over detect); no stall | rc=0 out='ory_limit=1073741824\nLIMIT 1073741824\nactive 1073741824\nactive 2147483648\nMLX_SOFT_OVER_LIMIT 2147483648 1 |
| lock | PASS | 3.16s | second rc=131 | rc=131 stderr='guard: another guarded job holds watchdog/job.lock (exit 131)' |
| unguarded refusal | PASS | 0.02s | rc=2 | rc=2 stderr='safety: GUARD_PGID unset — refuse unguarded heavy run (use ./watchdog/run.sh)' |

**Overall: PASS** (11/11)

## self-check
- cmd: `./watchdog/run.sh --self-check`
- expected: rc=0
- actual: rc=0
- notes: self-check OK
  chip thermal=nominal mem_pressure=normal
  cpu=10.0% gpu=14.0 ram=9.4GB
  unavailable: cpu_temp_c, gpu_freq_mhz, gpu_temp_c


## estimate-s mandatory
- cmd: `./watchdog/run.sh true`
- expected: rc=2 refuse without --estimate-s
- actual: rc=2 stderr=guard: --estimate-s SEC is mandatory (refusing unguarded wall clock)

## memory kill
- cmd: `WATCHDOG_AVAIL_MIN_GB=8.64 alloc 2GB touched`
- expected: SIGTERM/rc=126 within ~20-40s; mem released
- actual: rc=126 elapsed=9.1s avail 10.1->10.2GB

## process-group kill
- cmd: `parent ignores SIGTERM + 2x sleep 600; wall kill`
- expected: rc=124, PG_EMPTY, no leftovers
- actual: rc=124 PG_EMPTY=True pgrep=''

## wall-time kill
- cmd: `estimate_s=6 sleep 120`
- expected: rc=124 at ~18s (3x)
- actual: rc=124 elapsed=21.4s wall_trip=True

## dead-man switch
- cmd: `kill -9 guard; safety dead-man`
- expected: job self-exit within 75s (exit 3)
- actual: wrapper_rc=-9 orphans='' out='_min_gb=3.0\nsafety: mlx memory_limit=15032385536\nalive\nsafety: dead-man: heartbeat age 21.2s > 20.0s; flushing + exit 3\n'

## thermal pause
- cmd: `WATCHDOG_FAKE_THERMAL_FILE 2 then 0`
- expected: state T then CONT; job rc=0
- actual: rc=0 state_during='S'

## power path
- cmd: `WATCHDOG_FAKE_ON_AC_FILE 0→1`
- expected: pause on battery, resume on AC, rc=0
- actual: rc=0 state_batt='S'

## MLX cap
- cmd: `set 1GB limit; allocate past it`
- expected: clean exit (hard error or soft-over detect); no stall
- actual: rc=0 out='ory_limit=1073741824\nLIMIT 1073741824\nactive 1073741824\nactive 2147483648\nMLX_SOFT_OVER_LIMIT 2147483648 1073741824\n[guard] 2026-12-16T15:02:08.976585+00:00\taction=DONE\treason=exit\trc=0\telapsed_s=2.1\n'

## lock
- cmd: `two heavy guarded jobs`
- expected: second rc=131
- actual: rc=131 stderr='guard: another guarded job holds watchdog/job.lock (exit 131)'

## unguarded refusal
- cmd: `init_safety() without GUARD_PGID`
- expected: rc=2
- actual: rc=2 stderr='safety: GUARD_PGID unset — refuse unguarded heavy run (use ./watchdog/run.sh)'
