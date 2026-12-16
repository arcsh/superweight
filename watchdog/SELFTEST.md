# Watchdog SELFTEST

Generated: 2026-12-16T16:08:47.144338+00:00
Host: Apple Silicon guard self-tests

| Test | Result | Elapsed | Expected | Actual |
|---|---|---:|---|---|
| self-check | PASS | 0.08s | rc=0 | rc=0 |
| estimate-s mandatory | PASS | 0.01s | rc=2 refuse without --estimate-s | rc=2 stderr=guard: --estimate-s SEC is mandatory (refusing unguarded wall clock) |
| memory kill | PASS | 4.73s | SIGTERM/rc=126 within ~20-40s; mem released | rc=126 elapsed=4.7s avail 11.7->11.9GB |
| process-group kill | PASS | 14.51s | rc=124, PG_EMPTY, no leftovers | rc=124 PG_EMPTY=True pgrep='' |
| wall-time kill | PASS | 21.34s | rc=124 at ~18s (3x) | rc=124 elapsed=21.3s wall_trip=True |
| dead-man switch | PASS | 25.48s | job self-exit within 75s (exit 3) | wrapper_rc=-9 orphans='' out=' mlx memory_limit=15032385536\nalive\nsafety: dead-man: heartbeat age 21.2s > 20.0s and GU |
| thermal pause | PASS | 46.08s | state T then CONT; job rc=0 | rc=0 state_during='S' |
| power path | PASS | 37.48s | pause on battery, resume on AC, rc=0 | rc=0 state_batt='S' |
| MLX cap | PASS | 2.17s | clean exit (hard error or soft-over detect); no stall | rc=0 out='ory_limit=1073741824\nLIMIT 1073741824\nactive 1073741824\nactive 2147483648\nMLX_SOFT_OVER_LIMIT 2147483648 1 |
| lock | PASS | 3.16s | second rc=131 | rc=131 stderr='guard: another guarded job holds watchdog/job.lock (exit 131)' |
| unguarded refusal | PASS | 0.02s | rc=2 | rc=2 stderr='safety: GUARD_PGID unset — refuse unguarded heavy run (use ./watchdog/run.sh)' |
| T12 thermal levels | PASS | 15.64s | fair not paused; serious pause+resume; critical TERM | fair='S' serious='S' resumed='S' rc=128 |
| T13 slow sensor heartbeat | PASS | 64.5s | heartbeat age <10s throughout | ages=[2.9, 5.0, 2.0, 4.1, 1.1, 3.1] max=5.0 |
| T14 deadman STOP vs KILL | PASS | 52.38s | job lives during STOP; exits after KILL | alive_during_stop=True gone=True orphans='' rc=-9 |
| T15 supervisor single | PASS | 10.65s | second exits 0; ≤1 tree | p1=0 p2=0 trees=1 out2='supervisor already running pid=4629' |
| T16 supervisor stop | PASS | 9.64s | tree empty, no T leftovers | pgrep='' T=[] |

**Overall: PASS** (16/16)

## self-check
- cmd: `./watchdog/run.sh --self-check`
- expected: rc=0
- actual: rc=0
- notes: self-check OK
  chip thermal=nominal mem_pressure=normal
  cpu=26.666666666666668% gpu=0.0 ram=10.7GB
  unavailable: cpu_temp_c, gpu_freq_mhz, gpu_temp_c


## estimate-s mandatory
- cmd: `./watchdog/run.sh true`
- expected: rc=2 refuse without --estimate-s
- actual: rc=2 stderr=guard: --estimate-s SEC is mandatory (refusing unguarded wall clock)

## memory kill
- cmd: `WATCHDOG_AVAIL_MIN_GB=13.69 (floor>avail)`
- expected: SIGTERM/rc=126 within ~20-40s; mem released
- actual: rc=126 elapsed=4.7s avail 11.7->11.9GB

## process-group kill
- cmd: `parent ignores SIGTERM + 2x sleep 600; wall kill`
- expected: rc=124, PG_EMPTY, no leftovers
- actual: rc=124 PG_EMPTY=True pgrep=''

## wall-time kill
- cmd: `estimate_s=6 sleep 120`
- expected: rc=124 at ~18s (3x)
- actual: rc=124 elapsed=21.3s wall_trip=True

## dead-man switch
- cmd: `kill -9 guard; safety dead-man`
- expected: job self-exit within 75s (exit 3)
- actual: wrapper_rc=-9 orphans='' out=' mlx memory_limit=15032385536\nalive\nsafety: dead-man: heartbeat age 21.2s > 20.0s and GUARD_PID dead; flushing + exit 3\n'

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
- actual: rc=0 out='ory_limit=1073741824\nLIMIT 1073741824\nactive 1073741824\nactive 2147483648\nMLX_SOFT_OVER_LIMIT 2147483648 1073741824\n[guard] 2026-12-16T16:06:11.135668+00:00\taction=DONE\treason=exit\trc=0\telapsed_s=2.1\n'

## lock
- cmd: `two heavy guarded jobs`
- expected: second rc=131
- actual: rc=131 stderr='guard: another guarded job holds watchdog/job.lock (exit 131)'

## unguarded refusal
- cmd: `init_safety() without GUARD_PGID`
- expected: rc=2
- actual: rc=2 stderr='safety: GUARD_PGID unset — refuse unguarded heavy run (use ./watchdog/run.sh)'

## T12 thermal levels
- cmd: `fair→serious→critical`
- expected: fair not paused; serious pause+resume; critical TERM
- actual: fair='S' serious='S' resumed='S' rc=128

## T13 slow sensor heartbeat
- cmd: `WATCHDOG_SLOW_SENSOR_S=30 on vm_stat`
- expected: heartbeat age <10s throughout
- actual: ages=[2.9, 5.0, 2.0, 4.1, 1.1, 3.1] max=5.0

## T14 deadman STOP vs KILL
- cmd: `STOP 25s then KILL -9`
- expected: job lives during STOP; exits after KILL
- actual: alive_during_stop=True gone=True orphans='' rc=-9

## T15 supervisor single
- cmd: `two supervisor.sh start`
- expected: second exits 0; ≤1 tree
- actual: p1=0 p2=0 trees=1 out2='supervisor already running pid=4629'

## T16 supervisor stop
- cmd: `supervisor.sh stop`
- expected: tree empty, no T leftovers
- actual: pgrep='' T=[]
