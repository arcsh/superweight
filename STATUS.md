# STATUS  (2026-12-16T19:37:12Z)

supervisor: pid=36929 state=Ss
run_queue: [(36945, 'S'), (36946, 'S')]
guard: [(36950, 'Ss')]
job: e0_setup state=running progress=3/4 last_progress_age=85s pid=36954 log_age=105s
heartbeat_age: 3.8s

## Queue
started_at=2026-12-16T19:35:27.093286+00:00 k_hours=14.0
- e0_setup: running 
- e1_mechanism: pending 
- e2_reliability: pending 
- e3_pareto: pending 
- e4_seeds: pending 
- e5_llamacpp: done skipped_outputs_exist
- e6_second_family: pending 
- e7_qwen4b: pending 
- e8_downstream: pending 
- e9_relin: pending 
- e10_dynamic: pending 
- paper_assets: pending 

## Host
thermal: nominal
avail_RAM: 11.1 GB
swap: total = 4096.00M  used = 3008.12M  free = 1087.88M  (encrypted)
disk: /dev/disk3s1s1   926Gi    12Gi   679Gi     2%    455k  4.3G    0%   /
power: AC

## Last 5 trips
- 2026-12-16T19:34:06.050031+00:00	action=START	reason=start	pid=36336	label=selftest	estimate_s=3.0	therm_min=1	avail_min_gb=3.0
- 2026-12-16T19:34:09.354012+00:00	action=SIGTERM	reason=wall_time>3x_estimate_no_progress	pgid=36336
- 2026-12-16T19:34:10.433553+00:00	action=SIGKILL	reason=wall_time>3x_estimate_no_progress	pgid=36336
- 2026-12-16T19:34:11.885677+00:00	action=PG_EMPTY	reason=wall_time>3x_estimate_no_progress	pgid=36336
- 2026-12-16T19:35:27.169395+00:00	action=START	reason=start	pid=36954	label=e0_setup	estimate_s=1800.0	therm_min=1	avail_min_gb=3.0

deadline: 2026-12-17T09:35:27Z
