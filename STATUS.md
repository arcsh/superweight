# STATUS  (2026-12-16T18:57:03Z)

supervisor: pid=30959 state=Ss
run_queue: [(30975, 'S'), (30976, 'S')]
guard: [(30977, 'S')]
job: paper_assets state=paused_thermal progress=None/None last_progress_age=6s pid=30981 log_age=6s
heartbeat_age: 1.1s

## Queue
started_at=2026-12-16T16:50:56.413179+00:00 k_hours=16.0
- p1_sweep: done skipped_outputs_exist
- p1_analyze: done skipped_outputs_exist
- p1_pack_eval: done skipped_outputs_exist
- p0b_dynamic: SKIPPED 
- p0b_llamacpp: done skipped_outputs_exist
- p0b_eval: done skipped_outputs_exist
- p4_qwen4b: done skipped_outputs_exist
- p4_llama3b: SKIPPED 
- p5_downstream: done skipped_outputs_exist
- p2_relin: done skipped_outputs_exist
- p6_sw: done skipped_outputs_exist
- paper_assets: running 

## Host
thermal: serious
avail_RAM: 16.2 GB
swap: total = 6144.00M  used = 4843.00M  free = 1301.00M  (encrypted)
disk: /dev/disk3s1s1   926Gi    12Gi   676Gi     2%    455k  4.3G    0%   /
power: AC

## Last 5 trips
- 2026-12-16T18:54:33.820198+00:00	action=PG_EMPTY	reason=swap_growth>2GB/5min	pgid=29809
- 2026-12-16T18:54:34.166427+00:00	action=START	reason=start	pid=30517	label=p2_relin	estimate_s=5400.0	therm_min=1	avail_min_gb=3.0
- 2026-12-16T18:56:04.835842+00:00	action=SIGSTOP	reason=thermal_serious	level=2	cool_s=300.0	pauses_1h=1
- 2026-12-16T18:56:57.794194+00:00	action=START	reason=start	pid=30981	label=paper_assets	estimate_s=1800.0	therm_min=1	avail_min_gb=3.0
- 2026-12-16T18:56:57.817118+00:00	action=SIGSTOP	reason=thermal_serious	level=2	cool_s=300.0	pauses_1h=1

deadline: 2026-12-17T10:56:57Z
