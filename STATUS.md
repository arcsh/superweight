# STATUS  (2026-12-16T18:51:37Z)

supervisor: pid=29787 state=Ss
run_queue: [(29803, 'S'), (29804, 'S')]
guard: [(29805, 'S')]
job: p2_relin state=paused_thermal progress=None/None last_progress_age=55s pid=29809 log_age=55s
heartbeat_age: 2.0s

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
- p2_relin: running 
- p6_sw: pending 
- paper_assets: pending 

## Host
thermal: serious
avail_RAM: 3.3 GB
swap: total = 12288.00M  used = 11560.88M  free = 727.12M  (encrypted)
disk: /dev/disk3s1s1   926Gi    12Gi   670Gi     2%    455k  4.3G    0%   /
power: AC

## Last 5 trips
- 2026-12-16T18:48:03.745905+00:00	action=PG_EMPTY	reason=swap_growth>2GB/5min	pgid=28821
- 2026-12-16T18:48:03.918266+00:00	action=START	reason=start	pid=29155	label=p2_relin	estimate_s=5400.0	therm_min=1	avail_min_gb=3.0
- 2026-12-16T18:50:40.896469+00:00	action=START	reason=start	pid=29580	label=p2_relin	estimate_s=5400.0	therm_min=1	avail_min_gb=3.0
- 2026-12-16T18:51:30.960665+00:00	action=START	reason=start	pid=29809	label=p2_relin	estimate_s=5400.0	therm_min=1	avail_min_gb=3.0
- 2026-12-16T18:51:31.003778+00:00	action=SIGSTOP	reason=thermal_serious	level=2	cool_s=300.0	pauses_1h=1

deadline: 2026-12-17T10:51:30Z
