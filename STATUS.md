# STATUS  (2026-12-16T18:45:18Z)

supervisor: pid=28793 state=Ss
run_queue: [(28809, 'S'), (28810, 'S')]
guard: [(28811, 'S')]
job: p2_relin state=running progress=None/None last_progress_age=6s pid=28821 log_age=6s
heartbeat_age: 1.9s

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
thermal: nominal
avail_RAM: 5.3 GB
swap: total = 10240.00M  used = 8629.50M  free = 1610.50M  (encrypted)
disk: /dev/disk3s1s1   926Gi    12Gi   672Gi     2%    455k  4.3G    0%   /
power: AC

## Last 5 trips
- 2026-12-16T18:42:29.029695+00:00	action=PG_EMPTY	reason=swap_growth>2GB/5min	pgid=27852
- 2026-12-16T18:42:29.209157+00:00	action=START	reason=start	pid=28226	label=p2_relin	estimate_s=5400.0	therm_min=1	avail_min_gb=3.0
- 2026-12-16T18:44:54.896299+00:00	action=START	reason=start	pid=28704	label=suite_dbg	estimate_s=60.0	therm_min=1	avail_min_gb=3.0
- 2026-12-16T18:45:04.992703+00:00	action=DONE	reason=exit	rc=0	elapsed_s=10.1
- 2026-12-16T18:45:11.129999+00:00	action=START	reason=start	pid=28821	label=p2_relin	estimate_s=5400.0	therm_min=1	avail_min_gb=3.0

deadline: 2026-12-17T10:45:11Z
