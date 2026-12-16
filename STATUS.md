# STATUS  (2026-12-16T17:59:08Z)

supervisor: pid=22617 state=Ss
run_queue: [(22633, 'S'), (22634, 'S')]
guard: [(22635, 'S')]
job: p4_qwen4b state=running progress=None/None last_progress_age=5s pid=22639 log_age=5s
heartbeat_age: 2.0s

## Queue
started_at=2026-12-16T16:50:56.413179+00:00 k_hours=16.0
- p1_sweep: done skipped_outputs_exist
- p1_analyze: done skipped_outputs_exist
- p1_pack_eval: done skipped_outputs_exist
- p0b_dynamic: SKIPPED 
- p0b_llamacpp: done skipped_outputs_exist
- p0b_eval: done skipped_outputs_exist
- p4_qwen4b: running 
- p4_llama3b: pending 
- p5_downstream: pending 
- p2_relin: pending 
- p6_sw: pending 
- paper_assets: pending 

## Host
thermal: fair
avail_RAM: 3.3 GB
swap: total = 5120.00M  used = 3694.06M  free = 1425.94M  (encrypted)
disk: /dev/disk3s1s1   926Gi    12Gi   683Gi     2%    455k  4.3G    0%   /
power: AC

## Last 5 trips
- 2026-12-16T17:50:42.545940+00:00	action=DONE	reason=exit	rc=1	elapsed_s=10.1
- 2026-12-16T17:50:53.351841+00:00	action=START	reason=start	pid=20741	label=p4debug	estimate_s=300.0	therm_min=1	avail_min_gb=3.0
- 2026-12-16T17:55:55.169426+00:00	action=SIGSTOP	reason=thermal_serious	level=2	cool_s=300.0	pauses_1h=1
- 2026-12-16T17:56:25.715134+00:00	action=SIGCONT	reason=thermal_serious_resume	level=1	cool_s=30.5
- 2026-12-16T17:59:01.217350+00:00	action=START	reason=start	pid=22639	label=p4_qwen4b	estimate_s=9000.0	therm_min=1	avail_min_gb=3.0

deadline: 2026-12-17T09:59:01Z
