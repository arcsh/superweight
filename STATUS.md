# STATUS  (2026-12-16T17:50:28Z)

supervisor: pid=20447 state=Ss
run_queue: [(20463, 'S'), (20464, 'S')]
guard: [(20465, 'S')]
job: p4_qwen4b state=running progress=None/None last_progress_age=3s pid=20469 log_age=3s
heartbeat_age: 1.2s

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
- p5_downstream: running 
- p2_relin: pending 
- p6_sw: pending 
- paper_assets: pending 

## Host
thermal: nominal
avail_RAM: 12.4 GB
swap: total = 5120.00M  used = 3718.06M  free = 1401.94M  (encrypted)
disk: /dev/disk3s1s1   926Gi    12Gi   683Gi     2%    455k  4.3G    0%   /
power: AC

## Last 5 trips
- 2026-12-16T17:45:43.002526+00:00	action=DONE	reason=exit	rc=0	elapsed_s=940.5
- 2026-12-16T17:47:43.270250+00:00	action=START	reason=start	pid=20051	label=p4_llama3b	estimate_s=9000.0	therm_min=1	avail_min_gb=3.0
- 2026-12-16T17:47:53.378322+00:00	action=DONE	reason=exit	rc=0	elapsed_s=10.1
- 2026-12-16T17:49:53.592901+00:00	action=START	reason=start	pid=20304	label=p5_downstream	estimate_s=5400.0	therm_min=1	avail_min_gb=3.0
- 2026-12-16T17:50:22.230489+00:00	action=START	reason=start	pid=20469	label=p4_qwen4b	estimate_s=9000.0	therm_min=1	avail_min_gb=3.0

deadline: 2026-12-17T09:50:22Z
