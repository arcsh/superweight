# STATUS  (2026-12-16T18:39:32Z)

supervisor: pid=27830 state=Ss
run_queue: [(27846, 'S'), (27847, 'S')]
guard: [(27848, 'S')]
job: p2_relin state=running progress=None/None last_progress_age=4s pid=27852 log_age=4s
heartbeat_age: 1.0s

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
avail_RAM: 4.1 GB
swap: total = 7168.00M  used = 5857.50M  free = 1310.50M  (encrypted)
disk: /dev/disk3s1s1   926Gi    12Gi   675Gi     2%    455k  4.3G    0%   /
power: AC

## Last 5 trips
- 2026-12-16T18:25:13.909028+00:00	action=DONE	reason=exit	rc=1	elapsed_s=10.1
- 2026-12-16T18:26:11.339330+00:00	action=START	reason=start	pid=26185	label=p2_relin	estimate_s=5400.0	therm_min=1	avail_min_gb=3.0
- 2026-12-16T18:34:54.506218+00:00	action=DONE	reason=exit	rc=1	elapsed_s=523.2
- 2026-12-16T18:34:54.670514+00:00	action=START	reason=start	pid=27332	label=p2_relin	estimate_s=5400.0	therm_min=1	avail_min_gb=3.0
- 2026-12-16T18:39:26.560614+00:00	action=START	reason=start	pid=27852	label=p2_relin	estimate_s=5400.0	therm_min=1	avail_min_gb=3.0

deadline: 2026-12-17T10:39:26Z
