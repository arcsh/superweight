# STATUS  (2026-12-16T18:31:23Z)

supervisor: pid=26163 state=Ss
run_queue: [(26179, 'S'), (26180, 'S')]
guard: [(26181, 'S')]
job: p2_relin state=running progress=None/None last_progress_age=70s pid=26185 log_age=70s
heartbeat_age: 0.6s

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
avail_RAM: 6.6 GB
swap: total = 7168.00M  used = 5724.69M  free = 1443.31M  (encrypted)
disk: /dev/disk3s1s1   926Gi    12Gi   676Gi     2%    455k  4.3G    0%   /
power: AC

## Last 5 trips
- 2026-12-16T18:24:50.914704+00:00	action=START	reason=start	pid=25843	label=p4_llama3b	estimate_s=9000.0	therm_min=1	avail_min_gb=3.0
- 2026-12-16T18:25:01.008048+00:00	action=DONE	reason=exit	rc=1	elapsed_s=10.1
- 2026-12-16T18:25:03.818208+00:00	action=START	reason=start	pid=25919	label=p4_llama3b	estimate_s=9000.0	therm_min=1	avail_min_gb=3.0
- 2026-12-16T18:25:13.909028+00:00	action=DONE	reason=exit	rc=1	elapsed_s=10.1
- 2026-12-16T18:26:11.339330+00:00	action=START	reason=start	pid=26185	label=p2_relin	estimate_s=5400.0	therm_min=1	avail_min_gb=3.0

deadline: 2026-12-17T10:26:11Z
