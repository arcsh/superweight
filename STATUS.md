# STATUS  (2026-12-16T17:02:11Z)

supervisor: pid=12451 state=Ss
run_queue: [(12467, 'S'), (12468, 'S')]
guard: [(12469, 'S')]
job: p1_pack_eval state=running progress=None/None last_progress_age=9s pid=12473 log_age=9s
heartbeat_age: 0.5s

## Queue
started_at=2026-12-16T16:50:56.413179+00:00 k_hours=16.0
- p1_sweep: done skipped_outputs_exist
- p1_analyze: done skipped_outputs_exist
- p1_pack_eval: running 
- p0b_dynamic: pending 
- p0b_llamacpp: pending 
- p0b_eval: pending 
- p4_qwen4b: pending 
- p4_llama3b: pending 
- p5_downstream: pending 
- p2_relin: pending 
- p6_sw: pending 
- paper_assets: pending 

## Host
thermal: nominal
avail_RAM: 8.6 GB
swap: total = 5120.00M  used = 3597.69M  free = 1522.31M  (encrypted)
disk: /dev/disk3s1s1   926Gi    12Gi   701Gi     2%    455k  4.3G    0%   /
power: AC

## Last 5 trips
- 2026-12-16T16:49:55.111857+00:00	action=START	reason=start	pid=12024	label=smoke_pack	estimate_s=60.0	therm_min=1	avail_min_gb=3.0
- 2026-12-16T16:50:05.202890+00:00	action=DONE	reason=exit	rc=0	elapsed_s=10.1
- 2026-12-16T16:50:15.303211+00:00	action=START	reason=start	pid=12084	label=smoke_p0b_eval2	estimate_s=300.0	therm_min=1	avail_min_gb=3.0
- 2026-12-16T16:50:25.396495+00:00	action=DONE	reason=exit	rc=0	elapsed_s=10.1
- 2026-12-16T16:50:56.448253+00:00	action=START	reason=start	pid=12473	label=p1_pack_eval	estimate_s=7200.0	therm_min=1	avail_min_gb=3.0

deadline: 2026-12-17T08:50:56Z
