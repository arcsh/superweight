# STATUS  (2026-12-16T17:20:04Z)

supervisor: pid=12451 state=Ss
run_queue: [(12467, 'S'), (12468, 'S')]
guard: [(15798, 'S')]
job: p0b_eval state=running progress=None/None last_progress_age=7s pid=15802 log_age=7s
heartbeat_age: 3.1s

## Queue
started_at=2026-12-16T16:50:56.413179+00:00 k_hours=16.0
- p1_sweep: done skipped_outputs_exist
- p1_analyze: done skipped_outputs_exist
- p1_pack_eval: done 14.1min rc=0 ok=True elapsed_min=14.1 attempt=1
- p0b_dynamic: failed 2.2min rc=127 ok=False elapsed_min=2.2 attempt=2
- p0b_llamacpp: done 7.2min rc=0 ok=True elapsed_min=7.2 attempt=1
- p0b_eval: running 
- p4_qwen4b: pending 
- p4_llama3b: pending 
- p5_downstream: pending 
- p2_relin: pending 
- p6_sw: pending 
- paper_assets: pending 

## Host
thermal: nominal
avail_RAM: 10.6 GB
swap: total = 5120.00M  used = 4094.06M  free = 1025.94M  (encrypted)
disk: /dev/disk3s1s1   926Gi    12Gi   691Gi     2%    455k  4.3G    0%   /
power: AC

## Last 5 trips
- 2026-12-16T17:10:16.950640+00:00	action=SIGKILL	reason=swap_growth>2GB/5min	pgid=14443
- 2026-12-16T17:10:18.422456+00:00	action=PG_EMPTY	reason=swap_growth>2GB/5min	pgid=14443
- 2026-12-16T17:10:21.282230+00:00	action=START	reason=start	pid=14711	label=p0b_llamacpp	estimate_s=3600.0	therm_min=1	avail_min_gb=3.0
- 2026-12-16T17:17:35.749045+00:00	action=DONE	reason=exit	rc=0	elapsed_s=434.5
- 2026-12-16T17:18:36.001487+00:00	action=START	reason=start	pid=15802	label=p0b_eval	estimate_s=5400.0	therm_min=1	avail_min_gb=3.0

deadline: 2026-12-17T08:50:56Z
