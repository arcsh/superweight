# STATUS  (2026-12-16T18:17:49Z)

supervisor: pid=23890 state=Ss
run_queue: [(23906, 'S'), (23907, 'S')]
guard: [(24695, 'S')]
job: p4_qwen4b state=running progress=None/None last_progress_age=191s pid=24699 log_age=191s
heartbeat_age: 0.4s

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
thermal: nominal
avail_RAM: 4.4 GB
swap: total = 10240.00M  used = 8884.19M  free = 1355.81M  (encrypted)
disk: /dev/disk3s1s1   926Gi    12Gi   678Gi     2%    455k  4.3G    0%   /
power: AC

## Last 5 trips
- 2026-12-16T18:13:15.349530+00:00	action=SIGCONT	reason=thermal_serious_resume	level=1	cool_s=40.4
- 2026-12-16T18:14:05.717317+00:00	action=SIGTERM	reason=swap_growth>2GB/5min	pgid=23912
- 2026-12-16T18:14:35.799542+00:00	action=SIGKILL	reason=swap_growth>2GB/5min	pgid=23912
- 2026-12-16T18:14:37.271623+00:00	action=PG_EMPTY	reason=swap_growth>2GB/5min	pgid=23912
- 2026-12-16T18:14:37.434152+00:00	action=START	reason=start	pid=24699	label=p4_qwen4b	estimate_s=9000.0	therm_min=1	avail_min_gb=3.0

deadline: 2026-12-17T10:07:32Z
