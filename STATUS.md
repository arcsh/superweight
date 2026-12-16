# STATUS  (2026-12-16T18:22:55Z)

supervisor: pid=23890 state=Ss
run_queue: [(23906, 'S'), (23907, 'S')]
guard: none
job: p4_qwen4b state=done progress=None/None last_progress_age=13s pid=24699 log_age=13s
heartbeat_age: 5.3s

## Queue
started_at=2026-12-16T16:50:56.413179+00:00 k_hours=16.0
- p1_sweep: done skipped_outputs_exist
- p1_analyze: done skipped_outputs_exist
- p1_pack_eval: done skipped_outputs_exist
- p0b_dynamic: SKIPPED 
- p0b_llamacpp: done skipped_outputs_exist
- p0b_eval: done skipped_outputs_exist
- p4_qwen4b: done 8.2min rc=0 ok=True elapsed_min=8.2 attempt=2
- p4_llama3b: pending 
- p5_downstream: pending 
- p2_relin: pending 
- p6_sw: pending 
- paper_assets: pending 

## Host
thermal: nominal
avail_RAM: 11.5 GB
swap: total = 8192.00M  used = 6587.88M  free = 1604.12M  (encrypted)
disk: /dev/disk3s1s1   926Gi    12Gi   675Gi     2%    455k  4.3G    0%   /
power: AC

## Last 5 trips
- 2026-12-16T18:14:05.717317+00:00	action=SIGTERM	reason=swap_growth>2GB/5min	pgid=23912
- 2026-12-16T18:14:35.799542+00:00	action=SIGKILL	reason=swap_growth>2GB/5min	pgid=23912
- 2026-12-16T18:14:37.271623+00:00	action=PG_EMPTY	reason=swap_growth>2GB/5min	pgid=23912
- 2026-12-16T18:14:37.434152+00:00	action=START	reason=start	pid=24699	label=p4_qwen4b	estimate_s=9000.0	therm_min=1	avail_min_gb=3.0
- 2026-12-16T18:22:50.650058+00:00	action=DONE	reason=exit	rc=0	elapsed_s=493.2

deadline: 2026-12-17T10:07:32Z
