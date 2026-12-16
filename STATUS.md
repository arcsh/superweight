# STATUS  (2026-12-16T18:02:12Z)

supervisor: pid=22617 state=Ss
run_queue: [(22633, 'S'), (22634, 'S')]
guard: [(22962, 'S')]
job: p4_qwen4b state=running progress=None/None last_progress_age=20s pid=22966 log_age=20s
heartbeat_age: 3.8s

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
avail_RAM: 12.8 GB
swap: total = 6144.00M  used = 5164.25M  free = 979.75M  (encrypted)
disk: /dev/disk3s1s1   926Gi    12Gi   682Gi     2%    455k  4.3G    0%   /
power: AC

## Last 5 trips
- 2026-12-16T18:00:42.088724+00:00	action=SIGTERM	reason=swap_growth>2GB/5min	pgid=22639
- 2026-12-16T18:01:12.178614+00:00	action=SIGKILL	reason=swap_growth>2GB/5min	pgid=22639
- 2026-12-16T18:01:13.628971+00:00	action=PG_EMPTY	reason=swap_growth>2GB/5min	pgid=22639
- 2026-12-16T18:01:13.781333+00:00	action=START	reason=start	pid=22966	label=p4_qwen4b	estimate_s=9000.0	therm_min=1	avail_min_gb=3.0
- 2026-12-16T18:01:53.959649+00:00	action=SIGTERM	reason=low_mem_or_critical	pgid=22966

deadline: 2026-12-17T09:59:01Z
