# STATUS  (2026-12-16T19:48:35Z)

supervisor: pid=39989 state=Ss
run_queue: [(40005, 'S'), (40006, 'S')]
guard: none
job: None state=idle progress=None/None last_progress_age=? pid=None log_age=32s
heartbeat_age: 31.3s

## Queue
started_at=2026-12-16T19:35:27.093286+00:00 k_hours=14.0
- e0_setup: done 6.4min rc=0 ok=True elapsed_min=6.4 attempt=1 mem_tier=0
- e1_mechanism: pending 
- e2_reliability: pending 
- e3_pareto: pending 
- e4_seeds: pending 
- e5_llamacpp: done skipped_outputs_exist
- e6_second_family: pending 
- e7_qwen4b: pending 
- e8_downstream: pending 
- e9_relin: pending 
- e10_dynamic: pending 
- paper_assets: pending 

## Host
thermal: nominal
avail_RAM: 3.5 GB
swap: total = 6144.00M  used = 4470.94M  free = 1673.06M  (encrypted)
disk: /dev/disk3s1s1   926Gi    12Gi   674Gi     2%    455k  4.3G    0%   /
power: AC

## Last 5 trips
- 2026-12-16T19:46:01.655506+00:00	action=SIGTERM	reason=swap_growth>2GB/5min_and_low_ram	pgid=38944	avail_gb=3.54	swap_delta_gb=5.24
- 2026-12-16T19:46:31.774179+00:00	action=SIGKILL	reason=swap_growth>2GB/5min_and_low_ram	pgid=38944
- 2026-12-16T19:46:33.205958+00:00	action=PG_EMPTY	reason=swap_growth>2GB/5min_and_low_ram	pgid=38944
- 2026-12-16T19:47:03.453828+00:00	action=START	reason=start	pid=39383	label=e1_mechanism	estimate_s=1800.0	therm_min=1	avail_min_gb=3.0
- 2026-12-16T19:48:03.816100+00:00	action=SIGTERM	reason=low_mem_or_critical	pgid=39383

deadline: 2026-12-17T09:48:18Z
