# STATUS  (2026-12-16T18:12:44Z)

supervisor: pid=23890 state=Ss
run_queue: [(23906, 'S'), (23907, 'S')]
guard: [(23908, 'S')]
job: p4_qwen4b state=paused_thermal progress=None/None last_progress_age=10s pid=23912 log_age=10s
heartbeat_age: 4.1s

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
thermal: serious
avail_RAM: 8.0 GB
swap: total = 6144.00M  used = 4958.31M  free = 1185.69M  (encrypted)
disk: /dev/disk3s1s1   926Gi    12Gi   682Gi     2%    455k  4.3G    0%   /
power: AC

## Last 5 trips
- 2026-12-16T18:02:25.508724+00:00	action=PG_EMPTY	reason=low_mem_or_critical	pgid=22966
- 2026-12-16T18:07:33.077174+00:00	action=START	reason=start	pid=23912	label=p4_qwen4b	estimate_s=9000.0	therm_min=1	avail_min_gb=3.0
- 2026-12-16T18:09:53.833576+00:00	action=SIGSTOP	reason=thermal_serious	level=2	cool_s=300.0	pauses_1h=1
- 2026-12-16T18:10:24.148620+00:00	action=SIGCONT	reason=thermal_serious_resume	level=1	cool_s=30.3
- 2026-12-16T18:12:34.926988+00:00	action=SIGSTOP	reason=thermal_serious	level=2	cool_s=300.0	pauses_1h=2

deadline: 2026-12-17T10:07:32Z
