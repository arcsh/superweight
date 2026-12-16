# STATUS  (2026-12-16T17:44:32Z)

supervisor: pid=12451 state=Ss
run_queue: [(12467, 'S'), (12468, 'S')]
guard: [(18068, 'S')]
job: p4_qwen4b state=running progress=None/None last_progress_age=57s pid=18072 log_age=57s
heartbeat_age: 0.4s

## Queue
started_at=2026-12-16T16:50:56.413179+00:00 k_hours=16.0
- p1_sweep: done skipped_outputs_exist
- p1_analyze: done skipped_outputs_exist
- p1_pack_eval: done 14.1min rc=0 ok=True elapsed_min=14.1 attempt=1
- p0b_dynamic: failed 2.2min rc=127 ok=False elapsed_min=2.2 attempt=2
- p0b_llamacpp: done 7.2min rc=0 ok=True elapsed_min=7.2 attempt=1
- p0b_eval: done 5.2min rc=0 ok=True elapsed_min=5.2 attempt=2
- p4_qwen4b: running 
- p4_llama3b: pending 
- p5_downstream: pending 
- p2_relin: pending 
- p6_sw: pending 
- paper_assets: pending 

## Host
thermal: nominal
avail_RAM: 8.6 GB
swap: total = 5120.00M  used = 3750.06M  free = 1369.94M  (encrypted)
disk: /dev/disk3s1s1   926Gi    12Gi   685Gi     2%    455k  4.3G    0%   /
power: AC

## Last 5 trips
- 2026-12-16T17:25:19.204188+00:00	action=SIGCONT	reason=thermal_serious_resume	level=1	cool_s=50.5
- 2026-12-16T17:26:59.707955+00:00	action=SIGSTOP	reason=thermal_serious	level=2	cool_s=300.0	pauses_1h=2
- 2026-12-16T17:27:50.183271+00:00	action=SIGCONT	reason=thermal_serious_resume	level=1	cool_s=50.5
- 2026-12-16T17:28:30.435643+00:00	action=DONE	reason=exit	rc=0	elapsed_s=312.0
- 2026-12-16T17:30:02.527025+00:00	action=START	reason=start	pid=18072	label=p4_qwen4b	estimate_s=9000.0	therm_min=1	avail_min_gb=3.0

deadline: 2026-12-17T08:50:56Z
