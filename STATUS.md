# STATUS  (2026-12-16T17:07:33Z)

supervisor: pid=12451 state=Ss
run_queue: [(12467, 'S'), (12468, 'S')]
guard: [(14188, 'S')]
job: p0b_dynamic state=running progress=None/None last_progress_age=59s pid=14192 log_age=59s
heartbeat_age: 4.6s

## Queue
started_at=2026-12-16T16:50:56.413179+00:00 k_hours=16.0
- p1_sweep: done skipped_outputs_exist
- p1_analyze: done skipped_outputs_exist
- p1_pack_eval: done 14.1min rc=0 ok=True elapsed_min=14.1 attempt=1
- p0b_dynamic: running 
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
avail_RAM: 3.9 GB
swap: total = 9216.00M  used = 8470.75M  free = 745.25M  (encrypted)
disk: /dev/disk3s1s1   926Gi    12Gi   697Gi     2%    455k  4.3G    0%   /
power: AC

## Last 5 trips
- 2026-12-16T16:50:56.448253+00:00	action=START	reason=start	pid=12473	label=p1_pack_eval	estimate_s=7200.0	therm_min=1	avail_min_gb=3.0
- 2026-12-16T17:02:31.039996+00:00	action=SIGSTOP	reason=thermal_serious	level=2	cool_s=300.0	pauses_1h=1
- 2026-12-16T17:03:11.454369+00:00	action=SIGCONT	reason=thermal_serious_resume	level=1	cool_s=40.4
- 2026-12-16T17:05:02.155853+00:00	action=DONE	reason=exit	rc=0	elapsed_s=845.7
- 2026-12-16T17:06:32.429019+00:00	action=START	reason=start	pid=14192	label=p0b_dynamic	estimate_s=3600.0	therm_min=1	avail_min_gb=3.0

deadline: 2026-12-17T08:50:56Z
