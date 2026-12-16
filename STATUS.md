# STATUS  (2026-12-16T17:25:11Z)

supervisor: pid=12451 state=Ss
run_queue: [(12467, 'S'), (12468, 'S')]
guard: [(16765, 'S')]
job: p0b_eval state=paused_thermal progress=None/None last_progress_age=45s pid=16769 log_age=45s
heartbeat_age: 2.0s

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
thermal: serious
avail_RAM: 10.0 GB
swap: total = 5120.00M  used = 3926.06M  free = 1193.94M  (encrypted)
disk: /dev/disk3s1s1   926Gi    12Gi   691Gi     2%    455k  4.3G    0%   /
power: AC

## Last 5 trips
- 2026-12-16T17:20:37.001442+00:00	action=SIGSTOP	reason=thermal_serious	level=2	cool_s=300.0	pauses_1h=1
- 2026-12-16T17:21:47.736259+00:00	action=SIGCONT	reason=thermal_serious_resume	level=1	cool_s=70.7
- 2026-12-16T17:23:18.289580+00:00	action=DONE	reason=exit	rc=1	elapsed_s=282.3
- 2026-12-16T17:23:18.407746+00:00	action=START	reason=start	pid=16769	label=p0b_eval	estimate_s=5400.0	therm_min=1	avail_min_gb=3.0
- 2026-12-16T17:24:28.706562+00:00	action=SIGSTOP	reason=thermal_serious	level=2	cool_s=300.0	pauses_1h=1

deadline: 2026-12-17T08:50:56Z
