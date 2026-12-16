# STATUS  (2026-12-16T16:31:03Z)

supervisor: pid=6833 state=Ss
run_queue: [(6849, 'S'), (6850, 'S')]
guard: [(6851, 'S')]
job: p1_sweep state=running progress=1869/1960 last_progress_age=3s pid=6855
heartbeat_age: 3.3s

## Queue
started_at=2026-12-16T16:15:30.402912+00:00 k_hours=16.0
- p1_sweep: running 
- p1_analyze: pending 
- p1_pack: pending 
- p1_eval: pending 
- p0b_dynamic: pending 
- p0b_ptq: pending 
- p0b_llamacpp: pending 
- p0b_eval: pending 
- p4_scale: pending 
- p2_relin: pending 
- p5_downstream: pending 
- p6_superweight: pending 

## Host
thermal: fair
avail_RAM: 6.9 GB
swap: total = 5120.00M  used = 3757.69M  free = 1362.31M  (encrypted)
disk: /dev/disk3s1s1   926Gi    12Gi   708Gi     2%    455k  4.3G    0%   /
power: AC

## Last 5 trips
- 2026-12-16T16:19:21.876105+00:00	action=SIGCONT	reason=thermal_serious_resume	level=1	cool_s=40.4
- 2026-12-16T16:23:13.280941+00:00	action=SIGSTOP	reason=thermal_serious	level=2	cool_s=300.0	pauses_1h=2
- 2026-12-16T16:23:53.705789+00:00	action=SIGCONT	reason=thermal_serious_resume	level=1	cool_s=40.4
- 2026-12-16T16:27:55.376978+00:00	action=SIGSTOP	reason=thermal_serious	level=2	cool_s=300.0	pauses_1h=3
- 2026-12-16T16:28:25.791485+00:00	action=SIGCONT	reason=thermal_serious_resume	level=1	cool_s=30.4

deadline: 2026-12-17T08:15:30Z
