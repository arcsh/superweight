# Mac System Health Watchdog

Monitor an intensive workload on Apple Silicon. Live terminal dashboard, WARNING/DANGER/CRITICAL alerts, timestamped CSV + JSON reports. **Never kills your process** — alerts only.

Verified on this machine: **Apple M5 Pro**, 15 CPU / 16 GPU cores, 24 GB unified memory, macOS 26.3.

## Quick start

```bash
# From repo root (uses .venv python if present)
./watchdog/run.sh --self-check

# Wrap any experiment
./watchdog/run.sh python3 scripts/phase1_superweight.py

# Or attach to an already-running PID
./watchdog/run.sh --attach 12345

# Smoke test with synthetic load
./watchdog/run.sh python3 watchdog/synthetic_load.py --seconds 8 --mb 128
```

`./watchdog/run.sh` prefers `.venv/bin/python` and prepends `.venv/bin` to `PATH`, so bare `python` also works when the venv exists.

Options before the command: `--interval 1.5`, `--quiet`, `--out-dir DIR`.

Reports land in `watchdog/runs/<timestamp>_<label>/`:

| File | Contents |
|------|----------|
| `metrics.csv` | Per-sample time series |
| `events.jsonl` | Alert events |
| `report.json` | Peaks, averages, exit code (compare across runs) |
| `report.md` | Short human summary |

Exit code of `./watchdog/run.sh` = workload exit code (130 if interrupted after forward).

## What is monitored

| Metric | Source | Notes |
|--------|--------|-------|
| CPU % + per-core | `psutil` (fallback `iostat`) | |
| Load averages | `os.getloadavg` | |
| GPU device/renderer/tiler % | `ioreg` `IOAccelerator` PerformanceStatistics | Public IOKit |
| GPU memory in-use / alloc | same | |
| GPU frequency | — | **Unavailable** without `sudo powermetrics` |
| RAM / swap / compressor | `psutil` + `vm_stat` | |
| Memory free % | `memory_pressure` | |
| Memory pressure level | Darwin `notify` `com.apple.system.memorypressurelevel` | normal / warning / critical |
| Thermal pressure | Darwin `notify` `com.apple.system.thermalpressurelevel` | nominal / moderate / heavy / critical |
| CPU/GPU temperature | — | **Unavailable** without `sudo powermetrics` |
| Disk free + I/O rates | `df` / `psutil` on `/System/Volumes/Data` | |
| Power / battery | `psutil` / `pmset -g batt` | |
| Workload RSS / CPU / %MEM | `psutil` / `ps` | |

Unavailable sensors are labeled `n/a` and listed under **Unavailable** — never shown as `0`.

Optional richer sensors (temps, GPU Hz, package power): run with passwordless sudo for `powermetrics` if you extend collectors yourself. This tool does **not** require sudo or paid software.

## Alerts (defaults)

Never auto-terminates. You decide.

**WARNING**
- Memory free % ≤ 20, or notify pressure `warning`
- Swap grows ≥ 200 MB in one sample interval
- CPU ≥ 90% for 5 consecutive samples (same for GPU ≥ 95%)
- Workload RSS ≥ 50% of system RAM
- Workload process disappeared while attaching

**DANGER**
- Memory free % ≤ 10 or notify pressure escalating
- Thermal pressure `moderate` or `heavy`
- Disk free % ≤ 10
- Swap ≥ 75% used
- Workload RSS ≥ 70% of system RAM

**CRITICAL**
- Memory free % ≤ 5, notify `critical`, or available RAM < 1 GB
- Thermal pressure `critical` (trapping/sleeping mapped here)
- Disk free % ≤ 5

Threshold constants live in `alerts.py` (`THRESH`).

## Ctrl+C behavior

- **run mode:** forwards SIGINT to the workload process group, waits up to 10s, writes report, exits. Does **not** SIGKILL.
- **attach mode:** stops the monitor only; leaves the foreign PID alone.

## Dependencies

- Python 3.9+
- `psutil` (already in repo `requirements.txt`)
- Stock macOS tools: `vm_stat`, `memory_pressure`, `ioreg`, `pmset`, `sysctl`, `df`

No Homebrew packages required.

## Compare experiments

```bash
python3 - <<'PY'
import json, pathlib
rows=[]
for p in sorted(pathlib.Path("watchdog/runs").glob("*/report.json")):
    d=json.loads(p.read_text())
    rows.append((d["runtime_s"], d["peak_proc_rss_bytes"], d["peak_ram_used_bytes"],
                 d["max_thermal_pressure"], d["exit_code"], d["command"]))
for r in rows:
    print(r)
PY
```

## Layout

```
watchdog/
  run.sh              # wrapper CLI
  monitor.py          # dashboard + loop + reports
  metrics.py          # collectors
  alerts.py           # thresholds
  synthetic_load.py   # smoke-test workload
  runs/               # timestamped outputs (gitignored)
  README.md
```

## Limitations

- Apple hides die temperatures and GPU clocks behind root `powermetrics`.
- `ioreg` GPU utilization is driver-reported; treat as approximate.
- Unified memory means GPU “in use” overlaps with process RSS — do not sum them as separate pools.
- Monitoring overhead is intentionally low (one Python process, ~1.5s sample); still avoid nesting watchdogs.
