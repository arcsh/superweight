#!/usr/bin/env python3
"""Mac System Health Watchdog — terminal dashboard + run wrapper.

Never kills the workload. Alerts only. Ctrl+C forwards to child then saves report.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, TextIO

# Allow `python monitor.py` from watchdog/ or repo root
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from alerts import (  # noqa: E402
    SEVERITY,
    THRESH,
    Alert,
    AlertState,
    evaluate,
    filter_new_alerts,
)
from metrics import Collector, Snapshot, fmt_bytes, fmt_opt  # noqa: E402

DEFAULT_INTERVAL = 1.5
RUNS_DIR = _HERE / "runs"

CSV_FIELDS = [
    "ts",
    "elapsed_s",
    "cpu_pct",
    "cpu_per_core",
    "load_1m",
    "gpu_util_pct",
    "gpu_renderer_pct",
    "gpu_mem_in_use_bytes",
    "ram_used_bytes",
    "ram_total_bytes",
    "ram_available_bytes",
    "ram_pct",
    "swap_used_bytes",
    "swap_total_bytes",
    "mem_free_pct",
    "mem_pressure",
    "compressor_bytes",
    "thermal_pressure",
    "cpu_temp_c",
    "gpu_temp_c",
    "gpu_freq_mhz",
    "disk_free_pct",
    "disk_free_bytes",
    "disk_read_mb_s",
    "disk_write_mb_s",
    "on_ac",
    "battery_pct",
    "proc_pid",
    "proc_name",
    "proc_rss_bytes",
    "proc_cpu_pct",
    "proc_mem_pct",
    "proc_alive",
    "alert_level",
    "alert_codes",
    "unavailable",
]


@dataclass
class RunStats:
    started: float
    peak_ram_used: int = 0
    peak_swap_used: int = 0
    peak_proc_rss: int = 0
    peak_cpu: float = 0.0
    peak_gpu: float = 0.0
    max_mem_pressure: str = "normal"
    max_thermal: str = "nominal"
    samples: int = 0
    sum_cpu: float = 0.0
    sum_gpu: float = 0.0
    gpu_samples: int = 0
    events: list[dict[str, Any]] = field(default_factory=list)
    max_alert_level: str = "INFO"
    unavailable_union: dict[str, str] = field(default_factory=dict)

    _pressure_rank = {"normal": 0, "warning": 1, "critical": 2}
    _therm_rank = {"nominal": 0, "moderate": 1, "heavy": 2, "critical": 3}

    def update(self, snap: Snapshot, alerts: list[Alert], new_alerts: list[Alert]) -> None:
        self.samples += 1
        if snap.ram_used_bytes is not None:
            self.peak_ram_used = max(self.peak_ram_used, snap.ram_used_bytes)
        if snap.swap_used_bytes is not None:
            self.peak_swap_used = max(self.peak_swap_used, snap.swap_used_bytes)
        if snap.proc_rss_bytes is not None:
            self.peak_proc_rss = max(self.peak_proc_rss, snap.proc_rss_bytes)
        if snap.cpu_pct is not None:
            self.peak_cpu = max(self.peak_cpu, snap.cpu_pct)
            self.sum_cpu += snap.cpu_pct
        if snap.gpu_util_pct is not None:
            self.peak_gpu = max(self.peak_gpu, snap.gpu_util_pct)
            self.sum_gpu += snap.gpu_util_pct
            self.gpu_samples += 1
        if snap.mem_pressure:
            if self._pressure_rank.get(snap.mem_pressure, -1) >= self._pressure_rank.get(
                self.max_mem_pressure, -1
            ):
                self.max_mem_pressure = snap.mem_pressure
        if snap.thermal_pressure and not snap.thermal_pressure.startswith("unknown"):
            if self._therm_rank.get(snap.thermal_pressure, -1) >= self._therm_rank.get(
                self.max_thermal, -1
            ):
                self.max_thermal = snap.thermal_pressure
        for k, v in snap.unavailable.items():
            self.unavailable_union[k] = v
        for a in alerts:
            if SEVERITY.get(a.level, 0) > SEVERITY.get(self.max_alert_level, 0):
                self.max_alert_level = a.level
        for a in new_alerts:
            self.events.append(
                {
                    "ts": snap.ts,
                    "elapsed_s": round(snap.ts - self.started, 3),
                    "level": a.level,
                    "code": a.code,
                    "message": a.message,
                }
            )


def _bar(pct: Optional[float], width: int = 20) -> str:
    if pct is None:
        return "[" + ("?" * width) + "]"
    filled = int(round(max(0.0, min(100.0, pct)) / 100.0 * width))
    return "[" + ("#" * filled) + ("-" * (width - filled)) + "]"


def _core_spark(cores: Optional[list[float]]) -> str:
    if not cores:
        return "n/a"
    # 8-level block chars
    blocks = " ▂▃▄▅▆▇█"
    out = []
    for c in cores:
        idx = int(round(max(0.0, min(100.0, c)) / 100.0 * (len(blocks) - 1)))
        out.append(blocks[idx])
    return "".join(out)


def render_dashboard(
    snap: Snapshot,
    stats: RunStats,
    alerts: list[Alert],
    command: str,
    interval: float,
) -> str:
    elapsed = snap.ts - stats.started
    eh, rem = divmod(int(elapsed), 3600)
    em, es = divmod(rem, 60)
    runtime = f"{eh:02d}:{em:02d}:{es:02d}"

    lines = [
        "╔══ Mac System Health Watchdog ══════════════════════════════╗",
        f"║ elapsed {runtime}   interval {interval:.1f}s   samples {stats.samples:<6d}║",
        f"║ cmd: {_trunc(command, 54):<54}║",
        "╠══ System ══════════════════════════════════════════════════╣",
        f"║ CPU  {fmt_opt(snap.cpu_pct, '%', 0):>6} {_bar(snap.cpu_pct)}  "
        f"load {fmt_opt(snap.load_1m, digits=2)}║",
        f"║ cores {_core_spark(snap.cpu_per_core):<53}║",
        f"║ GPU  {fmt_opt(snap.gpu_util_pct, '%', 0):>6} {_bar(snap.gpu_util_pct)}  "
        f"ren {fmt_opt(snap.gpu_renderer_pct, '%', 0):>5}║",
        f"║ GPU mem in-use {fmt_bytes(snap.gpu_mem_in_use_bytes):>10}  "
        f"alloc {fmt_bytes(snap.gpu_mem_alloc_bytes):>10}   ║",
        f"║ GPU freq {fmt_opt(snap.gpu_freq_mhz, ' MHz') :<12} "
        f"temp CPU/GPU {fmt_opt(snap.cpu_temp_c, 'C')}/"
        f"{fmt_opt(snap.gpu_temp_c, 'C'):<10}║",
        "╠══ Memory ══════════════════════════════════════════════════╣",
        f"║ RAM  {fmt_bytes(snap.ram_used_bytes)} / {fmt_bytes(snap.ram_total_bytes)}  "
        f"({fmt_opt(snap.ram_pct, '%', 0)}) avail {fmt_bytes(snap.ram_available_bytes):<8}║",
        f"║ Swap {fmt_bytes(snap.swap_used_bytes)} / {fmt_bytes(snap.swap_total_bytes)}  "
        f"compressor {fmt_bytes(snap.compressor_bytes):<14}║",
        f"║ pressure {snap.mem_pressure or 'n/a':<10} free% {fmt_opt(snap.mem_free_pct, '%', 0):>5}  "
        f"thermal {snap.thermal_pressure or 'n/a':<12}║",
        "╠══ Disk / Power ════════════════════════════════════════════╣",
        f"║ disk free {fmt_opt(snap.disk_free_pct, '%', 1):>6} ({fmt_bytes(snap.disk_free_bytes)})  "
        f"R/W {fmt_opt(snap.disk_read_mb_s, digits=1)}/"
        f"{fmt_opt(snap.disk_write_mb_s, ' MB/s', 1):<10}║",
        f"║ power {'AC' if snap.on_ac else ('batt' if snap.on_ac is False else 'n/a'):<4}  "
        f"battery {fmt_opt(snap.battery_pct, '%', 0):>5}                              ║",
        "╠══ Workload ════════════════════════════════════════════════╣",
        f"║ pid {str(snap.proc_pid or '-'):<7} {_trunc(snap.proc_name or '-', 20):<20} "
        f"alive {str(snap.proc_alive):<5}           ║",
        f"║ RSS {fmt_bytes(snap.proc_rss_bytes):>10}  CPU {fmt_opt(snap.proc_cpu_pct, '%', 1):>6}  "
        f"MEM {fmt_opt(snap.proc_mem_pct, '%', 1):>6}           ║",
        f"║ peaks RAM {fmt_bytes(stats.peak_ram_used):>9}  swap {fmt_bytes(stats.peak_swap_used):>9}  "
        f"RSS {fmt_bytes(stats.peak_proc_rss):>9}║",
        "╠══ Alerts ══════════════════════════════════════════════════╣",
    ]
    if not alerts:
        lines.append(f"║ {'(none)':<58}║")
    else:
        for a in alerts[:6]:
            lines.append(f"║ {_trunc(a.line(), 58):<58}║")
        if len(alerts) > 6:
            lines.append(f"║ … +{len(alerts) - 6} more{'':<48}║")
    if snap.unavailable:
        lines.append("╠══ Unavailable (not zero) ══════════════════════════════════╣")
        shown = list(snap.unavailable.items())[:4]
        for k, v in shown:
            lines.append(f"║ {_trunc(f'{k}: {v}', 58):<58}║")
    lines.append("╚════════════════════════════════════════════════════════════╝")
    lines.append("Ctrl+C → stop monitor, forward signal to workload, save report")
    return "\n".join(lines)


def _trunc(s: str, n: int) -> str:
    return s if len(s) <= n else s[: n - 1] + "…"


def _new_run_dir(label: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in label)[:40] or "run"
    path = RUNS_DIR / f"{stamp}_{safe}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _open_csv(path: Path) -> tuple[TextIO, csv.DictWriter]:
    fh = path.open("w", newline="")
    w = csv.DictWriter(fh, fieldnames=CSV_FIELDS, extrasaction="ignore")
    w.writeheader()
    return fh, w


def _write_sample(
    writer: csv.DictWriter,
    fh: TextIO,
    snap: Snapshot,
    stats: RunStats,
    alerts: list[Alert],
) -> None:
    row = snap.to_row()
    row["elapsed_s"] = round(snap.ts - stats.started, 3)
    if alerts:
        top = max(alerts, key=lambda a: SEVERITY.get(a.level, 0))
        row["alert_level"] = top.level
        row["alert_codes"] = ",".join(a.code for a in alerts)
    else:
        row["alert_level"] = ""
        row["alert_codes"] = ""
    writer.writerow({k: row.get(k, "") for k in CSV_FIELDS})
    fh.flush()


def write_report(
    run_dir: Path,
    stats: RunStats,
    command: str,
    exit_code: Optional[int],
    mode: str,
    pid: Optional[int],
    host: dict[str, Any],
) -> Path:
    ended = time.time()
    runtime = ended - stats.started
    avg_cpu = stats.sum_cpu / stats.samples if stats.samples else None
    avg_gpu = stats.sum_gpu / stats.gpu_samples if stats.gpu_samples else None

    summary = {
        "command": command,
        "mode": mode,
        "pid": pid,
        "exit_code": exit_code,
        "started_utc": datetime.fromtimestamp(stats.started, tz=timezone.utc).isoformat(),
        "ended_utc": datetime.fromtimestamp(ended, tz=timezone.utc).isoformat(),
        "runtime_s": round(runtime, 3),
        "samples": stats.samples,
        "peak_ram_used_bytes": stats.peak_ram_used,
        "peak_swap_used_bytes": stats.peak_swap_used,
        "peak_proc_rss_bytes": stats.peak_proc_rss,
        "peak_cpu_pct": round(stats.peak_cpu, 2),
        "peak_gpu_util_pct": round(stats.peak_gpu, 2),
        "avg_cpu_pct": round(avg_cpu, 2) if avg_cpu is not None else None,
        "avg_gpu_util_pct": round(avg_gpu, 2) if avg_gpu is not None else None,
        "max_mem_pressure": stats.max_mem_pressure,
        "max_thermal_pressure": stats.max_thermal,
        "max_alert_level": stats.max_alert_level,
        "alert_event_count": len(stats.events),
        "unavailable_metrics": stats.unavailable_union,
        "thresholds": THRESH,
        "host": host,
        "files": {
            "metrics_csv": "metrics.csv",
            "events_jsonl": "events.jsonl",
            "report_json": "report.json",
            "report_md": "report.md",
        },
    }
    (run_dir / "report.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (run_dir / "events.jsonl").open("w") as ef:
        for ev in stats.events:
            ef.write(json.dumps(ev) + "\n")

    md = [
        "# Watchdog report",
        "",
        f"- **Command:** `{command}`",
        f"- **Mode:** {mode}",
        f"- **PID:** {pid}",
        f"- **Exit code:** {exit_code}",
        f"- **Runtime:** {runtime:.1f}s ({stats.samples} samples)",
        "",
        "## Peaks",
        "",
        f"| Metric | Value |",
        f"|--------|-------|",
        f"| Peak RAM used | {fmt_bytes(stats.peak_ram_used)} |",
        f"| Peak swap used | {fmt_bytes(stats.peak_swap_used)} |",
        f"| Peak workload RSS | {fmt_bytes(stats.peak_proc_rss)} |",
        f"| Peak CPU | {stats.peak_cpu:.1f}% |",
        f"| Avg CPU | {fmt_opt(avg_cpu, '%')} |",
        f"| Peak GPU util | {stats.peak_gpu:.1f}% |",
        f"| Avg GPU util | {fmt_opt(avg_gpu, '%')} |",
        f"| Max memory pressure | {stats.max_mem_pressure} |",
        f"| Max thermal pressure | {stats.max_thermal} |",
        f"| Max alert level | {stats.max_alert_level} |",
        "",
        "## Alerts",
        "",
    ]
    if not stats.events:
        md.append("_None._")
    else:
        md.append(f"{len(stats.events)} event(s). Highest: **{stats.max_alert_level}**.")
        md.append("")
        for ev in stats.events[:50]:
            md.append(
                f"- `t+{ev['elapsed_s']:.1f}s` **{ev['level']}** `{ev['code']}` — {ev['message']}"
            )
        if len(stats.events) > 50:
            md.append(f"- … {len(stats.events) - 50} more in `events.jsonl`")
    md.extend(
        [
            "",
            "## Unavailable metrics",
            "",
        ]
    )
    if stats.unavailable_union:
        for k, v in sorted(stats.unavailable_union.items()):
            md.append(f"- `{k}`: {v}")
    else:
        md.append("_None._")
    md.extend(
        [
            "",
            "## Compare runs",
            "",
            "Machine-readable summary: `report.json`. Time series: `metrics.csv`.",
            "Diff peak_* and avg_* fields across `watchdog/runs/*/report.json`.",
            "",
        ]
    )
    (run_dir / "report.md").write_text("\n".join(md))
    return run_dir / "report.json"


def host_info() -> dict[str, Any]:
    info: dict[str, Any] = {"platform": sys.platform}
    for key, cmd in (
        ("chip", ["sysctl", "-n", "machdep.cpu.brand_string"]),
        ("ncpu", ["sysctl", "-n", "hw.ncpu"]),
        ("memsize", ["sysctl", "-n", "hw.memsize"]),
        ("product", ["sw_vers", "-productVersion"]),
    ):
        try:
            info[key] = subprocess.check_output(cmd, text=True, timeout=3).strip()
        except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
            info[key] = None
    return info


class MonitorLoop:
    def __init__(
        self,
        interval: float,
        run_dir: Path,
        command_label: str,
        quiet: bool = False,
    ) -> None:
        self.interval = interval
        self.run_dir = run_dir
        self.command_label = command_label
        self.quiet = quiet
        self.collector = Collector()
        self.alert_state = AlertState()
        self.stats = RunStats(started=time.time())
        self._csv_fh, self._csv_w = _open_csv(run_dir / "metrics.csv")
        self._stop = False
        self._child: Optional[subprocess.Popen] = None
        self._attach_pid: Optional[int] = None
        self._forwarded = False

    def request_stop(self, signum: int = signal.SIGINT) -> None:
        self._stop = True
        if self._child and self._child.poll() is None and not self._forwarded:
            self._forwarded = True
            try:
                os.killpg(self._child.pid, signum)
            except ProcessLookupError:
                try:
                    self._child.send_signal(signum)
                except ProcessLookupError:
                    pass

    def run_command(self, argv: list[str]) -> int:
        self._attach_pid = None
        # New session so Ctrl+C process group kill is clean; we forward explicitly.
        try:
            self._child = subprocess.Popen(
                argv,
                start_new_session=True,
                cwd=os.getcwd(),
            )
        except FileNotFoundError as e:
            self._csv_fh.close()
            print(
                f"[watchdog] failed to start workload {argv!r}: {e}\n"
                "  Tip: use python3, or ensure .venv/bin is on PATH "
                "(./watchdog/run.sh does this automatically).",
                file=sys.stderr,
            )
            write_report(
                self.run_dir,
                self.stats,
                command=" ".join(argv),
                exit_code=127,
                mode="run",
                pid=None,
                host=host_info(),
            )
            return 127
        return self._loop(pid=self._child.pid, mode="run", command=" ".join(argv))

    def attach(self, pid: int) -> int:
        self._attach_pid = pid
        self._child = None
        name = f"pid={pid}"
        try:
            import psutil

            proc = psutil.Process(pid)
            name = " ".join(proc.cmdline()) or proc.name()
        except Exception:  # noqa: BLE001 — process may already be gone
            pass
        return self._loop(pid=pid, mode="attach", command=name)

    def _loop(self, pid: int, mode: str, command: str) -> int:
        exit_code: Optional[int] = None
        try:
            warn_dead = mode == "attach"
            while not self._stop:
                snap = self.collector.collect(pid=pid)
                swap_delta = self.collector.swap_delta_bytes(snap)
                alerts = evaluate(
                    snap,
                    self.alert_state,
                    swap_delta,
                    self.interval,
                    warn_if_dead=warn_dead,
                )
                new_alerts = filter_new_alerts(alerts, self.alert_state)
                self.stats.update(snap, alerts, new_alerts)
                _write_sample(self._csv_w, self._csv_fh, snap, self.stats, alerts)
                if not self.quiet:
                    sys.stdout.write("\033[H\033[J")
                    sys.stdout.write(
                        render_dashboard(snap, self.stats, alerts, command, self.interval)
                    )
                    sys.stdout.write("\n")
                    sys.stdout.flush()
                else:
                    for a in new_alerts:
                        print(a.line(), flush=True)

                if mode == "run":
                    assert self._child is not None
                    rc = self._child.poll()
                    if rc is not None:
                        exit_code = rc
                        snap = self.collector.collect(pid=pid)
                        swap_delta = self.collector.swap_delta_bytes(snap)
                        alerts = evaluate(
                            snap,
                            self.alert_state,
                            swap_delta,
                            self.interval,
                            warn_if_dead=False,
                        )
                        new_alerts = filter_new_alerts(alerts, self.alert_state)
                        self.stats.update(snap, alerts, new_alerts)
                        _write_sample(self._csv_w, self._csv_fh, snap, self.stats, alerts)
                        break
                else:
                    if snap.proc_alive is False:
                        exit_code = None
                        break

                time.sleep(self.interval)
        finally:
            if mode == "run" and self._child is not None and self._child.poll() is None:
                # Wait briefly for graceful exit after signal
                try:
                    exit_code = self._child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    # Do not escalate to SIGKILL — user decides. Leave process, stop monitor.
                    print(
                        "\n[watchdog] workload still running after signal; "
                        "monitor stopping without kill.",
                        file=sys.stderr,
                    )
                    exit_code = 130
            self._csv_fh.close()
            report = write_report(
                self.run_dir,
                self.stats,
                command=command,
                exit_code=exit_code,
                mode=mode,
                pid=pid,
                host=host_info(),
            )
            print(f"\n[watchdog] report → {report}", flush=True)
            print(f"[watchdog] metrics → {self.run_dir / 'metrics.csv'}", flush=True)
        return 130 if exit_code is None and self._stop else (exit_code if exit_code is not None else 0)


def self_check() -> int:
    """One runnable check: collectors + unavailable distinction + alert paths."""
    c = Collector()
    s1 = c.collect(pid=os.getpid())
    assert s1.ram_total_bytes and s1.ram_total_bytes > 0, "ram_total missing"
    assert s1.cpu_pct is not None, "cpu_pct missing"
    assert s1.thermal_pressure in (
        "nominal",
        "moderate",
        "heavy",
        "critical",
    ) or s1.thermal_pressure is None, s1.thermal_pressure
    # Temps / GPU freq must be unavailable, not fake zeros
    assert s1.cpu_temp_c is None and s1.gpu_temp_c is None
    assert s1.gpu_freq_mhz is None
    assert "cpu_temp_c" in s1.unavailable
    assert "gpu_freq_mhz" in s1.unavailable
    # Process self
    assert s1.proc_alive is True
    assert s1.proc_rss_bytes and s1.proc_rss_bytes > 0
    # Alerts on synthetic critical snap
    bad = Snapshot(
        ts=time.time(),
        mem_free_pct=3.0,
        mem_pressure="critical",
        thermal_pressure="critical",
        disk_free_pct=2.0,
        ram_available_bytes=100_000_000,
        ram_total_bytes=24_000_000_000,
        swap_used_bytes=6_000_000_000,
        swap_total_bytes=7_000_000_000,
        cpu_pct=99.0,
        proc_rss_bytes=20_000_000_000,
        proc_alive=True,
        proc_pid=1,
    )
    st = AlertState()
    st.high_cpu_streak = 10
    alerts = evaluate(bad, st, swap_delta=300 * 1024 * 1024, interval_s=1.5)
    levels = {a.level for a in alerts}
    assert "CRITICAL" in levels, alerts
    print("self-check OK")
    print(f"  chip thermal={s1.thermal_pressure} mem_pressure={s1.mem_pressure}")
    print(f"  cpu={s1.cpu_pct}% gpu={s1.gpu_util_pct} ram={fmt_bytes(s1.ram_used_bytes)}")
    print(f"  unavailable: {', '.join(sorted(s1.unavailable))}")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(
        description="Mac System Health Watchdog — monitor intensive workloads."
    )
    p.add_argument(
        "--interval",
        type=float,
        default=DEFAULT_INTERVAL,
        help=f"refresh seconds (default {DEFAULT_INTERVAL})",
    )
    p.add_argument("--quiet", action="store_true", help="alerts only, no dashboard")
    p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="report directory (default watchdog/runs/<timestamp>_…)",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    run_p = sub.add_parser("run", help="start workload under watchdog")
    run_p.add_argument("workload", nargs=argparse.REMAINDER, help="command after --")

    att = sub.add_parser("attach", help="monitor existing PID")
    att.add_argument("pid", type=int)

    sub.add_parser("self-check", help="verify collectors on this Mac")

    args = p.parse_args(argv)

    if args.cmd == "self-check":
        return self_check()

    if args.cmd == "run":
        workload = list(args.workload)
        if workload and workload[0] == "--":
            workload = workload[1:]
        if not workload:
            print("usage: monitor.py run -- <command>...", file=sys.stderr)
            return 2
        label = Path(workload[0]).name
        run_dir = args.out_dir or _new_run_dir(label)
        run_dir.mkdir(parents=True, exist_ok=True)
        mon = MonitorLoop(args.interval, run_dir, label, quiet=args.quiet)

        def _handle(sig: int, _frame: Any) -> None:
            mon.request_stop(sig)

        signal.signal(signal.SIGINT, _handle)
        signal.signal(signal.SIGTERM, _handle)
        return mon.run_command(workload)

    if args.cmd == "attach":
        run_dir = args.out_dir or _new_run_dir(f"pid{args.pid}")
        run_dir.mkdir(parents=True, exist_ok=True)
        mon = MonitorLoop(args.interval, run_dir, f"pid{args.pid}", quiet=args.quiet)

        def _handle_att(sig: int, _frame: Any) -> None:
            # Attach mode: never signal the foreign process
            mon._stop = True

        signal.signal(signal.SIGINT, _handle_att)
        signal.signal(signal.SIGTERM, _handle_att)
        return mon.attach(args.pid)

    return 2


if __name__ == "__main__":
    sys.exit(main())
