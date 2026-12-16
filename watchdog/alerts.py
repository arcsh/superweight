"""Alert thresholds for Mac system health watchdog.

Never terminates workloads — only emits WARNING / DANGER / CRITICAL.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from metrics import Snapshot, fmt_bytes

# Rank for max-severity tracking
SEVERITY = {"INFO": 0, "WARNING": 1, "DANGER": 2, "CRITICAL": 3}

# Defaults (documented in README)
THRESH = {
    # WARNING
    "mem_free_pct_warn": 20.0,
    "swap_growth_mb_warn": 200.0,  # per sample interval
    "cpu_sustained_pct": 90.0,
    "cpu_sustained_samples": 5,
    "proc_rss_ram_pct_warn": 50.0,
    "gpu_sustained_pct": 95.0,
    # DANGER
    "mem_free_pct_danger": 10.0,
    "disk_free_pct_danger": 10.0,
    "swap_used_pct_danger": 75.0,
    "proc_rss_ram_pct_danger": 70.0,
    # CRITICAL
    "mem_free_pct_critical": 5.0,
    "disk_free_pct_critical": 5.0,
    "ram_available_gb_critical": 1.0,
}


@dataclass
class Alert:
    level: str  # WARNING | DANGER | CRITICAL
    code: str
    message: str

    def line(self) -> str:
        return f"[{self.level}] {self.code}: {self.message}"


@dataclass
class AlertState:
    high_cpu_streak: int = 0
    high_gpu_streak: int = 0
    last_levels: dict[str, str] = field(default_factory=dict)


def evaluate(
    snap: Snapshot,
    state: AlertState,
    swap_delta: Optional[int],
    interval_s: float,
    *,
    warn_if_dead: bool = False,
) -> list[Alert]:
    """Return active alerts for this sample (for dashboard). Empty if healthy."""
    out: list[Alert] = []
    ram = snap.ram_total_bytes or 0

    free = snap.mem_free_pct
    pressure = snap.mem_pressure
    if pressure == "critical" or (free is not None and free <= THRESH["mem_free_pct_critical"]):
        out.append(
            Alert(
                "CRITICAL",
                "mem_pressure",
                f"Memory pressure critical (free={_pct(free)}, notify={pressure or 'n/a'}). "
                "OOM risk — pause allocations or stop workload.",
            )
        )
    elif pressure == "warning" or (free is not None and free <= THRESH["mem_free_pct_danger"]):
        out.append(
            Alert(
                "DANGER",
                "mem_pressure",
                f"Memory pressure elevated (free={_pct(free)}, notify={pressure or 'n/a'}).",
            )
        )
    elif free is not None and free <= THRESH["mem_free_pct_warn"]:
        out.append(
            Alert(
                "WARNING",
                "mem_pressure",
                f"Memory free percentage declining ({free:.0f}%).",
            )
        )

    avail = snap.ram_available_bytes
    if avail is not None and avail < THRESH["ram_available_gb_critical"] * (1024**3):
        out.append(
            Alert(
                "CRITICAL",
                "ram_available",
                f"Only {fmt_bytes(avail)} RAM available — imminent OOM risk.",
            )
        )

    if swap_delta is not None and swap_delta > THRESH["swap_growth_mb_warn"] * (1024**2):
        rate = swap_delta / max(interval_s, 1e-6) / (1024**2)
        out.append(
            Alert(
                "WARNING",
                "swap_growth",
                f"Swap grew {fmt_bytes(swap_delta)} in {interval_s:.1f}s (~{rate:.0f} MB/s).",
            )
        )
    if snap.swap_total_bytes and snap.swap_used_bytes is not None and snap.swap_total_bytes > 0:
        pct = 100.0 * snap.swap_used_bytes / snap.swap_total_bytes
        if pct >= THRESH["swap_used_pct_danger"]:
            out.append(
                Alert(
                    "DANGER",
                    "swap_used",
                    f"Swap {pct:.0f}% used ({fmt_bytes(snap.swap_used_bytes)} / "
                    f"{fmt_bytes(snap.swap_total_bytes)}).",
                )
            )

    therm = snap.thermal_pressure
    if therm == "critical":
        out.append(
            Alert(
                "CRITICAL",
                "thermal",
                f"Thermal pressure {therm}. Expect throttling / instability. Cool down or pause.",
            )
        )
    elif therm == "heavy":
        out.append(
            Alert(
                "DANGER",
                "thermal",
                f"Thermal pressure {therm}. Sustained load will throttle.",
            )
        )
    elif therm == "moderate":
        out.append(
            Alert(
                "DANGER",
                "thermal",
                "Thermal pressure moderate. Watch for throttling.",
            )
        )

    dfree = snap.disk_free_pct
    if dfree is not None and dfree <= THRESH["disk_free_pct_critical"]:
        out.append(
            Alert(
                "CRITICAL",
                "disk",
                f"Disk nearly full ({dfree:.1f}% free, {fmt_bytes(snap.disk_free_bytes)}).",
            )
        )
    elif dfree is not None and dfree <= THRESH["disk_free_pct_danger"]:
        out.append(
            Alert(
                "DANGER",
                "disk",
                f"Disk free space low ({dfree:.1f}% free).",
            )
        )

    if snap.cpu_pct is not None and snap.cpu_pct >= THRESH["cpu_sustained_pct"]:
        state.high_cpu_streak += 1
    else:
        state.high_cpu_streak = 0
    if state.high_cpu_streak >= THRESH["cpu_sustained_samples"]:
        out.append(
            Alert(
                "WARNING",
                "cpu_sustained",
                f"CPU ≥{THRESH['cpu_sustained_pct']:.0f}% for "
                f"{state.high_cpu_streak} samples ({snap.cpu_pct:.0f}% now).",
            )
        )

    if snap.gpu_util_pct is not None and snap.gpu_util_pct >= THRESH["gpu_sustained_pct"]:
        state.high_gpu_streak += 1
    else:
        state.high_gpu_streak = 0
    if state.high_gpu_streak >= THRESH["cpu_sustained_samples"]:
        out.append(
            Alert(
                "WARNING",
                "gpu_sustained",
                f"GPU util ≥{THRESH['gpu_sustained_pct']:.0f}% for "
                f"{state.high_gpu_streak} samples ({snap.gpu_util_pct:.0f}% now).",
            )
        )

    if snap.proc_rss_bytes is not None and ram > 0:
        share = 100.0 * snap.proc_rss_bytes / ram
        if share >= THRESH["proc_rss_ram_pct_danger"]:
            out.append(
                Alert(
                    "DANGER",
                    "proc_rss",
                    f"Workload RSS {fmt_bytes(snap.proc_rss_bytes)} is {share:.0f}% of system RAM.",
                )
            )
        elif share >= THRESH["proc_rss_ram_pct_warn"]:
            out.append(
                Alert(
                    "WARNING",
                    "proc_rss",
                    f"Workload RSS {fmt_bytes(snap.proc_rss_bytes)} is {share:.0f}% of system RAM.",
                )
            )

    if warn_if_dead and snap.proc_pid is not None and snap.proc_alive is False:
        out.append(
            Alert(
                "WARNING",
                "proc_exit",
                f"Workload PID {snap.proc_pid} no longer running "
                f"(status={snap.proc_status or 'unknown'}).",
            )
        )

    return _dedupe_highest(out)


def filter_new_alerts(alerts: list[Alert], state: AlertState) -> list[Alert]:
    """Keep alerts that are newly active or changed level (for events/quiet log)."""
    prev = dict(state.last_levels)
    newish = [a for a in alerts if prev.get(a.code) != a.level]
    state.last_levels = {a.code: a.level for a in alerts}
    return newish


def _pct(v: Optional[float]) -> str:
    return f"{v:.0f}%" if v is not None else "n/a"


def _dedupe_highest(alerts: list[Alert]) -> list[Alert]:
    best: dict[str, Alert] = {}
    for a in alerts:
        cur = best.get(a.code)
        if cur is None or SEVERITY[a.level] > SEVERITY[cur.level]:
            best[a.code] = a
    order = {"CRITICAL": 0, "DANGER": 1, "WARNING": 2}
    return sorted(best.values(), key=lambda a: (order.get(a.level, 9), a.code))
