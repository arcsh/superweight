"""Collect Mac system health metrics via native interfaces.

Unavailable sensors return None (never coerced to 0).
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import plistlib
import re
import subprocess
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None  # type: ignore


# Apple OSThermalPressureLevel
_THERMAL = {
    0: "nominal",
    1: "moderate",
    2: "heavy",
    3: "critical",  # trapping
    4: "critical",  # sleeping
}

# com.apple.system.memorypressurelevel (observed): 0 normal, 1 warn, 2+ critical
_MEM_PRESSURE = {
    0: "normal",
    1: "warning",
    2: "critical",
    3: "critical",
    4: "critical",
}

_PAGE_RE = re.compile(r"^Pages\s+([^:]+):\s+(\d+)", re.M)
_SWAP_RE = re.compile(
    r"total\s*=\s*([\d.]+)([KMGT]?)(?:iB|B)?\s+"
    r"used\s*=\s*([\d.]+)([KMGT]?)(?:iB|B)?\s+"
    r"free\s*=\s*([\d.]+)([KMGT]?)",
    re.I,
)
_BATT_PCT_RE = re.compile(r"(\d+)%")
_FREE_PCT_RE = re.compile(r"System-wide memory free percentage:\s*(\d+)%")


def _run(cmd: list[str], timeout: float = 5.0) -> tuple[int, str, str]:
    try:
        p = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return p.returncode, p.stdout or "", p.stderr or ""
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as e:
        return 1, "", str(e)


def _unit_to_bytes(val: float, unit: str) -> int:
    mult = {"": 1, "K": 1024, "M": 1024**2, "G": 1024**3, "T": 1024**4}
    return int(val * mult.get(unit.upper(), 1))


class _NotifyReader:
    """Read Darwin notify states without sudo."""

    def __init__(self) -> None:
        self._ok = False
        self._lib: Any = None
        self._tokens: dict[str, int] = {}
        libname = ctypes.util.find_library("c")
        if not libname:
            return
        try:
            lib = ctypes.CDLL(libname, use_errno=True)
            lib.notify_register_check.argtypes = [
                ctypes.c_char_p,
                ctypes.POINTER(ctypes.c_int),
            ]
            lib.notify_register_check.restype = ctypes.c_uint32
            lib.notify_get_state.argtypes = [
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_uint64),
            ]
            lib.notify_get_state.restype = ctypes.c_uint32
            self._lib = lib
            for name in (
                "com.apple.system.thermalpressurelevel",
                "com.apple.system.memorypressurelevel",
            ):
                tok = ctypes.c_int()
                if lib.notify_register_check(name.encode(), ctypes.byref(tok)) == 0:
                    self._tokens[name] = tok.value
            self._ok = bool(self._tokens)
        except OSError:
            self._ok = False

    def get(self, name: str) -> Optional[int]:
        if not self._ok or name not in self._tokens:
            return None
        state = ctypes.c_uint64()
        if self._lib.notify_get_state(self._tokens[name], ctypes.byref(state)) != 0:
            return None
        return int(state.value)


_NOTIFY = _NotifyReader()


@dataclass
class Snapshot:
    ts: float
    # CPU
    cpu_pct: Optional[float] = None
    cpu_per_core: Optional[list[float]] = None
    load_1m: Optional[float] = None
    load_5m: Optional[float] = None
    load_15m: Optional[float] = None
    ncpu: Optional[int] = None
    # GPU (ioreg) — frequency unavailable without sudo powermetrics
    gpu_util_pct: Optional[float] = None
    gpu_renderer_pct: Optional[float] = None
    gpu_tiler_pct: Optional[float] = None
    gpu_mem_in_use_bytes: Optional[int] = None
    gpu_mem_alloc_bytes: Optional[int] = None
    gpu_core_count: Optional[int] = None
    gpu_freq_mhz: Optional[float] = None  # always None unless powermetrics wired
    gpu_freq_available: bool = False
    # Memory
    ram_total_bytes: Optional[int] = None
    ram_used_bytes: Optional[int] = None
    ram_available_bytes: Optional[int] = None
    ram_pct: Optional[float] = None
    swap_total_bytes: Optional[int] = None
    swap_used_bytes: Optional[int] = None
    mem_free_pct: Optional[float] = None  # from `memory_pressure`
    mem_pressure: Optional[str] = None  # normal|warning|critical|unavailable
    compressor_bytes: Optional[int] = None
    # Thermal / temps
    thermal_pressure: Optional[str] = None  # nominal|moderate|heavy|critical
    cpu_temp_c: Optional[float] = None
    gpu_temp_c: Optional[float] = None
    temps_available: bool = False
    # Disk
    disk_total_bytes: Optional[int] = None
    disk_used_bytes: Optional[int] = None
    disk_free_bytes: Optional[int] = None
    disk_free_pct: Optional[float] = None
    disk_read_mb_s: Optional[float] = None
    disk_write_mb_s: Optional[float] = None
    # Power
    on_ac: Optional[bool] = None
    battery_pct: Optional[float] = None
    # Workload process
    proc_pid: Optional[int] = None
    proc_name: Optional[str] = None
    proc_rss_bytes: Optional[int] = None
    proc_cpu_pct: Optional[float] = None
    proc_mem_pct: Optional[float] = None
    proc_alive: Optional[bool] = None
    proc_status: Optional[str] = None
    # Meta
    unavailable: dict[str, str] = field(default_factory=dict)

    def to_row(self) -> dict[str, Any]:
        d = asdict(self)
        cores = d.pop("cpu_per_core")
        unavail = d.pop("unavailable")
        d["cpu_per_core"] = ",".join(f"{c:.1f}" for c in cores) if cores else ""
        d["unavailable"] = ";".join(f"{k}={v}" for k, v in sorted(unavail.items()))
        return d


class Collector:
    def __init__(self) -> None:
        self._page_size = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096
        try:
            out = subprocess.check_output(["pagesize"], text=True).strip()
            self._page_size = int(out)
        except (FileNotFoundError, subprocess.CalledProcessError, ValueError):
            pass
        self._prev_disk: Optional[tuple[float, int, int]] = None  # t, read_b, write_b
        self._prev_swap_used: Optional[int] = None
        self._ncpu = psutil.cpu_count() if psutil else None
        if psutil:
            psutil.cpu_percent(interval=None)  # prime
            for p in psutil.process_iter():
                try:
                    p.cpu_percent(interval=None)
                except (psutil.Error, OSError):
                    pass
                break

    def collect(self, pid: Optional[int] = None) -> Snapshot:
        snap = Snapshot(ts=time.time(), ncpu=self._ncpu)
        self._fill_cpu(snap)
        self._fill_memory(snap)
        self._fill_gpu(snap)
        self._fill_thermal(snap)
        self._fill_disk(snap)
        self._fill_power(snap)
        if pid is not None:
            self._fill_process(snap, pid)
        # Explicit unavailable markers (never invent zeros for sensors we lack)
        if not snap.temps_available:
            snap.unavailable["cpu_temp_c"] = "needs sudo powermetrics"
            snap.unavailable["gpu_temp_c"] = "needs sudo powermetrics"
        if not snap.gpu_freq_available:
            snap.unavailable["gpu_freq_mhz"] = "needs sudo powermetrics"
        return snap

    def swap_delta_bytes(self, snap: Snapshot) -> Optional[int]:
        if snap.swap_used_bytes is None:
            return None
        prev = self._prev_swap_used
        self._prev_swap_used = snap.swap_used_bytes
        if prev is None:
            return 0
        return snap.swap_used_bytes - prev

    def _fill_cpu(self, snap: Snapshot) -> None:
        if psutil:
            per = psutil.cpu_percent(interval=None, percpu=True)
            snap.cpu_per_core = [float(x) for x in per]
            snap.cpu_pct = float(sum(per) / len(per)) if per else 0.0
            try:
                la = os.getloadavg()
                snap.load_1m, snap.load_5m, snap.load_15m = la
            except OSError:
                snap.unavailable["loadavg"] = "os.getloadavg failed"
            return
        # Fallback: iostat one-shot
        rc, out, err = _run(["iostat", "-c", "1"], timeout=3)
        if rc != 0:
            snap.unavailable["cpu"] = err or "iostat failed"
            return
        lines = [ln for ln in out.strip().splitlines() if ln.strip()]
        if not lines:
            snap.unavailable["cpu"] = "iostat empty"
            return
        parts = lines[-1].split()
        # ... us sy id 1m 5m 15m
        if len(parts) >= 6:
            try:
                us, sy, idle = float(parts[-6]), float(parts[-5]), float(parts[-4])
                snap.cpu_pct = max(0.0, min(100.0, us + sy))
                snap.load_1m, snap.load_5m, snap.load_15m = (
                    float(parts[-3]),
                    float(parts[-2]),
                    float(parts[-1]),
                )
            except ValueError:
                snap.unavailable["cpu"] = "iostat parse failed"

    def _fill_memory(self, snap: Snapshot) -> None:
        if psutil:
            vm = psutil.virtual_memory()
            sw = psutil.swap_memory()
            snap.ram_total_bytes = int(vm.total)
            snap.ram_used_bytes = int(vm.used)
            snap.ram_available_bytes = int(vm.available)
            snap.ram_pct = float(vm.percent)
            snap.swap_total_bytes = int(sw.total)
            snap.swap_used_bytes = int(sw.used)
        else:
            rc, out, err = _run(["sysctl", "-n", "hw.memsize", "vm.swapusage"])
            if rc == 0:
                lines = out.strip().splitlines()
                if lines:
                    try:
                        snap.ram_total_bytes = int(lines[0].strip())
                    except ValueError:
                        pass
                if len(lines) > 1:
                    m = _SWAP_RE.search(lines[1])
                    if m:
                        snap.swap_total_bytes = _unit_to_bytes(float(m.group(1)), m.group(2))
                        snap.swap_used_bytes = _unit_to_bytes(float(m.group(3)), m.group(4))
            else:
                snap.unavailable["ram"] = err or "sysctl failed"

        # Compressor via vm_stat
        rc, out, _ = _run(["vm_stat"])
        if rc == 0:
            pages = {}
            for m in _PAGE_RE.finditer(out):
                key = m.group(1).strip().lower().replace('"', "")
                pages[key] = int(m.group(2).rstrip("."))
            # also "Pages occupied by compressor"
            m2 = re.search(r"Pages occupied by compressor:\s+(\d+)", out)
            if m2:
                snap.compressor_bytes = int(m2.group(1)) * self._page_size

        # Free percentage from memory_pressure (legit macOS tool)
        rc, out, err = _run(["memory_pressure"])
        if rc == 0:
            m = _FREE_PCT_RE.search(out)
            if m:
                snap.mem_free_pct = float(m.group(1))
        else:
            snap.unavailable["mem_free_pct"] = err or "memory_pressure failed"

        level = _NOTIFY.get("com.apple.system.memorypressurelevel")
        if level is None:
            snap.mem_pressure = None
            snap.unavailable["mem_pressure"] = "notify unavailable"
        else:
            snap.mem_pressure = _MEM_PRESSURE.get(level, f"unknown({level})")

    def _fill_gpu(self, snap: Snapshot) -> None:
        # ioreg -a plist is the supported public interface for AGX util
        try:
            raw = subprocess.check_output(
                ["ioreg", "-c", "IOAccelerator", "-r", "-d", "1", "-a"],
                timeout=8,
            )
            data = plistlib.loads(raw)
        except FileNotFoundError:
            snap.unavailable["gpu"] = "ioreg not found"
            return
        except Exception as e:  # noqa: BLE001 — surface as unavailable
            snap.unavailable["gpu"] = f"ioreg/plist: {e}"
            return
        if not isinstance(data, list) or not data:
            snap.unavailable["gpu"] = "no IOAccelerator nodes"
            return
        node = data[0]
        ps = node.get("PerformanceStatistics") or {}
        if "Device Utilization %" in ps:
            snap.gpu_util_pct = float(ps["Device Utilization %"])
        else:
            snap.unavailable["gpu_util_pct"] = "key missing in PerformanceStatistics"
        if "Renderer Utilization %" in ps:
            snap.gpu_renderer_pct = float(ps["Renderer Utilization %"])
        if "Tiler Utilization %" in ps:
            snap.gpu_tiler_pct = float(ps["Tiler Utilization %"])
        if "In use system memory" in ps:
            snap.gpu_mem_in_use_bytes = int(ps["In use system memory"])
        if "Alloc system memory" in ps:
            snap.gpu_mem_alloc_bytes = int(ps["Alloc system memory"])
        if "gpu-core-count" in node:
            snap.gpu_core_count = int(node["gpu-core-count"])
        # Frequency deliberately left unavailable
        snap.gpu_freq_mhz = None
        snap.gpu_freq_available = False

    def _fill_thermal(self, snap: Snapshot) -> None:
        level = _NOTIFY.get("com.apple.system.thermalpressurelevel")
        if level is None:
            # Fallback: pmset -g therm (never hang on thermlog)
            rc, out, err = _run(["pmset", "-g", "therm"], timeout=3)
            text = (out + err).lower()
            if rc == 0 and "no thermal warning" in text:
                snap.thermal_pressure = "nominal"
            else:
                snap.thermal_pressure = None
                snap.unavailable["thermal_pressure"] = "notify+pmset unavailable"
        else:
            snap.thermal_pressure = _THERMAL.get(level, f"unknown({level})")
        snap.cpu_temp_c = None
        snap.gpu_temp_c = None
        snap.temps_available = False

    def _fill_disk(self, snap: Snapshot) -> None:
        # Prefer Data volume (writable); fall back to /
        path = "/System/Volumes/Data"
        if not os.path.exists(path):
            path = "/"
        if psutil:
            try:
                u = psutil.disk_usage(path)
                snap.disk_total_bytes = int(u.total)
                snap.disk_used_bytes = int(u.used)
                snap.disk_free_bytes = int(u.free)
                snap.disk_free_pct = 100.0 * u.free / u.total if u.total else None
            except OSError as e:
                snap.unavailable["disk"] = str(e)
            try:
                io = psutil.disk_io_counters()
                now = time.time()
                if io and self._prev_disk is not None:
                    dt = max(now - self._prev_disk[0], 1e-6)
                    snap.disk_read_mb_s = (io.read_bytes - self._prev_disk[1]) / dt / (1024**2)
                    snap.disk_write_mb_s = (io.write_bytes - self._prev_disk[2]) / dt / (1024**2)
                if io:
                    self._prev_disk = (now, io.read_bytes, io.write_bytes)
            except OSError:
                snap.unavailable["disk_io"] = "disk_io_counters failed"
            return
        rc, out, err = _run(["df", "-k", path])
        if rc != 0:
            snap.unavailable["disk"] = err or "df failed"
            return
        lines = out.strip().splitlines()
        if len(lines) < 2:
            snap.unavailable["disk"] = "df empty"
            return
        parts = lines[-1].split()
        if len(parts) >= 4:
            total_k, used_k, avail_k = int(parts[1]), int(parts[2]), int(parts[3])
            snap.disk_total_bytes = total_k * 1024
            snap.disk_used_bytes = used_k * 1024
            snap.disk_free_bytes = avail_k * 1024
            snap.disk_free_pct = 100.0 * avail_k / total_k if total_k else None

    def _fill_power(self, snap: Snapshot) -> None:
        if psutil:
            bat = psutil.sensors_battery()
            if bat is not None:
                snap.battery_pct = float(bat.percent)
                snap.on_ac = bool(bat.power_plugged)
                return
        rc, out, err = _run(["pmset", "-g", "batt"], timeout=3)
        if rc != 0:
            snap.unavailable["power"] = err or "pmset batt failed"
            return
        snap.on_ac = "AC Power" in out
        m = _BATT_PCT_RE.search(out)
        if m:
            snap.battery_pct = float(m.group(1))

    def _fill_process(self, snap: Snapshot, pid: int) -> None:
        snap.proc_pid = pid
        if psutil:
            try:
                p = psutil.Process(pid)
                with p.oneshot():
                    snap.proc_alive = p.is_running()
                    snap.proc_name = p.name()
                    snap.proc_status = p.status()
                    mem = p.memory_info()
                    snap.proc_rss_bytes = int(mem.rss)
                    snap.proc_cpu_pct = float(p.cpu_percent(interval=None))
                    snap.proc_mem_pct = float(p.memory_percent())
                return
            except psutil.Error as e:
                snap.proc_alive = False
                snap.proc_status = f"gone:{e.__class__.__name__}"
                return
        rc, out, _ = _run(
            ["ps", "-o", "pid=,rss=,%cpu=,%mem=,state=,comm=", "-p", str(pid)]
        )
        line = out.strip()
        if rc != 0 or not line:
            snap.proc_alive = False
            snap.proc_status = "not_found"
            return
        parts = line.split(None, 5)
        if len(parts) < 6:
            snap.proc_alive = False
            snap.proc_status = "parse_fail"
            return
        snap.proc_alive = True
        snap.proc_rss_bytes = int(parts[1]) * 1024  # ps rss is KB
        snap.proc_cpu_pct = float(parts[2])
        snap.proc_mem_pct = float(parts[3])
        snap.proc_status = parts[4]
        snap.proc_name = parts[5]


def fmt_bytes(n: Optional[int]) -> str:
    if n is None:
        return "n/a"
    x = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(x) < 1024 or unit == "TB":
            return f"{x:.1f}{unit}" if unit != "B" else f"{int(x)}B"
        x /= 1024
    return f"{n}B"


def fmt_opt(v: Any, suffix: str = "", digits: int = 1) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:.{digits}f}{suffix}"
    return f"{v}{suffix}"
