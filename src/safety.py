"""In-process safety for experiment scripts (pairs with watchdog/guard.py)."""

from __future__ import annotations

import os
import signal
import sys
import threading
import time
from pathlib import Path

_INIT = False
_FLUSH_HOOKS: list = []
_SIGTERM_INSTALLED = False


def register_flush(fn) -> None:
    """Register callback invoked before dead-man os._exit(3) or SIGTERM flush."""
    _FLUSH_HOOKS.append(fn)


def _run_flush_hooks() -> None:
    for fn in list(_FLUSH_HOOKS):
        try:
            fn()
        except Exception as e:
            print(f"safety: flush hook error: {e}", file=sys.stderr)


def _sigterm_handler(signum, frame) -> None:  # noqa: ARG001
    """Flush partial JSONL/results within ~20 s then exit 143."""
    print("safety: SIGTERM — flushing hooks", file=sys.stderr, flush=True)
    deadline = time.time() + float(os.environ.get("SAFETY_FLUSH_DEADLINE_S", "20"))
    _run_flush_hooks()
    # busy-wait remainder unused; hooks should be fast
    while time.time() < deadline and False:
        time.sleep(0.05)
    os._exit(143)


def install_sigterm_flush() -> None:
    global _SIGTERM_INSTALLED
    if _SIGTERM_INSTALLED:
        return
    _SIGTERM_INSTALLED = True
    try:
        signal.signal(signal.SIGTERM, _sigterm_handler)
    except Exception as e:
        print(f"safety: SIGTERM handler install failed: {e}", file=sys.stderr)


def check_model_fits(n_params: int, dtype: str = "float16") -> None:
    """Refuse if weights + 3 GB headroom > 15 GB."""
    bpe = {"float16": 2, "bfloat16": 2, "float32": 4, "float8": 1}.get(dtype, 2)
    weight_gb = (n_params * bpe) / (1024**3)
    if weight_gb + 3.0 > 15.0:
        print(
            f"safety: model too large ({weight_gb:.2f} GB weights + 3 GB headroom > 15 GB)",
            file=sys.stderr,
        )
        raise SystemExit(2)


def _set_mlx_limits(*, mem_gb: float = 14.0, cache_gb: float = 2.0) -> None:
    try:
        import mlx.core as mx
    except ImportError:
        return
    # allow test override
    mem_gb = float(os.environ.get("SAFETY_MEM_LIMIT_GB", mem_gb))
    cache_gb = float(os.environ.get("SAFETY_CACHE_LIMIT_GB", cache_gb))
    mem_b = int(mem_gb * 1024**3)
    cache_b = int(cache_gb * 1024**3)
    set_lim = getattr(mx, "set_memory_limit", None)
    if set_lim is None and hasattr(mx, "metal"):
        set_lim = getattr(mx.metal, "set_memory_limit", None)
    if set_lim is not None:
        try:
            set_lim(mem_b)
            got = getattr(mx, "get_memory_limit", lambda: None)()
            print(f"safety: mlx memory_limit={got}", flush=True)
        except Exception as e:
            print(f"safety: set_memory_limit failed: {e}", file=sys.stderr)
    set_cache = getattr(mx, "set_cache_limit", None)
    if set_cache is None and hasattr(mx, "metal"):
        set_cache = getattr(mx.metal, "set_cache_limit", None)
    if set_cache is not None:
        try:
            set_cache(cache_b)
        except Exception as e:
            print(f"safety: set_cache_limit failed: {e}", file=sys.stderr)


def _guard_alive() -> bool:
    pid_s = os.environ.get("GUARD_PID")
    if not pid_s:
        return False
    try:
        os.kill(int(pid_s), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except Exception:
        return False


def _deadman(heartbeat_path: Path, max_age_s: float = 300.0, poll_s: float = 15.0) -> None:
    while True:
        time.sleep(poll_s)
        try:
            if not heartbeat_path.exists():
                age = max_age_s + 1
            else:
                ts = float(heartbeat_path.read_text().strip().split()[0])
                age = time.time() - ts
        except Exception:
            age = max_age_s + 1
        if age <= max_age_s:
            continue
        # Stale heartbeat alone is not fatal if the guard process is still alive.
        if _guard_alive():
            print(
                f"safety: warning: heartbeat age {age:.1f}s > {max_age_s}s but GUARD_PID alive; "
                f"continuing",
                file=sys.stderr,
                flush=True,
            )
            continue
        print(
            f"safety: dead-man: heartbeat age {age:.1f}s > {max_age_s}s and GUARD_PID dead; "
            f"flushing + exit 3",
            file=sys.stderr,
            flush=True,
        )
        _run_flush_hooks()
        os._exit(3)


def init_safety(*, light: bool = False) -> None:
    """Call at top of every experiment script.

    If GUARD_PGID unset and not light → exit 2.
    Sets MLX memory/cache caps. Starts dead-man heartbeat thread.
    Installs SIGTERM flush handler (§0.7 C).
    """
    global _INIT
    if _INIT:
        return
    _INIT = True

    pgid = os.environ.get("GUARD_PGID")
    if not light and not pgid:
        print(
            "safety: GUARD_PGID unset — refuse unguarded heavy run (use ./watchdog/run.sh)",
            file=sys.stderr,
        )
        raise SystemExit(2)

    _set_mlx_limits(mem_gb=14.0, cache_gb=2.0)
    install_sigterm_flush()

    if light:
        return

    hb = os.environ.get("GUARD_HEARTBEAT")
    if not hb:
        # default path next to guard
        hb = str(Path(__file__).resolve().parents[1] / "watchdog" / "heartbeat")
    max_age = float(os.environ.get("SAFETY_HEARTBEAT_MAX_AGE_S", "300"))
    poll = float(os.environ.get("SAFETY_HEARTBEAT_POLL_S", "15"))
    t = threading.Thread(
        target=_deadman,
        args=(Path(hb), max_age, poll),
        name="safety-deadman",
        daemon=True,
    )
    t.start()
