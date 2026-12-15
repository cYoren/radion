"""Per-OS process facts: CPU/RSS accounting, core count, shutdown signals.

Why this module exists: ``resource`` is a POSIX-only module, and importing it at
module scope made ``radion mcp``, ``radion serve`` and every study load fail at
*import* time on a native Windows interpreter, because
``pipeline/provenance.py -> pipeline/orchestrator.py -> harness/target.py`` all
reached it. The measurement moved here; the honesty rule moved with it. When the
OS cannot answer, the field is ``None`` - an absent number is honest, a
fabricated one is not.
"""

from __future__ import annotations

import ctypes
import os
import platform as stdlib_platform
import signal
import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

WINDOWS = "windows"


def platform_name() -> str:
    """``"Windows 11 10.0.26300 · win32"`` - what the OS calls itself.

    Feature code that wants to print or log which OS it is on asks here, so the
    boundary test can keep ``platform.system()`` out of everything else.
    """
    return f"{stdlib_platform.system()} {stdlib_platform.release()} · {sys.platform}"


@dataclass(frozen=True)
class CpuUsage:
    """A point-in-time reading. ``peak_rss_mb`` is a process high-water mark."""

    cpu_time_s: float
    peak_rss_mb: float | None


def _is_windows() -> bool:
    return sys.platform.startswith("win")


def cpu_and_peak_rss() -> CpuUsage:
    """Total CPU time consumed so far, and peak resident memory in MiB."""
    if _is_windows():
        return CpuUsage(cpu_time_s=_windows_cpu_time_s(), peak_rss_mb=_windows_peak_rss_mb())
    return _posix_usage()


def children_cpu_time_s() -> float:
    """Return CPU time consumed by child processes where the OS reports it."""
    if _is_windows():
        return 0.0
    import resource  # noqa: PLC0415 - POSIX-only child accounting

    try:
        usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    except OSError:  # sandboxed hosts may refuse; degrade, do not abort profiling
        return 0.0
    return float(usage.ru_utime + usage.ru_stime)


def _posix_usage() -> CpuUsage:
    import resource  # noqa: PLC0415 - POSIX only; the import itself is the platform check

    usage = resource.getrusage(resource.RUSAGE_SELF)
    cpu = usage.ru_utime + usage.ru_stime
    # ru_maxrss is KiB on Linux and bytes on macOS. Reporting the macOS value in
    # KiB would understate peak memory by 1024x.
    divisor = 1024.0**2 if sys.platform == "darwin" else 1024.0
    return CpuUsage(cpu_time_s=float(cpu), peak_rss_mb=float(usage.ru_maxrss) / divisor)


# -- Windows -----------------------------------------------------------------
# PSAPI's PROCESS_MEMORY_COUNTERS gives the same peak the POSIX rusage does;
# GetProcessTimes gives the same user+kernel total as ru_utime+ru_stime.


class _FILETIME(ctypes.Structure):
    _fields_ = [
        ("dwLowDateTime", ctypes.c_uint32),
        ("dwHighDateTime", ctypes.c_uint32),
    ]


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_uint32),
        ("PageFaultCount", ctypes.c_uint32),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


_WIN_CURRENT_PROCESS = -1  # GetCurrentProcess() pseudo-handle


def _windows_cpu_time_s() -> float:
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    created, exited, kernel, user = (_FILETIME() for _ in range(4))
    ok = kernel32.GetProcessTimes(
        _WIN_CURRENT_PROCESS,
        ctypes.byref(created),
        ctypes.byref(exited),
        ctypes.byref(kernel),
        ctypes.byref(user),
    )
    if not ok:
        return 0.0
    ticks = 0
    for ft in (kernel, user):
        ticks += ft.dwHighDateTime << 32 | ft.dwLowDateTime
    return ticks / 1e7  # 100 ns ticks


def _windows_peak_rss_mb() -> float | None:
    try:
        psapi = ctypes.WinDLL("psapi", use_last_error=True)  # type: ignore[attr-defined]
    except OSError:
        return None
    counters = _PROCESS_MEMORY_COUNTERS()
    counters.cb = ctypes.sizeof(counters)
    ok = psapi.GetProcessMemoryInfo(
        _WIN_CURRENT_PROCESS, ctypes.byref(counters), counters.cb
    )
    if not ok:
        return None
    return counters.PeakWorkingSetSize / (1024.0**2)


def effective_cpu_count() -> int:
    """How many CPUs this process can actually use.

    Identical to ``os.cpu_count()`` on POSIX, which is what every Linux
    deployment has always reported. On Windows the total can exceed what a
    single process may schedule on - Windows caps a process to one processor
    group unless it opts in - so the affinity mask is the honest number.
    """
    total = os.cpu_count() or 1
    if not _is_windows():
        return total
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
        process_mask = ctypes.c_size_t()
        system_mask = ctypes.c_size_t()
        ok = kernel32.GetProcessAffinityMask(
            _WIN_CURRENT_PROCESS, ctypes.byref(process_mask), ctypes.byref(system_mask)
        )
        if not ok:
            return total
        available = bin(process_mask.value).count("1")
        return max(1, min(total, available))
    except OSError:
        return total


def install_stop_handlers(handler: Callable[[int], Any]) -> list[int]:
    """Ask ``handler(signum)`` to stop the process, on whichever signals exist.

    POSIX gets SIGTERM and SIGINT, which is what systemd and Ctrl+C deliver.
    Windows has ``SIGTERM`` in the module but never delivers it; shutdown intent
    arrives as a console control event, surfaced as SIGINT (Ctrl+C) or SIGBREAK
    (Ctrl+Break), or as a service stop from the SCM. Those handlers are installed
    and a stop file is honoured by the worker loop as well, because none of the
    three can be relied on when the process has no console at all.

    Returns the signals that were actually installed.
    """
    if _is_windows():
        candidates = [signal.SIGINT, getattr(signal, "SIGBREAK", signal.SIGINT)]
    else:
        candidates = [signal.SIGTERM, signal.SIGINT]

    def _dispatch(signum: int, _frame: object) -> None:
        handler(signum)

    installed: list[int] = []
    for candidate in candidates:
        try:
            signal.signal(candidate, _dispatch)
        except (OSError, ValueError, RuntimeError):
            # Not the main thread, or the signal is unavailable here. The
            # caller still has the stop file.
            continue
        if candidate not in installed:
            installed.append(candidate)
    return installed
