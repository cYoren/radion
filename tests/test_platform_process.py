"""Process facts: what is measured, and what is honestly absent.

The rule under test is the module's own docstring: an absent number is honest, a
fabricated one is not. So ``peak_rss_mb`` is either a real figure from this
process or ``None`` - never a placeholder.
"""

from __future__ import annotations

import os
import signal

from radion.pipeline.provenance import ResourceTracker
from radion.platform import process


def test_cpu_and_peak_rss_reports_this_process():
    usage = process.cpu_and_peak_rss()
    assert usage.cpu_time_s >= 0.0
    if usage.peak_rss_mb is not None:
        # Any Python process holding numpy is well above 1 MB and below 1 TB.
        assert 1.0 < usage.peak_rss_mb < 1_048_576.0


def test_peak_rss_is_in_megabytes_not_kilobytes():
    # ru_maxrss is KiB on Linux and bytes on macOS; getting that wrong
    # understates or overstates memory by 1024x, silently.
    usage = process.cpu_and_peak_rss()
    if usage.peak_rss_mb is not None:
        assert usage.peak_rss_mb > 1.0


def test_effective_cpu_count_matches_the_os_on_posix():
    assert process.effective_cpu_count() >= 1
    if os.name != "nt":
        assert process.effective_cpu_count() == (os.cpu_count() or 1)


def test_resource_tracker_records_a_real_measurement():
    tracker = ResourceTracker()
    tracker.start()
    sum(range(10_000))
    usage = tracker.stop()
    assert usage.wall_time_s >= 0.0
    assert usage.cpu_time_s >= 0.0
    if os.name != "nt":
        assert usage.peak_rss_mb is not None


def test_install_stop_handlers_keeps_the_posix_signals():
    seen: list[int] = []
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        installed = process.install_stop_handlers(seen.append)
        assert signal.SIGINT in installed
        if os.name != "nt":
            assert signal.SIGTERM in installed
        for sig in installed:
            handler = signal.getsignal(sig)
            assert callable(handler)
            handler(sig, None)  # the wrapper takes (signum, frame)
        assert seen[: len(installed)] == installed
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def test_platform_name_says_which_os():
    name = process.platform_name()
    assert "·" in name
    assert name.split("·")[-1].strip()
