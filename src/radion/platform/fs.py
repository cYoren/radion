"""Filesystem differences.

Two facts that are true on Linux and not on Windows, both of which produce
intermittent failures rather than clean errors:

* ``os.replace`` onto a destination that Windows has open raises
  ``PermissionError``. Defender, a thumbnailer or a viewer looking at the file
  is enough. A short retry turns a random worker crash into a no-op.
* A path longer than 260 characters is not openable unless it carries the
  ``\\\\?\\`` prefix. Artifacts are content-addressed under a checkout, so a deep
  clone reaches that limit without anything being wrong.
"""

from __future__ import annotations

import contextlib
import os
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

# Five attempts, 20 ms doubling: ~300 ms total, which is longer than an
# antivirus open and far shorter than a request timeout.
_RETRY_ATTEMPTS = 5
_RETRY_BASE_DELAY_S = 0.02


def atomic_replace(src: str | Path, dst: str | Path) -> None:
    """``os.replace`` with a Windows-shaped retry.

    On POSIX this is a single ``os.replace``: no retry, no delay, so Linux
    behaviour is unchanged.
    """
    _replace_with_retry(os.replace, src, dst, attempts=_replacement_attempts())


def _replacement_attempts() -> int:
    """One attempt where a rename cannot be blocked; five on Windows."""
    return _RETRY_ATTEMPTS if os.name == "nt" else 1


def _replace_with_retry(
    replace: Callable[[str | Path, str | Path], object],
    src: str | Path,
    dst: str | Path,
    *,
    attempts: int,
    base_delay: float = _RETRY_BASE_DELAY_S,
) -> None:
    delay = base_delay
    for attempt in range(1, attempts + 1):
        try:
            replace(src, dst)
            return
        except PermissionError:
            if attempt == attempts:
                raise
            time.sleep(delay)
            delay *= 2
        except FileNotFoundError:
            # Another writer already renamed its copy into place, so the content
            # is there and failing the caller would be a false alarm.
            if Path(dst).exists():
                return
            raise


def long_path(path: str | Path) -> Path:
    """Return ``path`` in a form that survives the 260-character limit.

    A no-op off Windows, and a no-op for relative paths (they have no drive to
    prefix); ``\\\\?\\`` also disables the usual ``.``/``..`` normalisation, so
    relative paths are made absolute first.
    """
    resolved = Path(path)
    if os.name != "nt":
        return resolved
    text = os.fspath(resolved)
    if text.startswith(("\\\\?\\", "\\\\.\\")):
        return resolved
    absolute = os.path.abspath(text)
    if absolute.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + absolute.lstrip("\\"))
    return Path("\\\\?\\" + absolute)


def long_paths_enabled() -> bool | None:
    """Whether Windows will honour paths longer than 260 characters.

    ``\\\\?\\``-prefixed paths always work (see :func:`long_path`); the policy
    switch governs ordinary ones, and a machine that has it off is the machine
    whose deep checkout fails. ``None`` off Windows, where there is no limit to
    report.
    """
    if os.name != "nt":
        return None
    try:
        import winreg  # noqa: PLC0415 - Windows only, and only asked there

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"SYSTEM\CurrentControlSet\Control\FileSystem",
        ) as key:
            value, _ = winreg.QueryValueEx(key, "LongPathsEnabled")
        return bool(value)
    except (OSError, ImportError):
        return None


def is_case_insensitive(path: str | Path) -> bool | None:
    """Measure whether this directory ignores case, instead of assuming.

    macOS is case-insensitive by default but case-sensitive when formatted that
    way, and Windows volumes can be either. So: write a probe file, ask for its
    name with the case flipped, and see whether the filesystem says it exists.
    ``None`` means the directory could not be written, so nothing was measured.
    """
    root = Path(path)
    try:
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=root, prefix=".radion-case-probe-", delete=False
        ) as handle:
            probe = Path(handle.name)
    except OSError:
        return None

    flipped = "".join(char.swapcase() if char.isalpha() else char for char in probe.name)
    if flipped == probe.name:
        with contextlib.suppress(OSError):
            probe.unlink()
        return None
    try:
        return os.path.exists(probe.with_name(flipped))
    finally:
        with contextlib.suppress(OSError):
            probe.unlink()
