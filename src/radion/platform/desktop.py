"""What the double-click install needs from the operating system.

Kept apart from ``paths``: a server deployment never touches any of this, and
the Linux server defaults (``/var/lib/radion``) stay frozen. The desktop install
runs as an ordinary user with no admin rights, so on Linux its data goes under
the user's XDG data directory instead; on Windows and macOS the per-user roots
in ``paths`` are already right.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from radion.platform.paths import APP_NAME, LINUX, MACOS, WINDOWS, current_system, data_root


def desktop_root(system: str | None = None) -> Path:
    """Where a desktop install keeps the database, the exams and the logs."""
    resolved = current_system(system)
    if resolved == LINUX:
        xdg = os.environ.get("XDG_DATA_HOME")
        base = Path(xdg) if xdg else Path.home() / ".local" / "share"
        return base / APP_NAME
    return data_root(resolved)


def executable(name: str, system: str | None = None) -> str:
    """``initdb`` -> ``initdb.exe`` on Windows."""
    return f"{name}.exe" if current_system(system) == WINDOWS else name


def quiet_child() -> dict[str, Any]:
    """``subprocess`` keywords that keep a console window from flashing up.

    The Windows launcher runs under ``pythonw``, which has no console; every
    console program it starts (``initdb``, ``pg_ctl``) would otherwise open one.
    """
    if current_system() == WINDOWS:
        return {"creationflags": subprocess.CREATE_NO_WINDOW}  # type: ignore[attr-defined]
    return {}


def wait_for_supervisor_stop(fd: int) -> None:
    """Wait for the desktop shell to write a byte or close its stdin pipe."""
    if current_system() == WINDOWS:
        import _winapi  # type: ignore[import-not-found]
        import msvcrt

        # A blocking read on the inherited Windows pipe can prevent DLLs from
        # inspecting stdin during import (observed with SciPy's BLAS).
        handle = msvcrt.get_osfhandle(fd)
        try:
            while not _winapi.PeekNamedPipe(handle, 0)[0]:
                time.sleep(0.1)
        except BrokenPipeError:
            pass  # The supervisor closed its end or exited.
    else:
        os.read(fd, 1)


def pid_alive(pid: int) -> bool:
    """Whether a process with this id exists (it may not be ours after a reboot)."""
    if pid <= 0:
        return False  # never let os.kill(-1 or 0, ...) address a process group
    if current_system() == WINDOWS:
        import ctypes

        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            return bool(kernel32.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # exists, owned by someone else
    return True


def ask_open_or_stop(message: str, started: Callable[[subprocess.Popen], None] | None = None) -> str:
    """Ask the user to open the worklist or stop radion.

    Returns ``"open"``, ``"stop"`` or ``"cancel"`` (no dialog could be shown).
    Uses what each OS ships: ``MessageBoxW`` on Windows, ``osascript`` on macOS.
    ``started`` receives the macOS dialog's process so a caller can close it.
    Linux has no dialog it can rely on, so it answers ``"open"``; stopping is
    ``radion --stop`` or the desktop entry's "Stop radion" action.
    """
    resolved = current_system()
    if resolved == WINDOWS:
        import ctypes

        # MB_YESNOCANCEL | MB_ICONINFORMATION | MB_SETFOREGROUND
        answer = ctypes.windll.user32.MessageBoxW(  # type: ignore[attr-defined]
            None, f"{message}\n\nYes: open the worklist\nNo: stop radion", "radion", 0x3 | 0x40 | 0x10000
        )
        return {6: "open", 7: "stop"}.get(answer, "cancel")
    if resolved == MACOS and shutil.which("osascript"):
        quoted = message.replace("\\", "\\\\").replace('"', '\\"')
        script = (
            f'display dialog "{quoted}" with title "radion" '
            'buttons {"Stop radion", "Open worklist"} default button "Open worklist"'
        )
        proc = subprocess.Popen(
            ["osascript", "-e", script], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True
        )
        if started is not None:
            started(proc)
        out, _ = proc.communicate()
        if proc.returncode != 0:
            return "cancel"
        return "stop" if "Stop radion" in out else "open"
    return "open"
