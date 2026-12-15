"""Default directories per operating system.

The Linux values are frozen. ``Dockerfile``, ``docker-compose.yml``, ``deploy/``
and every packaged systemd deployment name them explicitly, so moving one would
break deployments that have nothing to do with this change. Windows and macOS
get their own roots rather than ``C:\\var\\lib\\radion``, which is what a
literal POSIX default turns into once ``Path`` is asked to resolve it there.

Environment variables still win: ``Settings`` reads ``RADION_ARTIFACTS_DIR`` and
friends before these defaults are consulted, so a deployment that overrides a
path keeps overriding it on every OS.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

APP_NAME = "radion"

WINDOWS = "windows"
MACOS = "darwin"
LINUX = "linux"


def current_system(system: str | None = None) -> str:
    """Return ``"linux"``, ``"darwin"`` or ``"windows"``.

    ``system`` overrides detection so a test can resolve another OS's defaults
    without that OS being present (``tests/test_platform_paths.py``).
    """
    return _normalise(system or sys.platform)


def _normalise(name: str) -> str:
    value = name.lower()
    if value.startswith("win"):
        return WINDOWS
    if value.startswith(("darwin", "macos", "mac")):
        return MACOS
    return LINUX


def _home() -> Path:
    """The user's home directory.

    Behind a function so a test can resolve another OS's defaults without
    changing the running user's HOME (Windows reads USERPROFILE, not HOME).
    """
    return Path.home()


def _windows_local_app_data() -> Path:
    local = os.environ.get("LOCALAPPDATA")
    if local:
        return Path(local)
    # A service account without a login shell can have an empty LOCALAPPDATA.
    # Fall back to the documented location rather than to a relative path.
    return _home() / "AppData" / "Local"


def data_root(system: str | None = None) -> Path:
    """Root of everything radion writes that is not a log."""
    resolved = current_system(system)
    if resolved == WINDOWS:
        return _windows_local_app_data() / APP_NAME
    if resolved == MACOS:
        return _home() / "Library" / "Application Support" / APP_NAME
    return Path("/var/lib/radion")


def default_artifacts_dir(system: str | None = None) -> Path:
    return data_root(system) / "artifacts"


def default_ingest_dir(system: str | None = None) -> Path:
    # Frozen on Linux: the archive mounts there and the docs use it verbatim.
    resolved = current_system(system)
    if resolved == LINUX:
        return Path("/data/inbox")
    return data_root(system) / "inbox"


def default_work_dir(system: str | None = None) -> Path:
    return data_root(system) / "work"


def default_packs_dir(system: str | None = None) -> Path:
    return data_root(system) / "packs"


def default_private_dir(system: str | None = None) -> Path:
    """Benchmark answers. Same resolution as the rest; still unreachable from
    the harness, the artifact store and MCP resources (see ``Settings``)."""
    return data_root(system) / "bench-private"


def service_dir(system: str | None = None) -> Path:
    """Small runtime control files: a stop file, a pid, a lock.

    Not for data. On Linux this is under ``/run`` so it is cleared at boot; on
    the other two OSes it sits next to the data because neither has an
    equivalent boot-scoped directory that is world-writable.
    """
    resolved = current_system(system)
    if resolved == LINUX:
        return Path("/run/radion")
    return data_root(system) / "run"


@dataclass(frozen=True)
class ResolvedPaths:
    system: str
    data_root: Path
    artifacts: Path
    ingest: Path
    work: Path
    packs: Path
    private: Path
    service: Path


def resolve(system: str | None = None) -> ResolvedPaths:
    """Every default in one object, for ``radion doctor`` and the docs table."""
    resolved = current_system(system)
    return ResolvedPaths(
        system=resolved,
        data_root=data_root(resolved),
        artifacts=default_artifacts_dir(resolved),
        ingest=default_ingest_dir(resolved),
        work=default_work_dir(resolved),
        packs=default_packs_dir(resolved),
        private=default_private_dir(resolved),
        service=service_dir(resolved),
    )
