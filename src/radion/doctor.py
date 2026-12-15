"""``radion doctor``: one command that answers "why does it not start".

Every check here is a fact the process can establish about itself, printed with
the value it found. Nothing is inferred from the OS name alone: case
sensitivity is measured, long-path support is read from the policy, the codecs
are imported, the port is bound, the database is asked. A check that cannot be
answered says so instead of guessing - the same rule the pipeline follows for
provenance.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import os
import shutil
import socket
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from radion.config import PLATFORM_VERSION, Settings, get_settings
from radion.platform import fs as platform_fs
from radion.platform import paths as platform_paths
from radion.platform import process as platform_process

OK = "ok"
WARN = "warn"
FAIL = "fail"

# The packages a compressed study needs, and the transfer syntaxes real
# archives actually store. A decoder with no available plugin is the failure
# that otherwise appears as a decode error halfway through an ingest.
_CODEC_PACKAGES = (
    "pydicom",
    "pylibjpeg",
    "pylibjpeg-openjpeg",
    "pylibjpeg-libjpeg",
    "pylibjpeg-rle",
    "highdicom",
    "numpy",
    "scipy",
    "pillow",
)

_TRANSFER_SYNTAXES = (
    ("JPEG Baseline 8-bit", "1.2.840.10008.1.2.4.50"),
    ("JPEG-LS Lossless", "1.2.840.10008.1.2.4.80"),
    ("JPEG 2000 Lossless", "1.2.840.10008.1.2.4.90"),
    ("RLE Lossless", "1.2.840.10008.1.2.5"),
)


@dataclass(frozen=True)
class Check:
    name: str
    status: str
    detail: str


def _version(package: str) -> str:
    try:
        module = importlib.import_module(package)
    except Exception as exc:  # noqa: BLE001 - a broken install is the finding
        return f"import failed: {type(exc).__name__}: {exc}"
    return str(getattr(module, "__version__", "installed (no __version__)"))


def _check_python(*, desktop: bool = False) -> list[Check]:
    checks = [
        Check("python", OK, f"{sys.version.split()[0]} ({sys.executable})"),
        Check(
            "platform",
            OK,
            f"{platform_process.platform_name()} · paths for "
            f"{platform_paths.current_system()} · radion {PLATFORM_VERSION}",
        ),
    ]
    if desktop:
        return checks  # a desktop install never installs anything
    uv = shutil.which("uv")
    if uv is None:
        checks.append(Check("uv", WARN, "not on PATH (only needed to install, not to run)"))
    else:
        checks.append(Check("uv", OK, f"{_uv_version(uv)} ({uv})"))
    return checks


def _uv_version(uv: str) -> str:
    try:
        out = subprocess.run(
            [uv, "--version"], capture_output=True, text=True, timeout=10, check=False
        )
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _check_paths(settings: Settings) -> list[Check]:
    checks: list[Check] = []
    if settings.desktop_root is not None:
        # A desktop install writes everything under one folder the user owns.
        root = Path(settings.desktop_root)
        writable = root.exists() and _writable(root)
        checks.append(
            Check(
                "data root",
                OK if writable else FAIL,
                f"{root}" + ("" if writable else " (not writable: radion cannot store anything)"),
            )
        )
    else:
        checks.append(Check("data root", OK, str(platform_paths.resolve().data_root)))
    for label, path in (
        ("artifacts", settings.artifacts_dir),
        ("ingest", settings.ingest_dir),
        ("inbox", settings.inbox_dir),
        ("work", settings.work_dir),
        ("packs", settings.bench_packs_dir),
        ("bench-private", settings.bench_private_dir),
    ):
        resolved = Path(path)
        if resolved.exists():
            writable = _writable(resolved)
            checks.append(
                Check(
                    label,
                    OK if writable else WARN,
                    f"{resolved}" + ("" if writable else " (exists, not writable)"),
                )
            )
        else:
            checks.append(Check(label, WARN, f"{resolved} (does not exist yet)"))
    return checks


def _writable(path: Path) -> bool:
    try:
        probe = path / f".radion-doctor-{os.getpid()}"
        probe.write_text("", encoding="utf-8")
        probe.unlink()
        return True
    except OSError:
        return False


def _check_inbox(settings: Settings) -> Check:
    """Whether the watched inbox is on, and where it points.

    Off is not a failure on a server, but a radiologist who expects fifty exams
    to import themselves needs to see that nothing is watching.
    """
    if settings.inbox_watching:
        return Check(
            "inbox watch",
            OK,
            f"on, every {settings.inbox_scan_interval_s:.0f}s (after "
            f"{settings.inbox_settle_s:.0f}s without a change) at {settings.inbox_dir}",
        )
    return Check(
        "inbox watch",
        WARN,
        f"off; {settings.inbox_dir} is only imported by `radion inbox scan` "
        "(set RADION_INBOX_WATCH_ENABLED=1 to watch it)",
    )


def _check_database(settings: Settings) -> Check:
    from sqlalchemy import create_engine, text
    from sqlalchemy.engine import make_url

    try:
        url = make_url(settings.database_url)
    except Exception as exc:  # noqa: BLE001 - a malformed URL is the finding
        return Check("database", FAIL, f"cannot parse RADION_DATABASE_URL: {exc}")

    # 3 s, not the driver default: a doctor that hangs is a doctor nobody runs.
    url = url.update_query_dict({"connect_timeout": "3"})
    safe = f"{url.host or '?'}:{url.port or '?'}/{url.database or '?'}"
    try:
        engine = create_engine(url, pool_pre_ping=False)
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        engine.dispose()
        return Check("database", OK, f"reachable at {safe}")
    except Exception as exc:  # noqa: BLE001
        if settings.desktop_root is not None:
            log = Path(settings.desktop_root) / "logs" / "postgres.log"
            return Check(
                "database",
                FAIL,
                f"unreachable at {safe} ({type(exc).__name__}). Is radion running? "
                f"{log} says: {last_problem_line(log)}",
            )
        return Check(
            "database",
            FAIL,
            f"unreachable at {safe} ({type(exc).__name__}). "
            "Start Postgres and set RADION_DATABASE_URL "
            "(docker compose up -d postgres / see docs/CROSS-PLATFORM.md)",
        )


def last_problem_line(log: Path) -> str:
    """The line of a Postgres log to read first: its last FATAL, PANIC or ERROR."""
    try:
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return "(no log yet: radion has not started Postgres on this machine)"
    for line in reversed(lines):
        if any(level in line for level in ("FATAL:", "PANIC:", "ERROR:")):
            return line.strip()
    return lines[-1].strip() if lines else "(log is empty)"


def _check_codecs() -> list[Check]:
    checks = [_codec_versions()]
    checks.extend(_decoder_checks())
    return checks


def _codec_versions() -> Check:
    versions: list[str] = []
    missing: list[str] = []
    for distribution in _CODEC_PACKAGES:
        try:
            versions.append(f"{distribution} {importlib.metadata.version(distribution)}")
        except importlib.metadata.PackageNotFoundError:
            missing.append(distribution)
    if missing:
        return Check("dicom codecs", FAIL, "missing: " + ", ".join(missing))
    return Check("dicom codecs", OK, " · ".join(versions))


def _decoder_checks() -> list[Check]:
    try:
        from pydicom.pixels.decoders import base as decoders  # noqa: PLC0415
    except Exception as exc:  # noqa: BLE001
        return [Check("dicom decoders", FAIL, f"pydicom decoders unavailable: {exc}")]

    checks: list[Check] = []
    for label, uid in _TRANSFER_SYNTAXES:
        try:
            decoder = decoders.get_decoder(uid)
            plugins = tuple(decoder.available_plugins)
        except Exception as exc:  # noqa: BLE001
            checks.append(Check(f"decode {label}", FAIL, str(exc)))
            continue
        checks.append(
            Check(f"decode {label}", OK if plugins else FAIL, ", ".join(plugins) or "no plugin")
        )
    return checks


def _check_filesystem(settings: Settings) -> list[Check]:
    checks: list[Check] = []
    long_paths = platform_fs.long_paths_enabled()
    if long_paths is None:
        checks.append(Check("long paths", OK, "no limit on this platform"))
    else:
        checks.append(
            Check(
                "long paths",
                OK if long_paths else WARN,
                "policy enabled"
                if long_paths
                else "260-character limit: set LongPathsEnabled=1 and git config core.longpaths true",
            )
        )

    # Probed in the directory radion actually writes to, not the default root:
    # it is the one whose case behaviour an artifact path will inherit.
    probe_root = Path(settings.work_dir)
    case = platform_fs.is_case_insensitive(probe_root)
    if case is None:
        checks.append(
            Check("case sensitivity", WARN, f"could not measure ({probe_root} not writable)")
        )
    else:
        checks.append(
            Check("case sensitivity", OK, "case-insensitive" if case else "case-sensitive")
        )
    return checks


def _check_ports(settings: Settings) -> list[Check]:
    checks: list[Check] = []
    if settings.desktop_root is not None:
        # The desktop launcher picks a free port itself; MCP is not part of it.
        free = _port_free(settings.port)
        detail = "free" if free else "in use (radion running, or another program: radion picks a free port)"
        return [Check(f"port {settings.port} (console)", OK if free else WARN, detail)]
    for label, port in (
        (f"port {settings.port} (console)", settings.port),
        (f"port {settings.mcp_port} (mcp http)", settings.mcp_port),
    ):
        free = _port_free(port)
        checks.append(
            Check(
                label,
                OK if free else WARN,
                "free" if free else f"in use (a server is probably already running on :{port})",
            )
        )
    return checks


def _port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def run_doctor(settings: Settings | None = None) -> tuple[int, list[Check]]:
    """Run every check. Returns the exit code and the checks, in order."""
    active = settings or get_settings()
    checks: list[Check] = []
    checks.extend(_check_python(desktop=active.desktop_root is not None))
    checks.extend(_check_paths(active))
    checks.append(_check_inbox(active))
    checks.append(_check_database(active))
    checks.extend(_check_codecs())
    checks.extend(_check_filesystem(active))
    checks.extend(_check_ports(active))
    return (1 if any(check.status == FAIL for check in checks) else 0), checks


def format_checks(checks: list[Check]) -> str:
    width = max(len(check.name) for check in checks)
    lines = []
    for check in checks:
        lines.append(f"  {check.status:<4} {check.name:<{width}}  {check.detail}")
    failed = sum(1 for check in checks if check.status == FAIL)
    warned = sum(1 for check in checks if check.status == WARN)
    lines.append("")
    lines.append(
        f"  {len(checks)} checks: {len(checks) - failed - warned} ok, {warned} warning(s), "
        f"{failed} failure(s)"
    )
    return "\n".join(lines)
