"""Default paths, per OS, pinned.

Two jobs: prove the Linux defaults are byte-identical to what ``deploy/``, the
Dockerfile and every packaged unit already rely on, and prove Windows and macOS
resolve to their own roots instead of ``C:\\var\\lib\\radion`` - resolved from a
named platform, so both are checked from any host.
"""

from __future__ import annotations

from pathlib import Path

from radion.config import Settings
from radion.platform import paths


def _as_host_path(value: str) -> str:
    r"""A POSIX string normalised the way this host's Path would normalise it.

    ``Path("/var/lib/radion")`` is ``\var\lib\radion`` on Windows, so a test
    that compares against the string only passes on the OS it was written on.
    """
    return str(Path(value))


def test_linux_defaults_are_unchanged():
    # Frozen: deploy/, docker-compose.yml and the packaged systemd unit name
    # these literally. A change here is a deployment change, not a refactor.
    assert str(paths.data_root("linux")) == _as_host_path("/var/lib/radion")
    assert str(paths.default_artifacts_dir("linux")) == _as_host_path("/var/lib/radion/artifacts")
    assert str(paths.default_ingest_dir("linux")) == _as_host_path("/data/inbox")
    assert str(paths.default_work_dir("linux")) == _as_host_path("/var/lib/radion/work")
    assert str(paths.default_packs_dir("linux")) == _as_host_path("/var/lib/radion/packs")
    assert str(paths.default_private_dir("linux")) == _as_host_path(
        "/var/lib/radion/bench-private"
    )
    assert str(paths.service_dir("linux")) == _as_host_path("/run/radion")


def test_windows_uses_local_app_data(monkeypatch):
    local_app_data = r"C:\Users\tester\AppData\Local"
    monkeypatch.setenv("LOCALAPPDATA", local_app_data)
    root = paths.data_root("win32")
    # Compared component-wise so the assertion holds from any host: a PosixPath
    # built from a Windows string is still the same shape on Linux CI.
    assert str(root).startswith(local_app_data)
    assert root.name == "radion"
    assert paths.default_artifacts_dir("win32") == root / "artifacts"
    assert paths.default_ingest_dir("win32") == root / "inbox"
    assert paths.default_work_dir("win32") == root / "work"
    assert paths.default_packs_dir("win32") == root / "packs"
    assert paths.default_private_dir("win32") == root / "bench-private"
    assert paths.service_dir("win32") == root / "run"


def test_windows_survives_an_empty_local_app_data(monkeypatch):
    # A service account can have no LOCALAPPDATA; the fallback must still be an
    # absolute path, never a relative one that would land in the working dir.
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    monkeypatch.setattr(paths, "_home", lambda: Path.home())
    root = paths.data_root("windows")
    assert root.is_absolute()
    assert root.name == "radion"


def test_macos_uses_application_support(monkeypatch, tmp_path):
    monkeypatch.setattr(paths, "_home", lambda: tmp_path)
    root = paths.data_root("darwin")
    assert root == tmp_path / "Library" / "Application Support" / "radion"
    assert paths.default_ingest_dir("darwin") == root / "inbox"


def test_no_platform_ever_resolves_under_var_lib_except_linux(monkeypatch, tmp_path):
    monkeypatch.setattr(paths, "_home", lambda: tmp_path)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "AppData" / "Local"))
    for system in ("win32", "darwin"):
        for value in (
            paths.default_artifacts_dir(system),
            paths.default_ingest_dir(system),
            paths.default_work_dir(system),
            paths.default_packs_dir(system),
        ):
            assert not str(value).startswith(_as_host_path("/var/lib/radion"))
            assert not str(value).startswith(_as_host_path("/data/inbox"))


def test_unknown_platform_falls_back_to_the_linux_layout():
    assert paths.current_system("freebsd14") == "linux"
    assert str(paths.data_root("freebsd14")) == _as_host_path("/var/lib/radion")


def test_resolve_reports_every_default():
    resolved = paths.resolve("linux")
    assert resolved.system == "linux"
    assert resolved.data_root == Path("/var/lib/radion")
    assert resolved.service == Path("/run/radion")


def test_settings_defaults_come_from_the_platform_module(monkeypatch):
    # Settings reads the same module, so a deployment only has to override it
    # once (via RADION_* ) rather than per file that names a path.
    for name in (
        "RADION_ARTIFACTS_DIR",
        "RADION_INGEST_DIR",
        "RADION_WORK_DIR",
        "RADION_BENCH_PACKS_DIR",
        "RADION_BENCH_PRIVATE_DIR",
    ):
        monkeypatch.delenv(name, raising=False)
    settings = Settings(_env_file=None)
    system = paths.current_system()
    assert settings.artifacts_dir == paths.default_artifacts_dir(system)
    assert settings.ingest_dir == paths.default_ingest_dir(system)
    assert settings.work_dir == paths.default_work_dir(system)
    assert settings.bench_packs_dir == paths.default_packs_dir(system)
    assert settings.bench_private_dir == paths.default_private_dir(system)


def test_environment_variable_still_wins(monkeypatch, tmp_path):
    monkeypatch.setenv("RADION_ARTIFACTS_DIR", str(tmp_path / "a"))
    monkeypatch.setenv("RADION_INGEST_DIR", str(tmp_path / "i"))
    settings = Settings()
    assert settings.artifacts_dir == tmp_path / "a"
    assert settings.ingest_dir == tmp_path / "i"
