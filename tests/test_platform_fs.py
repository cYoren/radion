"""Filesystem differences, and the two that bite on Windows.

Both are tested without Windows: the retry is exercised by making
``os.replace`` raise what Windows raises, and the long-path prefix by asking
the function what it would do (it is a documented no-op off Windows).
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from radion.platform import fs


def test_atomic_replace_moves_the_file(tmp_path):
    src = tmp_path / "payload.tmp"
    dst = tmp_path / "payload.npz"
    src.write_bytes(b"mask")
    fs.atomic_replace(src, dst)
    assert dst.read_bytes() == b"mask"
    assert not src.exists()


def test_atomic_replace_overwrites_an_existing_file(tmp_path):
    src = tmp_path / "new.tmp"
    dst = tmp_path / "same.npz"
    src.write_bytes(b"new")
    dst.write_bytes(b"old")
    fs.atomic_replace(src, dst)
    assert dst.read_bytes() == b"new"


def test_the_retry_loop_outlasts_a_short_windows_lock(tmp_path):
    """The Windows failure: the destination is held open by Defender or a viewer.

    A single ``os.replace`` raises; the retry must outlast a short lock and then
    succeed, which is the difference between a crashed worker and a no-op.
    """
    real_replace = os.replace
    calls: list[int] = []

    def flaky_replace(src, dst):
        calls.append(1)
        if len(calls) < 3:
            raise PermissionError(13, "The process cannot access the file", str(dst))
        return real_replace(src, dst)

    src = tmp_path / "mask.tmp"
    dst = tmp_path / "mask.npz"
    src.write_bytes(b"mask")
    fs._replace_with_retry(flaky_replace, src, dst, attempts=5, base_delay=0.001)
    assert len(calls) == 3
    assert dst.read_bytes() == b"mask"


def test_the_retry_loop_gives_up_with_the_real_error(tmp_path):
    def always_locked(src, dst):
        raise PermissionError(13, "The process cannot access the file", str(dst))

    src = tmp_path / "mask.tmp"
    src.write_bytes(b"mask")
    with pytest.raises(PermissionError):
        fs._replace_with_retry(always_locked, src, tmp_path / "mask.npz", attempts=2, base_delay=0.001)


def test_a_lost_race_is_success_not_failure(tmp_path):
    # Another worker already renamed its copy into place: the content is there,
    # and failing the caller would be a false alarm.
    dst = tmp_path / "mask.npz"
    dst.write_bytes(b"mask")

    def already_moved(src, _dst):
        raise FileNotFoundError(2, "No such file", str(src))

    fs._replace_with_retry(already_moved, tmp_path / "gone.tmp", dst, attempts=2)


def test_posix_makes_exactly_one_attempt(tmp_path, monkeypatch):
    """Linux is unchanged: no retry loop, no delay, the error as it happens."""
    calls: list[int] = []

    def locked(src, dst):
        calls.append(1)
        raise PermissionError(13, "The process cannot access the file", str(dst))

    src = tmp_path / "mask.tmp"
    src.write_bytes(b"mask")
    monkeypatch.setattr(os, "replace", locked)
    if os.name == "nt":
        pytest.skip("Windows is the platform that retries")
    with pytest.raises(PermissionError):
        fs.atomic_replace(src, tmp_path / "mask.npz")
    assert len(calls) == 1


def test_replacement_attempts_is_five_on_windows_only(monkeypatch):
    assert fs._replacement_attempts() == (5 if os.name == "nt" else 1)
    monkeypatch.setattr(fs.os, "name", "nt")
    assert fs._replacement_attempts() == 5


def test_long_path_is_a_no_op_off_windows():
    if os.name == "nt":
        pytest.skip("Windows behaviour is asserted below")
    assert fs.long_path("relative/dir") == Path("relative/dir")
    assert fs.long_path("/tmp/absolute") == Path("/tmp/absolute")


def test_long_path_prefixes_an_absolute_windows_path(monkeypatch):
    monkeypatch.setattr(fs.os, "name", "nt")
    monkeypatch.setattr(fs.os.path, "abspath", lambda value: r"C:\deep\dir")
    assert str(fs.long_path(r"C:\deep\dir")) == r"\\?\C:\deep\dir"
    # An UNC share needs the UNC form, not a drive prefix.
    monkeypatch.setattr(fs.os.path, "abspath", lambda value: r"\\server\share\dir")
    assert str(fs.long_path(r"\\server\share\dir")) == r"\\?\UNC\server\share\dir"
    # Already prefixed: idempotent.
    monkeypatch.setattr(fs.os.path, "abspath", lambda value: r"\\?\C:\deep")
    assert str(fs.long_path(r"\\?\C:\deep")) == r"\\?\C:\deep"


def test_case_sensitivity_is_measured_not_assumed(tmp_path):
    """Checked against an independent probe, not against an assumption.

    Linux is case-sensitive, macOS is not by default and Windows volumes can be
    either, so the assertion is "the function agrees with the filesystem", which
    holds on all three.
    """
    result = fs.is_case_insensitive(tmp_path)
    assert isinstance(result, bool)

    (tmp_path / "CaseProbe.txt").write_text("x", encoding="utf-8")
    independently = (tmp_path / "caseprobe.txt").exists()
    assert result is independently
    # The probe the function wrote left nothing behind.
    assert sorted(entry.name for entry in tmp_path.iterdir()) == ["CaseProbe.txt"]


def test_case_sensitivity_says_none_when_it_cannot_measure(tmp_path):
    unwritable = tmp_path / "not-a-dir"
    unwritable.write_text("x", encoding="utf-8")
    assert fs.is_case_insensitive(unwritable) is None


def test_long_paths_enabled_is_none_off_windows():
    if os.name == "nt":
        # Windows does have a policy to report; on 11 it is normally on.
        assert fs.long_paths_enabled() in (True, False, None)
        pytest.skip("Windows reports a real policy value")
    assert fs.long_paths_enabled() is None
