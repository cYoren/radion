"""Batch import: fifty exams dropped in a folder must not need fifty clicks.

The exit test of package 1.1 is "50 exams copied into ``inbox/`` appear on the
worklist without a click", so these tests count studies and queued jobs in the
database, not just the watcher's report, and they pin the two properties that
make a watched folder safe to leave running: an entry that is still being
copied is not imported, and the same exam dropped twice is not two studies or
two jobs.
"""

from __future__ import annotations

import gzip
import io
import os
import struct
import zipfile
from pathlib import Path

import numpy as np
import pytest
from sqlalchemy import text

from radion.config import Settings
from radion.inbox import InboxWatcher


@pytest.fixture(autouse=True)
def clean_tables(store):
    with store.conn() as connection:
        connection.execute(text("DELETE FROM jobs"))
        connection.execute(text("DELETE FROM studies"))
    return store


@pytest.fixture
def inbox_settings(tmp_path: Path) -> Settings:
    return Settings(
        database_url=os.environ.get(
            "RADION_TEST_DATABASE_URL",
            "postgresql+psycopg://radion:radion@127.0.0.1:55432/radion_test",
        ),
        desktop_root=tmp_path / "desktop",
        inbox_dir=tmp_path / "inbox",
        artifacts_dir=tmp_path / "artifacts",
        work_dir=tmp_path / "work",
        ingest_dir=tmp_path / "inbox",
        # These tests are about importing, not about waiting; the settle window
        # has one test of its own.
        inbox_settle_s=0.0,
    )


def _studies(store) -> list[str]:
    with store.conn() as connection:
        rows = connection.execute(text("SELECT study_uid FROM studies")).all()
    return [str(row[0]) for row in rows]


def _jobs(store, *, status: str | None = None) -> list[dict]:
    query = "SELECT id::text, study_uid, status FROM jobs"
    params: dict = {}
    if status:
        query += " WHERE status = :status"
        params["status"] = status
    with store.conn() as connection:
        rows = connection.execute(text(query), params).mappings().all()
    return [dict(row) for row in rows]


def _zip_dir(path: Path) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for dicom in sorted(path.rglob("*.dcm")):
            archive.write(dicom, arcname=dicom.name)
    return buffer.getvalue()


@pytest.fixture
def exam(tmp_path: Path, synthetic_study):
    """A factory for one small, valid DICOM study in its own folder."""

    def _build(name: str, *, slices: int = 8) -> Path:
        # load_study refuses fewer than 8 instances as non-volumetric, so every
        # fixture here is a minimum-size, real volume.
        return synthetic_study("MR", slices, name=name)

    return _build


def test_three_exams_become_studies_and_queued_jobs_without_a_click(
    store, inbox_settings: Settings, exam, tmp_path: Path
) -> None:
    inbox = inbox_settings.inbox_dir
    inbox.mkdir(parents=True, exist_ok=True)
    expected = set()
    for name in ("exam-a", "exam-b", "exam-c"):
        source = exam(name)
        target = inbox / name
        target.mkdir()
        for dicom in source.glob("*.dcm"):
            (target / dicom.name).write_bytes(dicom.read_bytes())
        from pydicom import dcmread

        expected.add(str(dcmread(next(iter(sorted(target.glob("*.dcm"))))).StudyInstanceUID))

    outcome = InboxWatcher(store, inbox_settings).scan_once()

    assert outcome.entries_seen == 3
    assert set(outcome.studies_imported) == expected
    assert set(_studies(store)) == expected
    assert len(_jobs(store)) == 3
    assert {job["status"] for job in _jobs(store)} == {"pending"}
    assert {job["study_uid"] for job in _jobs(store)} == expected
    # The folder is finished with: what was imported left, nothing was deleted.
    assert sorted(p.name for p in (inbox / "imported").iterdir()) == [
        "exam-a",
        "exam-b",
        "exam-c",
    ]
    assert outcome.rejected == []


def test_one_folder_holding_many_exams_is_split_by_study(
    store, inbox_settings: Settings, exam
) -> None:
    """One folder per series and one folder per exam are both normal layouts."""
    inbox = inbox_settings.inbox_dir
    inbox.mkdir(parents=True, exist_ok=True)
    bundle = inbox / "cohort-2026-11-22"
    for name in ("a", "b", "c"):
        source = exam(f"nested-{name}")
        target = bundle / name / "series-1"
        target.mkdir(parents=True)
        for dicom in source.glob("*.dcm"):
            (target / dicom.name).write_bytes(dicom.read_bytes())

    outcome = InboxWatcher(store, inbox_settings).scan_once()

    assert outcome.entries_seen == 1
    assert len(outcome.studies_imported) == 3
    assert len(_studies(store)) == 3
    assert len(_jobs(store)) == 3
    assert (inbox / "imported" / "cohort-2026-11-22").is_dir()


def test_a_second_scan_adds_nothing(store, inbox_settings: Settings, exam) -> None:
    inbox = inbox_settings.inbox_dir
    inbox.mkdir(parents=True, exist_ok=True)
    source = exam("once")
    target = inbox / "once"
    target.mkdir()
    for dicom in source.glob("*.dcm"):
        (target / dicom.name).write_bytes(dicom.read_bytes())

    watcher = InboxWatcher(store, inbox_settings)
    first = watcher.scan_once()
    assert len(first.studies_imported) == 1

    second = watcher.scan_once()
    assert second.entries_seen == 0
    assert second.studies_imported == []
    assert len(_studies(store)) == 1
    assert len(_jobs(store)) == 1


def test_the_same_exam_dropped_again_is_not_a_second_study_or_job(
    store, inbox_settings: Settings, exam
) -> None:
    inbox = inbox_settings.inbox_dir
    inbox.mkdir(parents=True, exist_ok=True)
    source = exam("repeat")
    (inbox / "repeat.zip").write_bytes(_zip_dir(source))

    watcher = InboxWatcher(store, inbox_settings)
    first = watcher.scan_once()
    assert len(first.studies_imported) == 1
    assert len(first.jobs_queued) == 1

    # The same exam, zipped again: same StudyInstanceUID, different entry name.
    (inbox / "repeat-again.zip").write_bytes(_zip_dir(source))
    second = watcher.scan_once()

    assert second.studies_imported == []
    assert second.jobs_queued == []
    assert second.already_known == first.studies_imported
    assert len(_studies(store)) == 1
    assert len(_jobs(store)) == 1


def test_fifty_folders_import_in_one_scan(store, inbox_settings: Settings, exam) -> None:
    inbox = inbox_settings.inbox_dir
    inbox.mkdir(parents=True, exist_ok=True)
    expected = set()
    for index in range(50):
        source = exam(f"cohort-{index}")
        target = inbox / f"cohort-{index:02d}"
        target.mkdir()
        for dicom in source.glob("*.dcm"):
            (target / dicom.name).write_bytes(dicom.read_bytes())
        from pydicom import dcmread

        expected.add(str(dcmread(next(iter(sorted(target.glob("*.dcm"))))).StudyInstanceUID))

    outcome = InboxWatcher(store, inbox_settings).scan_once()

    assert outcome.entries_seen == 50
    assert len(outcome.studies_imported) == 50
    assert set(_studies(store)) == expected
    assert len(_jobs(store)) == 50
    assert len(_jobs(store, status="pending")) == 50
    assert sorted(p.name for p in (inbox / "imported").iterdir()) == sorted(
        f"cohort-{index:02d}" for index in range(50)
    )


def test_a_corrupt_zip_stays_in_place_with_its_reason(store, inbox_settings: Settings) -> None:
    inbox = inbox_settings.inbox_dir
    inbox.mkdir(parents=True, exist_ok=True)
    broken = inbox / "broken.zip"
    broken.write_bytes(b"PK\x03\x04 this is not a zip archive")

    outcome = InboxWatcher(store, inbox_settings).scan_once()

    assert outcome.entries_seen == 1
    assert outcome.studies_imported == []
    assert [name for name, _reason in outcome.rejected] == ["broken.zip"]
    reason = outcome.rejected[0][1]
    assert "zip" in reason.lower()
    assert broken.exists(), "a rejected entry must not be deleted or moved"
    assert _studies(store) == []
    assert _jobs(store) == []

    # Audited once, at warning level, so a reviewer can find the reason later.
    with store.conn() as connection:
        audited = connection.execute(
            text("SELECT detail FROM audit_log WHERE action = 'inbox_rejected'")
        ).all()
    assert any("broken.zip" in str(row[0]) for row in audited)


def test_an_empty_folder_is_reported_and_left_alone(
    store, inbox_settings: Settings
) -> None:
    inbox = inbox_settings.inbox_dir
    (inbox / "not-an-exam").mkdir(parents=True)
    (inbox / "not-an-exam" / "notes.txt").write_text("scan on monday", encoding="utf-8")

    outcome = InboxWatcher(store, inbox_settings).scan_once()

    assert [name for name, _ in outcome.rejected] == ["not-an-exam"]
    assert "no DICOM study" in outcome.rejected[0][1]
    assert (inbox / "not-an-exam").exists()


def test_a_folder_still_being_copied_waits_for_the_settle_window(
    store, inbox_settings: Settings, exam
) -> None:
    inbox = inbox_settings.inbox_dir
    inbox.mkdir(parents=True, exist_ok=True)
    source = exam("copying")
    target = inbox / "copying"
    target.mkdir()
    for dicom in source.glob("*.dcm"):
        (target / dicom.name).write_bytes(dicom.read_bytes())

    watcher = InboxWatcher(store, inbox_settings, settle_s=60.0)
    first = watcher.scan_once()
    assert first.settling == ["copying"]
    assert first.studies_imported == []
    assert _studies(store) == []

    # Nothing touches the entry for a minute: now it is as complete as it gets.
    old = os.path.getmtime(target) - 120
    for path in [target, *target.rglob("*")]:
        os.utime(path, (old, old))
    second = watcher.scan_once()
    assert second.studies_imported and not second.settling


def test_a_single_dcm_file_is_an_exam(
    store, inbox_settings: Settings, synthetic_study
) -> None:
    # A single file is a study when it is a planar radiograph: a lone CT or MR
    # slice is refused by ingest with the reason it always gives, and that is
    # the right answer, so the entry that proves "one file works" is a CR.
    source = synthetic_study("CR", 1, name="single-radiograph")
    inbox = inbox_settings.inbox_dir
    inbox.mkdir(parents=True, exist_ok=True)
    (inbox / "one-slice.dcm").write_bytes(next(source.glob("*.dcm")).read_bytes())

    outcome = InboxWatcher(store, inbox_settings).scan_once()

    assert len(outcome.studies_imported) == 1
    assert len(_jobs(store)) == 1


def _make_nifti1_bytes(arr_xyz: np.ndarray) -> bytes:
    """A minimal valid NIfTI-1 volume: mm units, sform set, gzipped."""
    nx, ny, nz = arr_xyz.shape
    spacing = (1.0, 1.0, 2.0)
    header = bytearray(352)
    struct.pack_into("<i", header, 0, 348)  # sizeof_hdr
    struct.pack_into("<8h", header, 40, 3, nx, ny, nz, 1, 1, 1, 1)  # dim
    struct.pack_into("<2h", header, 70, 16, 32)  # datatype=float32, bitpix=32
    struct.pack_into("<8f", header, 76, 1.0, *spacing, 0.0, 0.0, 0.0, 0.0)  # pixdim
    struct.pack_into("<f", header, 108, 352.0)  # vox_offset
    struct.pack_into("<2f", header, 112, 1.0, 0.0)  # scl_slope, scl_inter
    struct.pack_into("<B", header, 123, 2)  # xyzt_units = mm
    struct.pack_into("<2h", header, 252, 0, 1)  # qform_code, sform_code
    struct.pack_into("<4f", header, 280, spacing[0], 0.0, 0.0, -50.0)
    struct.pack_into("<4f", header, 296, 0.0, spacing[1], 0.0, -50.0)
    struct.pack_into("<4f", header, 312, 0.0, 0.0, spacing[2], -20.0)
    header[344:348] = b"n+1\x00"
    payload = bytes(header) + np.asarray(arr_xyz, dtype="<f4").tobytes(order="F")
    # mtime=0: a gzip header otherwise carries the current second, which makes
    # "the same bytes" depend on when the test ran (and would hide a container
    # hash behind luck rather than intent).
    return gzip.compress(payload, mtime=0)


def test_a_regzipped_nifti_volume_is_the_same_study(store, inbox_settings: Settings) -> None:
    """A re-compressed copy is the same volume, though not the same bytes.

    gzip stamps an mtime into the header and a different compression level
    changes the stream, so container bytes are not identity. The inbox hashes
    the decompressed payload: two containers, one study, no second job.
    """
    inbox = inbox_settings.inbox_dir
    volume = np.linspace(-800.0, 200.0, 16 * 16 * 12, dtype=np.float32).reshape((16, 16, 12))
    payload = gzip.decompress(_make_nifti1_bytes(volume))

    first_dir = inbox / "nifti-plain"
    first_dir.mkdir(parents=True)
    (first_dir / "brain.nii.gz").write_bytes(gzip.compress(payload, mtime=1_000_000))
    (first_dir / "modality.txt").write_text("MR\n", encoding="utf-8")

    watcher = InboxWatcher(store, inbox_settings)
    first = watcher.scan_once()
    assert len(first.studies_imported) == 1

    second_dir = inbox / "nifti-regzip"
    second_dir.mkdir()
    (second_dir / "brain-again.nii.gz").write_bytes(gzip.compress(payload, compresslevel=1, mtime=2_000_000))
    second = watcher.scan_once()

    assert second.studies_imported == []
    assert second.already_known == first.studies_imported
    assert len(_studies(store)) == 1


def test_a_nifti_folder_is_imported_and_not_imported_twice(
    store, inbox_settings: Settings
) -> None:
    inbox = inbox_settings.inbox_dir
    folder = inbox / "nifti-exam"
    folder.mkdir(parents=True)
    volume = np.linspace(-800.0, 200.0, 16 * 16 * 12, dtype=np.float32).reshape((16, 16, 12))
    (folder / "brain.nii.gz").write_bytes(_make_nifti1_bytes(volume))
    (folder / "modality.txt").write_text("MR\n", encoding="utf-8")

    watcher = InboxWatcher(store, inbox_settings)
    first = watcher.scan_once()
    assert len(first.studies_imported) == 1
    assert len(first.jobs_queued) == 1
    assert len(_jobs(store)) == 1

    # Same volume, dropped again under another name: identified by its bytes.
    again = inbox / "nifti-again"
    again.mkdir()
    (again / "brain-copy.nii.gz").write_bytes(_make_nifti1_bytes(volume))
    second = watcher.scan_once()

    assert second.studies_imported == []
    assert second.already_known == first.studies_imported
    assert len(_studies(store)) == 1
    assert len(_jobs(store)) == 1


def test_the_inbox_is_watched_on_a_desktop_install_and_not_on_a_server(
    tmp_path: Path,
) -> None:
    server = Settings(ingest_dir=tmp_path / "ingest")
    assert server.inbox_dir == tmp_path / "inbox"
    assert server.inbox_watching is False

    desktop = Settings(desktop_root=tmp_path / "desktop", ingest_dir=tmp_path / "ingest")
    assert desktop.inbox_dir == tmp_path / "desktop" / "inbox"
    assert desktop.inbox_watching is True

    explicit = Settings(desktop_root=tmp_path / "desktop", inbox_watch_enabled=False)
    assert explicit.inbox_watching is False
    overridden = Settings(ingest_dir=tmp_path / "ingest", inbox_dir=tmp_path / "elsewhere")
    assert overridden.inbox_dir == tmp_path / "elsewhere"


def test_the_worker_starts_the_inbox_watcher(monkeypatch, db_url: str, tmp_path: Path) -> None:
    """`radion worker` and `radion serve --with-worker` watch the inbox themselves."""
    import threading

    from radion import inbox as inbox_module
    from radion import worker as worker_module
    from radion.config import reset_settings_cache

    for key, value in (
        ("RADION_DATABASE_URL", db_url),
        ("RADION_DESKTOP_ROOT", str(tmp_path / "desktop")),
        ("RADION_INBOX_DIR", str(tmp_path / "inbox")),
        ("RADION_WORK_DIR", str(tmp_path / "work")),
        ("RADION_ARTIFACTS_DIR", str(tmp_path / "artifacts")),
        ("RADION_INBOX_WATCH_ENABLED", "1"),
    ):
        monkeypatch.setenv(key, value)

    started = threading.Event()

    class Spy:
        def __init__(self, store, settings, **_kwargs) -> None:
            self.settings = settings

        def run_forever(self, stop: threading.Event, **_kwargs) -> None:
            started.set()
            stop.wait(10)

    monkeypatch.setattr(inbox_module, "InboxWatcher", Spy)
    reset_settings_cache()
    try:
        thread = worker_module.start_background_worker("test-inbox")
        assert started.wait(10), "the worker must start the inbox watcher"
        worker_module.ask_stop()
        thread.join(20)
    finally:
        reset_settings_cache()


def test_doctor_shows_the_inbox_and_says_whether_it_is_watched(tmp_path: Path) -> None:
    from radion.doctor import OK, WARN, _check_inbox, _check_paths

    desktop = Settings(desktop_root=tmp_path / "desktop", inbox_dir=tmp_path / "inbox")
    assert "inbox" in [check.name for check in _check_paths(desktop)]
    watched = _check_inbox(desktop)
    assert watched.status == OK
    assert str(tmp_path / "inbox") in watched.detail

    server = Settings(ingest_dir=tmp_path / "ingest")
    assert _check_inbox(server).status == WARN
    assert "RADION_INBOX_WATCH_ENABLED" in _check_inbox(server).detail
