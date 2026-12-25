"""One command, one workstation: `radion serve --with-worker`.

A radiologist should not have to run a second process to get findings. These
tests run the in-process worker for real against Postgres, which is the only way
to know that the thread claims jobs and shuts down.
"""

from __future__ import annotations

import io
import time
import zipfile
from pathlib import Path

import pytest
from sqlalchemy import text

from radion import worker as worker_module
from radion.config import Settings
from radion.dicom.upload import ingest_uploaded_files

pytestmark = [pytest.mark.integration, pytest.mark.postgres, pytest.mark.slow]


def _zip_dir(path: Path) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for dicom in sorted(path.glob("*.dcm")):
            archive.write(dicom, arcname=dicom.name)
    return buffer.getvalue()


@pytest.fixture
def worker_env(monkeypatch, settings: Settings) -> Settings:
    """Point the worker's own `get_settings()` at this test's databases and dirs."""
    monkeypatch.setenv("RADION_DATABASE_URL", settings.database_url)
    monkeypatch.setenv("RADION_ARTIFACTS_DIR", str(settings.artifacts_dir))
    monkeypatch.setenv("RADION_WORK_DIR", str(settings.work_dir))
    monkeypatch.setenv("RADION_INGEST_DIR", str(settings.ingest_dir))
    # A workstation runs without an archive (the desktop launcher clears it), so
    # nothing is STOWed; an unreachable archive would make the job "partial".
    monkeypatch.setenv("RADION_DICOMWEB_URL", "")
    return settings


def test_in_process_worker_analyses_an_upload_without_a_second_process(
    worker_env: Settings, store, phantom_dir: Path
) -> None:
    # The phantom always has the same study uid and queueing is idempotent per
    # study, so clear this study's jobs: this test is about the new one.
    uploaded = ingest_uploaded_files(
        [("phantom.zip", _zip_dir(phantom_dir))],
        settings=worker_env,
        store=store,
        analyse_async=True,
    )
    assert uploaded["queued_job_id"], "the upload must queue a job for the worker"

    thread = worker_module.start_background_worker()
    try:
        deadline = time.monotonic() + 300
        status = None
        while time.monotonic() < deadline:
            with store.conn() as connection:
                status = connection.execute(
                    text("SELECT status FROM jobs WHERE id = :id"),
                    {"id": uploaded["queued_job_id"]},
                ).scalar()
            if status in ("done", "failed"):
                break
            time.sleep(0.5)
        assert status == "done", f"job ended as {status}"
        assert store.get_study(uploaded["study_uid"]) is not None
    finally:
        worker_module.ask_stop()
        thread.join(timeout=30)
        assert not thread.is_alive(), "the in-process worker must stop when asked"


def test_the_worker_loop_can_be_restarted(worker_env: Settings) -> None:
    # `ask_stop` sets a module flag; starting again has to clear it, or the second
    # `serve --with-worker` in one process would exit immediately.
    worker_module.ask_stop()
    thread = worker_module.start_background_worker()
    try:
        assert thread.is_alive()
    finally:
        worker_module.ask_stop()
        thread.join(timeout=30)
