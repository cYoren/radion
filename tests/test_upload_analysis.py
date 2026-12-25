"""An uploaded study must be analysable on the host that received it.

The console drop zone stows the files it was given and queues a job. Before
this, that job asked for the study over DICOMweb, so on a standalone install
(no archive) the worker failed with a 401 and the study sat with no findings
for ever. These tests pin the source a queued upload resolves to, and that the
worker can actually read it.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest
from sqlalchemy import text

from radion.config import Settings
from radion.dicom.upload import ingest_uploaded_files
from radion.service import ServiceError, _contained_study_dir, open_source, process_job

pytestmark = pytest.mark.slow


def _zip_dir(path: Path) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for dicom in sorted(path.glob("*.dcm")):
            archive.write(dicom, arcname=dicom.name)
    return buffer.getvalue()


@pytest.fixture
def uploaded(settings: Settings, store, phantom_dir: Path) -> dict:
    # The phantom has one fixed study uid, and queueing is idempotent per study,
    # so a second run against the same test database would queue nothing. Clear
    # this study's jobs first: the test is about the payload written from now on.
    from radion.dicom.ingest import DirectorySource, load_study
    from radion.pipeline.orchestrator import build_study_context

    study_uid = build_study_context(load_study(DirectorySource(phantom_dir))).study_uid
    with store.conn() as connection:
        connection.execute(text("DELETE FROM jobs WHERE study_uid = :uid"), {"uid": study_uid})
    return ingest_uploaded_files(
        [("phantom.zip", _zip_dir(phantom_dir))],
        settings=settings,
        store=store,
        analyse_async=True,
    )


def _queued_job(store, study_uid: str) -> dict:
    """The job the console queued for this study, read straight from the table.

    Claiming would race with whatever else is pending in the shared test
    database, and this test is about the payload that was written.
    """
    with store.conn() as connection:
        row = connection.execute(
            text(
                "SELECT id::text, payload FROM jobs WHERE study_uid = :uid ORDER BY created_at DESC"
            ),
            {"uid": study_uid},
        ).mappings().first()
    assert row is not None, "an async upload must queue a job"
    return {"id": row["id"], "payload": row["payload"], "study_uid": study_uid}


def test_upload_queues_a_source_that_is_not_the_archive(uploaded: dict, store) -> None:
    assert uploaded["queued_job_id"], "an async upload must queue a job"
    payload = _queued_job(store, uploaded["study_uid"])["payload"]
    assert payload["source_kind"] == "study"
    assert payload["source_value"] == uploaded["study_uid"]


def test_study_source_resolves_to_the_local_stow_dir(
    uploaded: dict, settings: Settings
) -> None:
    source = open_source("study", uploaded["study_uid"], settings)
    expected = (settings.work_dir / "local_studies" / uploaded["study_uid"]).resolve()
    assert Path(str(source.root)).resolve() == expected


def test_studies_cannot_be_resolved_outside_their_directory(tmp_path: Path) -> None:
    # A study uid arrives from a URL path: it must not walk out of the directory
    # it is joined to and hand the analyser some other folder on the host.
    stow = tmp_path / "local_studies"
    (stow / "1.2.3").mkdir(parents=True)
    (tmp_path / "secret").mkdir()
    assert _contained_study_dir(stow, "1.2.3") == (stow / "1.2.3").resolve()
    assert _contained_study_dir(stow, "../secret") is None
    assert _contained_study_dir(stow, "..") is None
    assert _contained_study_dir(stow, "/etc") is None
    assert _contained_study_dir(stow, "missing") is None


def test_unknown_source_kind_is_refused(settings: Settings) -> None:
    with pytest.raises(ServiceError):
        open_source("carrier-pigeon", "1.2.3", settings)


def test_worker_analyses_an_uploaded_study_offline(
    uploaded: dict, settings: Settings, store
) -> None:
    job = _queued_job(store, uploaded["study_uid"])
    persisted = process_job(job, settings=settings, store=store)
    bundle_id = persisted.bundle_id
    assert bundle_id.startswith("bnd_")
    assert persisted.outcome in ("done", "partial", "failed")
    assert store.get_run(bundle_id) is not None
    assert store.get_study(uploaded["study_uid"]) is not None


def test_single_png_radiograph_upload_wraps_and_queues(settings: Settings, store) -> None:
    import numpy as np
    from PIL import Image

    image_path = Path(settings.work_dir) / "upload-source.png"
    image_path.parent.mkdir(parents=True, exist_ok=True)
    array = np.full((96, 80), 120, dtype=np.uint8)
    array[20:70, 10:35] = 40
    Image.fromarray(array).save(image_path)
    result = ingest_uploaded_files(
        [("chest.png", image_path.read_bytes())],
        settings=settings,
        store=store,
        analyse_async=True,
    )
    assert result["modality"] == "DX"
    assert result["body_region"] == "chest"
    assert result["data_class"] == "restricted"
    assert result["queued_job_id"]
    row = store.get_study(result["study_uid"])
    assert row is not None
    assert "chest.png" in (row.get("description") or "")
