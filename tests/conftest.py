"""Shared fixtures.

Design notes:

* The phantom is generated once per session into a temp directory. It is
  deterministic, so tests can assert against exact ground truth rather than
  smoke-testing.
* Database-backed tests are opt-in via ``RADION_TEST_DATABASE_URL`` and skip
  cleanly when no Postgres is reachable. Unit tests never require Docker.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from radion.config import Settings
from radion.dicom.classify import classify
from radion.dicom.ingest import DirectorySource, StudyBundle, load_study
from radion.domain.study import StudyContext, StudyMeta
from radion.synthetic.phantom import PhantomTruth, build_volume, generate
from radion.tools.base import ToolContext
from radion.tools.registry import ToolRegistry, get_registry

# Starlette's TestClient calls itself "testserver". tests/test_origin_guard.py
# clears this and checks the names a real install answers to.
os.environ["RADION_ALLOWED_HOSTS"] = "testserver"


@pytest.fixture(scope="session")
def phantom_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("phantom")
    generate(root, variant="nodules", seed=20261025)
    return root


@pytest.fixture(scope="session")
def phantom_truth(phantom_dir: Path) -> PhantomTruth:

    # Re-derive truth deterministically instead of re-reading DICOM.
    volume, truth = build_volume("nodules", 20261025)
    del volume
    return truth


@pytest.fixture(scope="session")
def emphysema_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("phantom-emphysema")
    generate(root, variant="emphysema", seed=7)
    return root


@pytest.fixture(scope="session")
def healthy_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("phantom-healthy")
    generate(root, variant="healthy", seed=11)
    return root


@pytest.fixture(scope="session")
def study_bundle(phantom_dir: Path) -> StudyBundle:
    return load_study(DirectorySource(phantom_dir))


@pytest.fixture(scope="session")
def study_context(study_bundle: StudyBundle) -> StudyContext:
    return StudyContext(
        meta=StudyMeta(
            study_uid=study_bundle.study_uid,
            study_description=study_bundle.study_description,
            series=study_bundle.series,
        ),
        classification=classify(study_bundle),
    )


@pytest.fixture(scope="session")
def volume(study_bundle: StudyBundle):
    return next(iter(study_bundle.volumes.values()))


@pytest.fixture
def tool_ctx(study_context: StudyContext, volume) -> ToolContext:
    return ToolContext(
        study=study_context,
        series=volume.series,
        volume=volume.array,
        geometry=volume.geometry,
        instances=volume.instances,
        run_id="test-run",
    )


@pytest.fixture(scope="session")
def registry() -> ToolRegistry:
    return get_registry(reload=True)


@pytest.fixture(scope="session")
def conformance_findings(registry, study_context, volume) -> dict[str, list]:
    """The conformance suite, run once per session, keyed by tool id.

    Two test modules judge the same result (the adapter contract and the
    conformance suite itself), and each adapter run is expensive. Running it once
    here means `tests/test_tools.py` and `tests/test_conformance.py` check the
    same findings instead of silently drifting apart.
    """
    from radion.tools.conformance import run_conformance

    ctx = ToolContext(
        study=study_context,
        series=volume.series,
        volume=volume.array,
        geometry=volume.geometry,
        instances=volume.instances,
        run_id="conformance",
    )
    return {
        entry.manifest.id: run_conformance(entry.adapter_cls, study_context, ctx)
        for entry in registry.all()
    }


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        database_url=os.environ.get(
            "RADION_TEST_DATABASE_URL",
            "postgresql+psycopg://radion:radion@127.0.0.1:55432/radion_test",
        ),
        artifacts_dir=tmp_path / "artifacts",
        work_dir=tmp_path / "work",
        ingest_dir=tmp_path,
        export_dicom=True,
    )


@pytest.fixture
def artifacts(settings: Settings):
    from radion.storage.artifacts import ArtifactStore

    return ArtifactStore(settings.artifacts_dir)


def _ensure_database(url: str) -> None:
    """Create the test database if it is missing.

    Connecting to the maintenance database and creating the target is the only
    portable way to make `pytest` work against a fresh Postgres (compose or
    otherwise) without a manual setup step.
    """
    from sqlalchemy import create_engine, text

    database = url.rsplit("/", 1)[-1]
    maintenance = url.rsplit("/", 1)[0] + "/postgres"
    try:
        engine = create_engine(maintenance, isolation_level="AUTOCOMMIT", pool_pre_ping=True)
        with engine.connect() as connection:
            exists = connection.execute(
                text("SELECT 1 FROM pg_database WHERE datname = :name"), {"name": database}
            ).first()
            if not exists:
                connection.execute(text(f'CREATE DATABASE "{database}"'))
        engine.dispose()
    except Exception as exc:  # noqa: BLE001 - fall through to the skip in the fixture
        raise RuntimeError(f"cannot ensure test database {database}: {exc}") from exc


@pytest.fixture(scope="session")
def db_url() -> str:
    url = os.environ.get(
        "RADION_TEST_DATABASE_URL",
        "postgresql+psycopg://radion:radion@127.0.0.1:55432/radion_test",
    )
    if "test" not in url.split("/")[-1]:
        pytest.skip("refusing to run destructive tests against a non-test database")
    try:
        _ensure_database(url)
    except Exception:  # noqa: BLE001
        pytest.skip(f"postgres not reachable at {url.split('@')[-1]}")
    return url


@pytest.fixture
def store(db_url: str):
    from radion.storage.db import Store

    store = Store(db_url)
    if not store.healthy():
        pytest.skip(f"postgres not reachable at {db_url.split('@')[-1]}")
    store.migrate()
    return store


@dataclass(frozen=True)
class AnalysisRun:
    """One analysed phantom, with the stores the harness needs to reuse it."""

    bundle: object
    artifacts_dir: Path
    work_dir: Path


@pytest.fixture(scope="session")
def analysis_run(phantom_dir, tmp_path_factory) -> AnalysisRun:
    from radion.pipeline.orchestrator import analyse

    settings = Settings(
        artifacts_dir=tmp_path_factory.mktemp("shared-artifacts"),
        work_dir=tmp_path_factory.mktemp("shared-work"),
        ingest_dir=phantom_dir,
    )
    result = analyse(DirectorySource(phantom_dir), settings)
    return AnalysisRun(result.bundle, settings.artifacts_dir, settings.work_dir)


@pytest.fixture(scope="session")
def analysis_bundle(analysis_run: AnalysisRun):
    return analysis_run.bundle


@pytest.fixture
def blank_volume():
    """A small synthetic volume for tests that do not need the phantom."""

    def _make(shape=(20, 64, 64), hu=-900.0):
        return np.full(shape, hu, dtype=np.float32)

    return _make


@pytest.fixture
def synthetic_study(tmp_path):
    """Build a tiny study of an arbitrary modality.

    Used to prove what happens for modalities this build does not analyse: the
    answer must be an explicit, honest message, never an empty "normal" report.
    """
    import numpy as np
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import (
        DigitalXRayImageStorageForPresentation,
        ExplicitVRLittleEndian,
        MRImageStorage,
        UltrasoundImageStorage,
        generate_uid,
    )

    sop_classes = {
        "MR": MRImageStorage,
        "CR": DigitalXRayImageStorageForPresentation,
        "US": UltrasoundImageStorage,
    }

    def _build(modality: str, slices: int, name: str | None = None):
        from pathlib import Path

        root = Path(tmp_path) / (name or modality.lower())
        root.mkdir(parents=True, exist_ok=True)
        study_uid, series_uid = generate_uid(), generate_uid()
        sop_class = sop_classes[modality]
        for index in range(slices):
            meta = FileMetaDataset()
            meta.MediaStorageSOPClassUID = sop_class
            meta.MediaStorageSOPInstanceUID = generate_uid()
            meta.TransferSyntaxUID = ExplicitVRLittleEndian
            dataset = FileDataset(str(root / f"{index}.dcm"), {}, file_meta=meta, preamble=b"\0" * 128)
            dataset.SOPClassUID = sop_class
            dataset.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
            dataset.StudyInstanceUID = study_uid
            dataset.SeriesInstanceUID = series_uid
            planar = modality in ("CR", "DX")
            if not planar:  # real radiographs carry no patient-space geometry
                dataset.FrameOfReferenceUID = generate_uid()
            dataset.Modality = modality
            dataset.InstanceNumber = index + 1
            dataset.SeriesNumber = 1
            dataset.Rows = dataset.Columns = 64
            if planar:
                dataset.ImagerPixelSpacing = [0.7, 0.7]
                dataset.ViewPosition = "PA"
            else:
                dataset.PixelSpacing = [1.0, 1.0]
                dataset.SliceThickness = 3.0
                dataset.SpacingBetweenSlices = 3.0
                dataset.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
                dataset.ImagePositionPatient = [0.0, 0.0, float(index * 3)]
            dataset.SamplesPerPixel = 1
            dataset.PhotometricInterpretation = "MONOCHROME2"
            dataset.BitsAllocated = 16
            dataset.BitsStored = 16
            dataset.HighBit = 15
            dataset.PixelRepresentation = 0
            dataset.BodyPartExamined = "CHEST"
            dataset.SeriesDescription = f"{modality} chest"
            dataset.PixelData = np.full((64, 64), 500, dtype=np.uint16).tobytes()
            dataset.save_as(dataset.filename, enforce_file_format=True)
        return root

    return _build
