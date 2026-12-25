"""Release integrity: review gate, study identity, outcome honesty.

Regression tests for issues #15 (unreviewed results released as final SR),
#17 (wrong-study metadata, unverified sources, silent partial ingest, stale
bundles) and #18 (outcome and provenance honesty). None of them needs Postgres
or an archive: the store and the DICOMweb client are in-memory fakes, so no
real PACS is ever contacted.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from pydicom import dcmread

from radion.config import Settings
from radion.dicom.ingest import (
    DirectorySource,
    IngestError,
    check_instance_identity,
    load_study,
)
from radion.domain.enums import RunStatus
from radion.export.dicom_objects import ReleaseSignoff, export_evidence
from radion.pipeline.orchestrator import PipelineError, analyse, content_key
from radion.storage.artifacts import ArtifactStore

pytestmark = pytest.mark.slow


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class FakeStore:
    """The Store methods analyse_and_persist and release_for touch."""

    def __init__(self, report: dict | None = None) -> None:
        self.report = report
        self.runs: dict[str, dict] = {}
        self.audits: list[dict] = []

    def upsert_study(self, payload: dict) -> None:
        pass

    def save_run(self, **row) -> str:
        previous = self.runs.get(row["bundle_id"])
        self.runs[row["bundle_id"]] = row
        if previous is None:
            return "inserted"
        return "unchanged" if previous["evidence_digest"] == row["evidence_digest"] else "replaced"

    def touch_study_analyzed(self, study_uid: str) -> None:
        pass

    def audit(self, *, action: str, study_uid=None, detail=None, success=True, actor=None) -> None:
        self.audits.append({"action": action, "detail": detail or {}, "success": success})

    def get_study_report(self, study_uid: str) -> dict | None:
        return self.report

    def actions(self) -> dict[str, bool]:
        return {a["action"]: a["success"] for a in self.audits}


class FakeArchive:
    """A DICOMweb client double: records STOW calls, fails on demand."""

    stored: list[tuple[str, int]] = []
    fail_source = False
    fail_overlays = False

    def __init__(self, *args, **kwargs) -> None:
        pass

    def store(self, study_uid, datasets) -> None:
        modalities = {str(getattr(ds, "Modality", "")) for ds in datasets}
        overlay = bool(modalities & {"SEG", "SR"})
        if (overlay and FakeArchive.fail_overlays) or (not overlay and FakeArchive.fail_source):
            raise ConnectionError("archive down")
        FakeArchive.stored.append(("overlay" if overlay else "source", len(datasets)))

    def close(self) -> None:
        pass


@pytest.fixture
def archive(monkeypatch):
    import radion.service as service

    FakeArchive.stored = []
    FakeArchive.fail_source = False
    FakeArchive.fail_overlays = False
    monkeypatch.setattr(service, "DicomwebClient", FakeArchive)
    return FakeArchive


@pytest.fixture
def settings(phantom_dir, tmp_path) -> Settings:
    return Settings(
        artifacts_dir=tmp_path / "artifacts",
        work_dir=tmp_path / "work",
        ingest_dir=phantom_dir,
        dicomweb_url="http://archive.invalid/dicom-web",
        llm_enabled=False,
    )


def _instance_uids(source: DirectorySource) -> list[str]:
    return sorted(source._index[list(source._index)[0]].keys())


def _export(bundle, phantom_dir, artifacts_dir, out_dir, release=None):
    source = DirectorySource(phantom_dir)
    return export_evidence(
        bundle,
        read_instance=source.read_instance,
        instance_uids=_instance_uids(source),
        artifacts=ArtifactStore(artifacts_dir),
        out_dir=out_dir,
        release=release,
    )


def _signoff(bundle, reviewer="Ana Lima") -> ReleaseSignoff:
    return ReleaseSignoff(
        reviewer=reviewer,
        bundle_id=bundle.bundle_id,
        evidence_digest=bundle.evidence_digest,
        version=3,
    )


# ---------------------------------------------------------------------------
# #15 review gate
# ---------------------------------------------------------------------------


def test_unreviewed_export_writes_a_preliminary_unverified_sr(analysis_run, phantom_dir, tmp_path):
    result = _export(analysis_run.bundle, phantom_dir, analysis_run.artifacts_dir, tmp_path)
    assert result.sr_path is not None
    assert result.final is False
    sr = dcmread(result.sr_path)
    assert sr.PreliminaryFlag == "PRELIMINARY"
    assert sr.VerificationFlag == "UNVERIFIED"
    assert "VerifyingObserverSequence" not in sr
    assert sr.SeriesDescription.startswith("PRELIMINARY")


def test_signed_result_writes_a_final_sr_naming_the_reviewer(analysis_run, phantom_dir, tmp_path):
    bundle = analysis_run.bundle
    result = _export(bundle, phantom_dir, analysis_run.artifacts_dir, tmp_path, _signoff(bundle))
    assert result.final is True
    sr = dcmread(result.sr_path)
    assert sr.PreliminaryFlag == "FINAL"
    assert sr.VerificationFlag == "VERIFIED"
    assert str(sr.VerifyingObserverSequence[0].VerifyingObserverName) == "Lima^Ana"


def test_a_signoff_for_another_result_does_not_release_this_one(analysis_run, phantom_dir, tmp_path):
    bundle = analysis_run.bundle
    other = ReleaseSignoff(reviewer="Ana Lima", bundle_id="bnd_other", evidence_digest="x", version=1)
    result = _export(bundle, phantom_dir, analysis_run.artifacts_dir, tmp_path, other)
    assert result.final is False
    assert dcmread(result.sr_path).PreliminaryFlag == "PRELIMINARY"


def test_release_for_binds_to_the_exact_bundle_and_digest(analysis_run):
    from radion.service import release_for

    bundle = analysis_run.bundle
    signed = {
        "status": "signed",
        "signed_by": "Ana Lima",
        "signed_bundle_id": bundle.bundle_id,
        "signed_digest": bundle.evidence_digest,
        "version": 4,
    }
    settings = Settings()
    release = release_for(FakeStore(signed), bundle, settings)
    assert release is not None and release.reviewer == "Ana Lima" and release.version == 4

    assert release_for(FakeStore({**signed, "status": "draft"}), bundle, settings) is None
    assert release_for(FakeStore({**signed, "signed_digest": "sha256:old"}), bundle, settings) is None
    assert release_for(FakeStore({**signed, "signed_bundle_id": "bnd_old"}), bundle, settings) is None
    assert release_for(FakeStore({**signed, "signed_by": " "}), bundle, settings) is None
    assert release_for(FakeStore(None), bundle, settings) is None


def test_automatic_analysis_never_puts_a_final_sr_in_the_archive(settings, phantom_dir, archive):
    from radion.service import analyse_and_persist

    store = FakeStore()
    persisted = analyse_and_persist(
        DirectorySource(phantom_dir), settings=settings, store=store, stow=True
    )
    assert persisted.export is not None and persisted.export.sr_path is not None
    assert persisted.export.final is False
    assert dcmread(persisted.export.sr_path).PreliminaryFlag == "PRELIMINARY"
    assert ("overlay", len(persisted.export.seg_paths) + 1) in archive.stored
    stow = next(a for a in store.audits if a["action"] == "stow")
    assert stow["detail"]["sr_state"] == "preliminary"


def test_archive_down_for_overlays_is_a_partial_outcome_naming_the_failure(
    settings, phantom_dir, archive
):
    from radion.service import analyse_and_persist

    archive.fail_overlays = True
    store = FakeStore()
    persisted = analyse_and_persist(
        DirectorySource(phantom_dir), settings=settings, store=store, stow=True
    )
    assert persisted.outcome == "partial"
    assert any("SEG/SR not stored" in p and "archive down" in p for p in persisted.problems)
    assert store.actions()["stow_failed"] is False


def test_source_stow_failure_stops_the_overlays(settings, phantom_dir, archive):
    from radion.service import analyse_and_persist

    archive.fail_source = True
    store = FakeStore()
    persisted = analyse_and_persist(
        DirectorySource(phantom_dir), settings=settings, store=store, stow=True
    )
    assert persisted.outcome == "partial"
    assert not [kind for kind, _ in archive.stored if kind == "overlay"]
    assert store.actions()["stow_skipped"] is False
    assert persisted.exported_series == []


def test_export_uids_are_stable_across_retries(analysis_run, phantom_dir, tmp_path):
    """#18: a retried job writes the same SOP UIDs, so the archive deduplicates."""
    bundle = analysis_run.bundle
    first = _export(bundle, phantom_dir, analysis_run.artifacts_dir, tmp_path / "a")
    second = _export(bundle, phantom_dir, analysis_run.artifacts_dir, tmp_path / "b")
    assert first.sr_instance_uid == second.sr_instance_uid
    assert [p.name for p in first.seg_paths] == [p.name for p in second.seg_paths]
    signed = _export(bundle, phantom_dir, analysis_run.artifacts_dir, tmp_path / "c", _signoff(bundle))
    # A signed SR is a different object from the preliminary one.
    assert signed.sr_instance_uid != first.sr_instance_uid


# ---------------------------------------------------------------------------
# #17 study identity and freshness
# ---------------------------------------------------------------------------


def test_content_key_changes_with_pixels_task_and_tool_inputs(study_context):
    base = dict(pixel_digest="sha256:a", clinical_task=None, tool_inputs={"t": {"parameters": {"x": 1}}})
    key = content_key(study_context, {"t": "1.0"}, **base)
    assert key == content_key(study_context, {"t": "1.0"}, **base)
    assert key != content_key(study_context, {"t": "1.0"}, **{**base, "pixel_digest": "sha256:b"})
    assert key != content_key(study_context, {"t": "1.0"}, **{**base, "clinical_task": "nodules"})
    assert key != content_key(
        study_context, {"t": "1.0"}, **{**base, "tool_inputs": {"t": {"parameters": {"x": 2}}}}
    )


def test_evidence_digest_ignores_timing_but_not_findings(analysis_bundle):
    from radion.domain.evidence import utcnow

    later = analysis_bundle.model_copy(update={"created_at": utcnow()})
    assert later.evidence_digest == analysis_bundle.evidence_digest
    fewer = analysis_bundle.model_copy(update={"findings": analysis_bundle.findings[1:]})
    assert fewer.evidence_digest != analysis_bundle.evidence_digest


def test_a_retrieved_object_from_another_study_is_refused(phantom_dir):
    source = DirectorySource(phantom_dir)
    series_uid = list(source._index)[0]
    sop_uid = next(iter(source._index[series_uid]))
    ds = source.read_instance(series_uid, sop_uid)
    check_instance_identity(ds, source.study_uid, series_uid, sop_uid)
    with pytest.raises(IngestError, match="study"):
        check_instance_identity(ds, "1.2.3.other", series_uid, sop_uid)
    with pytest.raises(IngestError, match="instance"):
        check_instance_identity(ds, source.study_uid, series_uid, "1.2.3.4")


def test_dicomweb_metadata_comes_from_this_study_only():
    """Two studies in the archive: the other one's date must not be borrowed."""
    from radion.dicom.ingest import DicomwebSource

    class Client:
        def query_studies(self, limit=50, *, study_uid=None):
            # An archive that ignores the filter and returns its first study.
            return [{"0020000D": {"vr": "UI", "Value": ["9.9.9"]},
                     "00080020": {"vr": "DA", "Value": ["19990101"]},
                     "00081030": {"vr": "LO", "Value": ["other patient"]}}]

    source = object.__new__(DicomwebSource)
    source.client = Client()
    source.study_uid = "1.2.3"
    source._series = []
    source._instance_cache = {}
    study = load_study(source)
    assert study.study_date is None
    assert study.study_description is None
    assert any("no study-level metadata" in w for w in study.warnings)


@pytest.fixture
def phantom_copy(phantom_dir, tmp_path) -> Path:
    target = tmp_path / "study"
    shutil.copytree(phantom_dir, target)
    return target


def test_unreadable_and_conflicting_files_are_reported_not_dropped(phantom_copy):
    files = sorted(p for p in phantom_copy.rglob("*") if p.is_file() and p.suffix == ".dcm")
    (phantom_copy / "broken.dcm").write_bytes(b"not really dicom at all")
    (phantom_copy / "README.txt").write_text("ignore me")
    conflict = phantom_copy / "conflict.dcm"
    ds = dcmread(files[0])
    ds.PatientComments = "edited copy"
    ds.save_as(conflict)
    source = DirectorySource(phantom_copy)
    joined = " | ".join(source.problems)
    assert "broken.dcm" in joined
    assert "different content" in joined
    assert "README" not in joined
    assert load_study(source).is_partial


def test_identical_duplicate_files_are_harmless(phantom_copy):
    first = sorted(p for p in phantom_copy.rglob("*.dcm"))[0]
    shutil.copy(first, phantom_copy / "copy-of-first.dcm")
    assert DirectorySource(phantom_copy).problems == []


def test_series_past_the_cap_are_listed_as_dropped(phantom_dir):
    study = load_study(DirectorySource(phantom_dir), max_series=0)
    assert study.is_partial
    assert all("series limit" in note for note in study.dropped)


def test_a_partial_study_is_refused_for_analysis_unless_allowed(phantom_copy, tmp_path):
    (phantom_copy / "broken.dcm").write_bytes(b"truncated")
    settings = Settings(
        artifacts_dir=tmp_path / "a", work_dir=tmp_path / "w", ingest_dir=phantom_copy
    )
    with pytest.raises(PipelineError, match="broken.dcm"):
        analyse(DirectorySource(phantom_copy), settings)

    allowed = settings.model_copy(update={"ingest_allow_partial": True})
    result = analyse(DirectorySource(phantom_copy), allowed)
    assert result.dropped
    limitations = " ".join(result.bundle.report.limitations)
    assert "broken.dcm" in limitations


def test_a_folder_holding_another_study_is_refused(phantom_dir, tmp_path):
    from radion.service import ServiceError, _resolve_study_source

    settings = Settings(work_dir=tmp_path / "work", ingest_dir=tmp_path / "ingest")
    wrong = settings.work_dir / "local_studies" / "1.2.826.0.1.9999"
    shutil.copytree(phantom_dir, wrong)
    with pytest.raises(ServiceError, match="holds study"):
        _resolve_study_source("1.2.826.0.1.9999", settings)
    right_uid = DirectorySource(phantom_dir).study_uid
    shutil.copytree(phantom_dir, settings.work_dir / "local_studies" / right_uid)
    assert _resolve_study_source(right_uid, settings).study_uid == right_uid


# ---------------------------------------------------------------------------
# #18 outcome and provenance honesty
# ---------------------------------------------------------------------------


def test_all_tools_failed_is_a_failed_outcome_and_says_so(phantom_dir, tmp_path, monkeypatch):
    from radion.service import tool_outcome
    from radion.tools.registry import ToolEntry

    real_instantiate = ToolEntry.instantiate

    def exploding(self):
        real = real_instantiate(self)

        class Exploding:
            def __getattr__(self, name):
                return getattr(real, name)

            def run(self, ctx):
                raise ZeroDivisionError("bug in tool")

        return Exploding()

    monkeypatch.setattr(ToolEntry, "instantiate", exploding)
    settings = Settings(artifacts_dir=tmp_path / "a", work_dir=tmp_path / "w", ingest_dir=phantom_dir)
    result = analyse(DirectorySource(phantom_dir), settings)

    selected = {d.tool_id for d in result.plan.selected}
    runs = [r for r in result.bundle.runs if r.tool_id in selected]
    assert runs and all(r.status is RunStatus.FAILED for r in runs)
    assert all("unexpected ZeroDivisionError" in (r.error or "") for r in runs)

    outcome, problems = tool_outcome(result)
    assert outcome == "failed"
    assert problems[0] == "no analysis tool produced a result"
    assert any("No analysis tool produced a result" in t for t in result.bundle.report.limitations)


def test_tool_outcome_is_partial_when_some_tools_fail(analysis_run):
    from types import SimpleNamespace

    from radion.service import tool_outcome

    bundle = analysis_run.bundle
    succeeded = [r for r in bundle.runs if r.status is RunStatus.SUCCEEDED]
    assert succeeded
    broken = succeeded[0].model_copy(update={"status": RunStatus.ABSTAINED, "skipped_reason": "low quality"})
    runs = tuple(broken if r.id == broken.id else r for r in bundle.runs)
    plan = SimpleNamespace(selected=[SimpleNamespace(tool_id=r.tool_id) for r in succeeded])
    fake = SimpleNamespace(bundle=bundle.model_copy(update={"runs": runs}), plan=plan)
    outcome, problems = tool_outcome(fake)
    expected = "partial" if len(succeeded) > 1 else "failed"
    assert outcome == expected
    assert any("abstained: low quality" in p for p in problems)


def test_abstained_tools_are_visible_in_the_report(analysis_bundle):
    from radion.reasoning.report import build_report

    run = next(r for r in analysis_bundle.runs if r.status is RunStatus.SUCCEEDED)
    abstained = run.model_copy(update={"status": RunStatus.ABSTAINED, "skipped_reason": "motion"})
    bundle = analysis_bundle.model_copy(
        update={"runs": tuple(abstained if r.id == run.id else r for r in analysis_bundle.runs)}
    )
    report = build_report(bundle)
    technique = next(s for s in report.sections if s.title == "Technique")
    assert any("declined to assert" in i.text and run.tool_id in i.text for i in technique.items)


def test_report_records_a_remote_narrative_attempt_as_transmission(analysis_bundle, monkeypatch):
    import radion.reasoning.report as report_module
    from radion.reasoning.narrative import NarrativeConfig, NarrativeResult

    monkeypatch.setattr(
        report_module,
        "generate_narrative",
        lambda payload, config: NarrativeResult(
            text="", provider="openai_compatible", model="m", accepted=False,
            rejection_reason="introduced numbers", transmitted_offsite=True,
        ),
    )
    config = NarrativeConfig(enabled=True, provider="openai_compatible")
    report = report_module.build_report(analysis_bundle, narrative_config=config)
    assert report.engine.kind == "rules"
    assert report.engine.external_transmission is True

    monkeypatch.setattr(
        report_module,
        "generate_narrative",
        lambda payload, config: NarrativeResult(
            text="Stable.", provider="ollama", model="llama", accepted=True, transmitted_offsite=False,
        ),
    )
    report = report_module.build_report(analysis_bundle, narrative_config=config)
    assert report.engine.kind == "rules+llm"
    assert "ollama:llama" in report.engine.name
    assert report.engine.external_transmission is False


def test_an_ollama_server_on_another_host_is_not_local():
    from radion.reasoning.narrative import NarrativeConfig

    assert NarrativeConfig(provider="ollama").is_local
    assert NarrativeConfig(provider="ollama", base_url="http://127.0.0.1:11434").is_local
    assert not NarrativeConfig(provider="ollama", base_url="http://gpu-box.lan:11434").is_local
    assert not NarrativeConfig(provider="openai_compatible", base_url="http://localhost:1").is_local


def test_provenance_records_the_pixel_digest(analysis_bundle):
    digests = {
        r.provenance.input.pixel_digest
        for r in analysis_bundle.runs
        if r.status is RunStatus.SUCCEEDED and r.provenance is not None
    }
    assert digests and None not in digests
    assert all(str(d).startswith("sha256:") for d in digests)


def test_dead_in_process_worker_is_reported(monkeypatch):
    import radion.worker as worker

    class Thread:
        def __init__(self, alive):
            self.alive = alive

        def is_alive(self):
            return self.alive

    monkeypatch.setitem(worker._IN_PROCESS, "thread", None)
    assert worker.in_process_worker_state() is None
    monkeypatch.setitem(worker._IN_PROCESS, "thread", Thread(True))
    worker._beat()
    assert worker.in_process_worker_state() == "alive"
    monkeypatch.setitem(worker._IN_PROCESS, "beat", 0.0)
    assert worker.in_process_worker_state() == "stale"
    monkeypatch.setitem(worker._IN_PROCESS, "thread", Thread(False))
    assert worker.in_process_worker_state() == "dead"
