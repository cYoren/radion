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

    def __init__(self, report: dict | None = None, reviews: list[dict] | None = None) -> None:
        self.report = report
        self.reviews = list(reviews or [])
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

    def get_run(self, bundle_id: str) -> dict | None:
        return self.runs.get(bundle_id)

    def touch_study_analyzed(self, study_uid: str) -> None:
        pass

    def audit(self, *, action: str, study_uid=None, detail=None, success=True, actor=None) -> None:
        self.audits.append({"action": action, "detail": detail or {}, "success": success})

    def get_study_report(self, study_uid: str) -> dict | None:
        return self.report

    def list_reviews(self, *, study_uid=None, run_id=None, limit=200) -> list[dict]:
        return [r for r in self.reviews if run_id is None or r["run_id"] == run_id]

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
    reviewed = _reviews(bundle)
    release = release_for(FakeStore(signed, reviewed), bundle, settings)
    assert release is not None and release.reviewer == "Ana Lima" and release.version == 4
    assert release.withheld_findings == frozenset()

    assert release_for(FakeStore({**signed, "status": "draft"}), bundle, settings) is None
    assert release_for(FakeStore({**signed, "signed_digest": "sha256:old"}), bundle, settings) is None
    assert release_for(FakeStore({**signed, "signed_bundle_id": "bnd_old"}), bundle, settings) is None
    assert release_for(FakeStore({**signed, "signed_by": " "}), bundle, settings) is None
    assert release_for(FakeStore(None), bundle, settings) is None


def _reviews(bundle, action: str = "accept", overrides: dict | None = None) -> list[dict]:
    from radion.domain.enums import Presence

    overrides = overrides or {}
    return [
        {"run_id": "compiler", "finding_id": f.id, "action": overrides.get(f.id, action)}
        for f in bundle.findings
        if f.presence is Presence.PRESENT
    ]


def test_a_signed_report_does_not_release_findings_nobody_reviewed(analysis_run):
    """#15: the SR carries the analysis's own findings, so each needs a review."""
    from radion.service import release_for

    bundle = analysis_run.bundle
    signed = {
        "status": "signed",
        "signed_by": "Ana Lima",
        "signed_bundle_id": bundle.bundle_id,
        "signed_digest": bundle.evidence_digest,
        "version": 2,
    }
    reviews = _reviews(bundle)
    assert len(reviews) >= 2, "the phantom should have several present findings"
    assert release_for(FakeStore(signed, []), bundle, Settings()) is None
    assert release_for(FakeStore(signed, reviews[1:]), bundle, Settings()) is None


def test_a_rejected_finding_is_left_out_of_the_final_sr(analysis_run, phantom_dir, tmp_path):
    """#15: a FINAL SR must not release what the reviewer rejected."""
    from radion.domain.enums import Presence
    from radion.service import release_for

    bundle = analysis_run.bundle
    measured = [f for f in bundle.findings if f.presence is Presence.PRESENT and f.measurements]
    assert len(measured) >= 2
    rejected = measured[0]
    signed = {
        "status": "signed",
        "signed_by": "Ana Lima",
        "signed_bundle_id": bundle.bundle_id,
        "signed_digest": bundle.evidence_digest,
        "version": 2,
    }
    store = FakeStore(signed, _reviews(bundle, overrides={rejected.id: "reject"}))
    release = release_for(store, bundle, Settings())
    assert release is not None and release.withheld_findings == frozenset({rejected.id})

    everything = _export(bundle, phantom_dir, analysis_run.artifacts_dir, tmp_path / "all", _signoff(bundle))
    trimmed = _export(bundle, phantom_dir, analysis_run.artifacts_dir, tmp_path / "trim", release)
    assert trimmed.final is True

    def groups(path):
        return len(dcmread(path).ContentSequence[-1].ContentSequence)

    assert groups(trimmed.sr_path) == groups(everything.sr_path) - 1
    assert trimmed.sr_instance_uid != everything.sr_instance_uid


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


# ---------------------------------------------------------------------------
# Items the first pass left without a direct test
# ---------------------------------------------------------------------------


def test_cli_exit_code_follows_the_outcome(capsys):
    """#18: a run where no tool produced a result must not exit 0."""
    from types import SimpleNamespace

    from radion.cli import _print_outcome

    assert _print_outcome(SimpleNamespace(outcome="done", problems=[])) == 0
    assert capsys.readouterr().err == ""

    partial = SimpleNamespace(outcome="partial", problems=["SEG/SR not stored in the archive"])
    assert _print_outcome(partial) == 0
    err = capsys.readouterr().err
    assert "outcome: partial" in err and "SEG/SR not stored" in err

    failed = SimpleNamespace(outcome="failed", problems=["no analysis tool produced a result"])
    assert _print_outcome(failed) == 1
    assert "no analysis tool produced a result" in capsys.readouterr().err


def test_a_job_whose_source_holds_another_study_is_refused(phantom_dir, tmp_path):
    """#17: the worker must not file one study's analysis under another uid."""
    from radion.service import ServiceError, process_job

    settings = Settings(artifacts_dir=tmp_path / "a", work_dir=tmp_path / "w", ingest_dir=phantom_dir)
    job = {
        "id": "job-1",
        "study_uid": "1.2.826.0.1.4242",
        "payload": {"source_kind": "directory", "source_value": str(phantom_dir)},
    }
    with pytest.raises(ServiceError, match="wrong identity"):
        process_job(job, settings=settings, store=FakeStore())


def _session(tmp_path, **kwargs):
    from radion.mcp.session import HarnessSession

    settings = Settings(
        artifacts_dir=tmp_path / "artifacts", work_dir=tmp_path / "work", ingest_dir=tmp_path
    )
    return HarnessSession(
        settings,
        store=object(),
        artifacts=ArtifactStore(settings.artifacts_dir),
        data_class=lambda _uid: "public",
        **kwargs,
    )


def test_session_study_paths_stay_inside_the_studies_folder(phantom_dir, tmp_path):
    """#17: a uid from a tool call cannot walk out of local_studies."""
    from radion.harness.target import HarnessError
    from radion.service import _contained_study_dir

    base = tmp_path / "work" / "local_studies"
    base.mkdir(parents=True)
    outside = tmp_path / "work" / "secret-study"
    shutil.copytree(phantom_dir, outside)
    assert _contained_study_dir(base, "../secret-study") is None
    assert _contained_study_dir(base, str(outside)) is None
    assert _contained_study_dir(base, ".") is None

    # A folder named for one study that holds another is refused by the session.
    shutil.copytree(phantom_dir, base / "1.2.826.0.1.7777")
    with pytest.raises(HarnessError, match="holds study"):
        _session(tmp_path).target("1.2.826.0.1.7777")


def test_session_target_cache_follows_a_reupload(phantom_dir, tmp_path):
    """#18: the cached images are dropped when the study folder changes."""
    uid = DirectorySource(phantom_dir).study_uid
    folder = tmp_path / "work" / "local_studies" / uid
    shutil.copytree(phantom_dir, folder)
    session = _session(tmp_path)
    first = session.target(uid)
    assert session.target(uid) is first

    # Re-upload: one file rewritten. The next call must read the folder again.
    victim = sorted(folder.glob("*.dcm"))[0]
    victim.write_bytes(victim.read_bytes())
    import os

    os.utime(victim, ns=(victim.stat().st_atime_ns, victim.stat().st_mtime_ns + 1_000_000))
    reloaded = session.target(uid)
    assert reloaded is not first

    session.forget(uid)
    assert session.target(uid) is not reloaded


def test_a_mask_made_for_another_study_is_refused(tmp_path):
    """#18: a mask artifact binds to the study it was made for."""
    import numpy as np

    from radion.harness.target import HarnessError

    session = _session(tmp_path, evidence_loader=lambda _uid: None)
    ref = session.artifacts.save_array(np.zeros((2, 2, 2), dtype=bool), kind="mask")
    session.own_mask("1.2.3.study-a", ref.artifact_id)

    array, _ = session.mask_array("1.2.3.study-a", ref.artifact_id)
    assert array.shape == (2, 2, 2)
    with pytest.raises(HarnessError, match="another study"):
        session.mask_array("1.2.3.study-b", ref.artifact_id)


def test_the_worker_heartbeat_renews_the_job_lease():
    """#18: a long analysis keeps its lease instead of being reclaimed and run twice."""
    import threading
    import time

    import radion.worker as worker

    renewed = threading.Event()
    calls: list[int] = []

    def renew():
        calls.append(1)
        if len(calls) >= 2:
            renewed.set()
        if len(calls) == 1:
            raise ConnectionError("database blip")  # a missed renewal is retried

    heartbeat = worker._Heartbeat(renew, interval_s=0.01)
    heartbeat.start()
    try:
        assert renewed.wait(5)
    finally:
        heartbeat.stop()
    time.sleep(0.05)
    settled = len(calls)
    time.sleep(0.05)
    assert len(calls) == settled  # stopped means stopped


def test_a_worker_stopped_on_request_is_not_reported_dead(monkeypatch):
    """#18: /healthz reports a crashed worker, not one that was asked to stop."""
    import radion.worker as worker

    monkeypatch.setitem(worker._IN_PROCESS, "thread", None)
    monkeypatch.setattr(worker, "run_worker", lambda **_: 0)
    worker.start_background_worker(migrate=False).join(5)
    assert worker.in_process_worker_state() is None

    def crash(**_):
        raise RuntimeError("database gone")

    monkeypatch.setattr(worker, "run_worker", crash)
    worker.start_background_worker(migrate=False).join(5)
    assert worker.in_process_worker_state() == "dead"
    monkeypatch.setattr(worker, "_STOP", False)


def test_replacing_a_stale_stored_bundle_is_reported_but_not_a_failure(
    settings, phantom_dir, archive
):
    """#17: the replacement is visible, and the fresh analysis still counts as complete."""
    from radion.service import analyse_and_persist

    store = FakeStore()
    first = analyse_and_persist(DirectorySource(phantom_dir), settings=settings, store=store, stow=True)
    assert first.stored == "inserted" and first.notes == []
    store.runs[first.bundle_id]["evidence_digest"] = "sha256:an-older-result"

    again = analyse_and_persist(DirectorySource(phantom_dir), settings=settings, store=store, stow=True)
    assert again.stored == "replaced"
    assert again.outcome == first.outcome
    assert any("stored before with a different result" in n for n in again.notes)
    assert store.runs[first.bundle_id]["evidence_digest"] == again.result.bundle.evidence_digest


# ---------------------------------------------------------------------------
# Independent review fixes (PR #22)
# ---------------------------------------------------------------------------


def _signed_report(bundle, reviewer="Ana Lima") -> dict:
    return {
        "status": "signed",
        "signed_by": reviewer,
        "signed_bundle_id": bundle.bundle_id,
        "signed_digest": bundle.evidence_digest,
        "version": 2,
    }


def test_a_corrected_finding_does_not_leave_with_its_machine_measurement(
    analysis_run, phantom_dir, tmp_path
):
    """A VERIFIED SR must not carry the value the reviewer corrected; it is PARTIAL."""
    from radion.domain.enums import Presence
    from radion.service import release_for

    bundle = analysis_run.bundle
    measured = [f for f in bundle.findings if f.presence is Presence.PRESENT and f.measurements]
    corrected = measured[0]
    store = FakeStore(_signed_report(bundle), _reviews(bundle, overrides={corrected.id: "correct"}))
    release = release_for(store, bundle, Settings())
    assert release is not None
    assert release.corrected_findings == frozenset({corrected.id})
    assert release.withheld_findings == frozenset()

    everything = _export(bundle, phantom_dir, analysis_run.artifacts_dir, tmp_path / "all", _signoff(bundle))
    trimmed = _export(bundle, phantom_dir, analysis_run.artifacts_dir, tmp_path / "trim", release)
    full_sr, trimmed_sr = dcmread(everything.sr_path), dcmread(trimmed.sr_path)
    assert trimmed.final is True
    assert trimmed_sr.VerificationFlag == "VERIFIED"
    assert full_sr.CompletionFlag == "COMPLETE"
    assert trimmed_sr.CompletionFlag == "PARTIAL"
    assert len(trimmed_sr.ContentSequence[-1].ContentSequence) == (
        len(full_sr.ContentSequence[-1].ContentSequence) - 1
    )
    assert trimmed.sr_instance_uid != everything.sr_instance_uid


@pytest.mark.parametrize(
    "name",
    ["", "   ", "dr.local", "Local-Reviewer", "DR. LOCAL", "123", "--", "Dra.", "Dr. Reviewer", "dr  unknown"],
)
def test_a_placeholder_name_cannot_sign_or_verify(name, analysis_run):
    """The consoles fill in "dr.local" when nobody typed a name; that is nobody."""
    from radion.service import release_for
    from radion.storage.db import signing_name_problem

    assert signing_name_problem(name) is not None
    bundle = analysis_run.bundle
    store = FakeStore(_signed_report(bundle, reviewer=name), _reviews(bundle))
    assert release_for(store, bundle, Settings()) is None


def test_a_real_name_can_sign():
    from radion.storage.db import signing_name_problem

    for real in (
        "Ana Lima",
        "dr.silva",
        "Ana",
        "José da Conceição",
        "Dra. Ana Souza",
        "Dr. Müller-Lüdenscheidt",
        "Anne-Marie O'Neil",
        "Na",
        "Na Yeon",
        "Łukasz Żółć",
        "李明",
    ):
        assert signing_name_problem(real) is None, real


def test_seg_identity_does_not_depend_on_what_was_withheld(analysis_run, phantom_dir, tmp_path):
    """One deterministic SEG SOP instance UID must always name the same object."""
    from radion.domain.enums import ObservationKind, Presence

    bundle = analysis_run.bundle
    seg_obs = {o.id for o in bundle.observations if o.kind is ObservationKind.SEGMENTATION}
    present = [f for f in bundle.findings if f.presence is Presence.PRESENT]
    # Withhold the first finding that cites a segmentation, so the SEGs after it shift.
    target = next((f for f in present if set(f.observation_ids) & seg_obs), present[0])
    release = ReleaseSignoff(
        reviewer="Ana Lima",
        bundle_id=bundle.bundle_id,
        evidence_digest=bundle.evidence_digest,
        version=2,
        withheld_findings=frozenset({target.id}),
    )
    full = _export(bundle, phantom_dir, analysis_run.artifacts_dir, tmp_path / "a", _signoff(bundle))
    part = _export(bundle, phantom_dir, analysis_run.artifacts_dir, tmp_path / "b", release)

    def by_uid(result):
        out = {}
        for path in result.seg_paths:
            ds = dcmread(path, stop_before_pixels=True)
            out[str(ds.SOPInstanceUID)] = (int(ds.SeriesNumber), str(ds.SeriesInstanceUID))
        return out

    full_segs, part_segs = by_uid(full), by_uid(part)
    assert part_segs, "the export should still hold some SEG"
    for uid, identity in part_segs.items():
        assert full_segs[uid] == identity
    for uid in [*full_segs, *part_segs]:
        assert len(uid) <= 64 and all(part.isdigit() for part in uid.split("."))


def test_a_conflicting_duplicate_is_not_read_even_when_partial_is_allowed(phantom_copy):
    files = sorted(p for p in phantom_copy.rglob("*") if p.is_file() and p.suffix == ".dcm")
    ds = dcmread(files[0])
    ds.PatientComments = "edited copy"
    ds.save_as(phantom_copy / "zz-conflict.dcm")
    source = DirectorySource(phantom_copy)
    series_uid, sop_uid = str(ds.SeriesInstanceUID), str(ds.SOPInstanceUID)
    assert sop_uid not in source._index.get(series_uid, {})
    assert any("different content" in p for p in source.problems)


def test_the_heartbeat_stops_vouching_for_a_hung_job():
    """Past the runtime cap the lease is no longer renewed, so the job is reclaimed."""
    import time

    import radion.worker as worker

    calls: list[int] = []
    heartbeat = worker._Heartbeat(lambda: calls.append(1), interval_s=0.01, max_runtime_s=0.05)
    heartbeat.start()
    try:
        time.sleep(0.3)
        settled = len(calls)
        time.sleep(0.1)
        assert len(calls) == settled
        assert settled < 10
    finally:
        heartbeat.stop()


def test_background_workers_get_a_unique_lease_id(monkeypatch):
    """Leases are compare-and-set on the worker id; two consoles must not share one."""
    import radion.worker as worker

    seen: list[str] = []
    monkeypatch.setitem(worker._IN_PROCESS, "thread", None)
    monkeypatch.setattr(worker, "run_worker", lambda **kw: seen.append(kw["worker_id"]) or 0)
    worker.start_background_worker("desktop", migrate=False).join(5)
    worker.start_background_worker("desktop", migrate=False).join(5)
    assert len(seen) == 2 and seen[0] != seen[1]
    assert all(s.startswith("desktop-") for s in seen)
    monkeypatch.setattr(worker, "_STOP", False)


def test_batch_export_signed_status_follows_the_exported_evidence(analysis_run):
    """Batch "signed" means a named reviewer signed the digest of what is exported."""
    from radion.export.batch import _report_status

    bundle = analysis_run.bundle
    evidence = bundle.model_dump(mode="json")
    signed = {
        "status": "signed",
        "signed_by": "Dra. Ana Souza",
        "signed_bundle_id": bundle.bundle_id,
        "signed_digest": bundle.evidence_digest,
        "version": 1,
    }

    assert _report_status(signed, evidence, bundle.evidence_digest) == "signed"
    assert _report_status(signed, evidence, None) == "signed"
    # The stored row was edited under its recorded digest: what would be exported
    # is not what was signed, even though the stored digest still matches.
    edited = {**evidence, "findings": evidence["findings"][1:]}
    assert _report_status(signed, edited, bundle.evidence_digest) == "unsigned"
    assert _report_status({**signed, "signed_by": "dr.local"}, evidence, None) == "unsigned"


# ---------------------------------------------------------------------------
# Second independent review
# ---------------------------------------------------------------------------


def _signed_store(bundle, **report) -> FakeStore:
    store = FakeStore(
        report={
            "status": "signed",
            "signed_by": "Ana Lima",
            "signed_bundle_id": bundle.bundle_id,
            "signed_digest": bundle.evidence_digest,
            "version": 1,
            "signed_at": "2026-12-25T12:00:00+00:00",
            "updated_at": "2026-12-25T12:00:00+00:00",
            **report,
        },
        reviews=[
            {"finding_id": f.id, "run_id": "compiler", "action": "accept", "at": "2026-12-25T11:00:00+00:00"}
            for f in bundle.findings
            if f.presence.value == "present"
        ],
    )
    store.runs[bundle.bundle_id] = {"created_at": "2026-12-25T10:00:00+00:00"}
    return store


def test_a_review_after_the_signature_voids_it(analysis_run):
    """Whoever accepts what the signer rejected must not change a FINAL SR in the signer's name."""
    from radion.service import release_for

    store = _signed_store(analysis_run.bundle)
    assert release_for(store, analysis_run.bundle) is not None
    store.reviews[0] = {**store.reviews[0], "at": "2026-12-25T12:00:01+00:00", "reviewer": "dr.local"}
    assert release_for(store, analysis_run.bundle) is None


def test_a_save_that_does_not_know_the_signature_voids_it(analysis_run):
    """An app version from before the review gate rewrites the text and leaves the signature columns."""
    from radion.service import release_for

    store = _signed_store(analysis_run.bundle, updated_at="2026-12-25T13:00:00+00:00")
    assert release_for(store, analysis_run.bundle) is None


def test_a_review_of_an_earlier_result_does_not_carry_over(analysis_run):
    """A finding keeps its id when its value changes: an old accept is not a review of the new value."""
    from radion.service import compiled_review_state

    bundle = analysis_run.bundle
    store = _signed_store(bundle)
    assert compiled_review_state(store, bundle)[0] == []
    store.runs[bundle.bundle_id] = {"created_at": "2026-12-25T11:30:00+00:00"}
    present = [f.id for f in bundle.findings if f.presence.value == "present"]
    assert compiled_review_state(store, bundle)[0] == present


@pytest.mark.parametrize("name, expected", [("João Gonçalves", "Gonçalves^João"), ("Łukasz Żak", "Żak^Łukasz")])
def test_the_signers_name_reads_back_as_written(name, expected, analysis_run, phantom_dir, tmp_path):
    result = _export(
        analysis_run.bundle,
        phantom_dir,
        analysis_run.artifacts_dir,
        tmp_path / "out",
        _signoff(analysis_run.bundle, reviewer=name),
    )
    sr = dcmread(result.sr_path)
    assert sr.SpecificCharacterSet == "ISO_IR 192"
    assert sr.VerifyingObserverSequence[0].VerifyingObserverName == expected


def test_seg_and_sr_series_do_not_use_up_the_series_cap(phantom_dir):
    """Radion's own SEGs come back from the archive as series of the study."""
    from radion.domain.enums import Modality

    source = DirectorySource(phantom_dir)
    images = source.series_meta()
    overlays = [
        images[0].model_copy(update={"series_uid": f"1.2.3.{i}", "modality": Modality.SEG}) for i in range(5)
    ]
    source.series_meta = lambda: [*overlays, *images]
    study = load_study(source, max_series=len(images))
    assert study.dropped == []
    assert images[0].series_uid in study.volumes


def test_macos_companion_files_do_not_make_a_study_partial(phantom_copy):
    first = next(phantom_copy.glob("*.dcm"))
    (phantom_copy / f"0001_._{first.name}").write_bytes(
        b"\x00\x05\x16\x07\x00\x02\x00\x00Mac OS X        " + b"\x00" * 200
    )
    assert load_study(DirectorySource(phantom_copy)).dropped == []


def test_automatic_export_checks_the_images_it_is_about_to_cite(settings, phantom_copy, archive, monkeypatch):
    """The files can be replaced while a signed study is analysed again."""
    import pydicom

    from radion import service

    store = FakeStore()

    def analyse_now():
        return service.analyse_and_persist(DirectorySource(phantom_copy), settings=settings, store=store)

    bundle = analyse_now().result.bundle
    signed = _signed_store(bundle)
    store.report, store.reviews = signed.report, signed.reviews
    assert analyse_now().export.final

    def then_replaced(*args, **kwargs):
        result = analyse(*args, **kwargs)
        for path in phantom_copy.glob("*.dcm"):
            dataset = pydicom.dcmread(path)
            dataset.PixelData = b"\0" * len(dataset.PixelData)
            dataset.save_as(path)
        return result

    monkeypatch.setattr(service, "analyse", then_replaced)
    late = analyse_now()
    assert not late.export.final
    assert any("not the ones that were analysed" in note for note in late.notes)
