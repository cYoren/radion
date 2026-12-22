"""End-to-end pipeline, standards export and narrative tests."""

from __future__ import annotations

import numpy as np
import pytest
from pydicom import dcmread

from radion.dicom.ingest import DirectorySource
from radion.domain.enums import EvidenceGrade, Presence
from radion.domain.evidence import EvidenceBundle
from radion.export.dicom_objects import ExportError, build_segmentation, export_evidence
from radion.pipeline.orchestrator import analyse
from radion.reasoning.narrative import NarrativeConfig, generate_narrative, validate_narrative
from radion.storage.artifacts import ArtifactStore

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def analysis(phantom_dir, tmp_path_factory):
    from radion.config import Settings

    settings = Settings(
        artifacts_dir=tmp_path_factory.mktemp("artifacts"),
        work_dir=tmp_path_factory.mktemp("work"),
        ingest_dir=phantom_dir,
    )
    return analyse(DirectorySource(phantom_dir), settings), settings


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def test_pipeline_produces_evidence_and_a_report(analysis):
    result, _ = analysis
    bundle = result.bundle
    assert bundle.findings
    assert bundle.report is not None
    assert bundle.report.sections
    assert bundle.report.impression
    assert bundle.metrics.total_wall_time_s > 0
    assert bundle.metrics.tools_selected


def test_pipeline_records_every_tool_decision(analysis):
    result, _ = analysis
    decided = {decision.tool_id for decision in result.plan.decisions}
    recorded = {run.tool_id for run in result.bundle.runs}
    assert decided == recorded


def test_pipeline_metrics_include_cost_and_latency(analysis):
    result, _ = analysis
    metrics = result.bundle.metrics
    assert metrics.inference_time_s > 0
    assert metrics.estimated_cost_usd >= 0
    assert metrics.evidence_artifacts_bytes > 0


def test_every_finding_is_traceable_to_instances(analysis):
    result, _ = analysis
    bundle = result.bundle
    localized = [f for f in bundle.findings if f.grade in (EvidenceGrade.A, EvidenceGrade.B)]
    assert localized, "expected at least one localised finding"
    for finding in localized:
        trace = bundle.trace(finding.id)
        assert trace
        assert any(step["instances"] for step in trace)
        for step in trace:
            assert step["tool"]["version"]
            assert step["tool"]["adapter"]


def test_pipeline_is_deterministic_in_bundle_id(analysis, phantom_dir, tmp_path):
    from radion.config import Settings

    result, settings = analysis
    again = analyse(
        DirectorySource(phantom_dir),
        Settings(artifacts_dir=tmp_path / "a2", work_dir=tmp_path / "w2", ingest_dir=phantom_dir),
    )
    assert again.bundle.bundle_id == result.bundle.bundle_id


def test_pipeline_report_contains_a_disclaimer(analysis):
    result, _ = analysis
    disclaimer = result.bundle.report.disclaimer.lower()
    assert "not a medical device" in disclaimer and "not for diagnosis" in disclaimer
    assert any("preliminary" in item.lower() for item in result.bundle.report.limitations)


def test_pipeline_reports_absence_explicitly(analysis):
    result, _ = analysis
    absent = [f for f in result.bundle.findings if f.presence is Presence.ABSENT]
    assert absent, "the healthy phantom should yield an explicit negative for emphysema"
    assert all("No " in f.summary for f in absent)


# ---------------------------------------------------------------------------
# DICOM export
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def exported(analysis, phantom_dir, tmp_path_factory):
    result, settings = analysis
    source = DirectorySource(phantom_dir)
    out_dir = tmp_path_factory.mktemp("export")
    instance_uids = sorted(source._index[list(source._index)[0]].keys())
    export = export_evidence(
        result.bundle,
        read_instance=source.read_instance,
        instance_uids=instance_uids,
        artifacts=ArtifactStore(settings.artifacts_dir),
        out_dir=out_dir,
    )
    return export, instance_uids


def test_seg_objects_are_created(exported):
    export, _ = exported
    assert len(export.seg_paths) >= 5  # 2 lungs + 3 nodules
    for path in export.seg_paths:
        dataset = dcmread(path)
        assert dataset.Modality == "SEG"
        assert dataset.CompletionFlag == "COMPLETE"
        assert len(dataset.SegmentSequence) == 1
        assert dataset.SegmentSequence[0].SegmentedPropertyTypeCodeSequence[0].CodeMeaning


def test_seg_frames_align_with_source_instances(exported):
    export, instance_uids = exported
    dataset = dcmread(export.seg_paths[0])
    assert int(dataset.NumberOfFrames) == len(instance_uids)
    # ReferencedSeriesSequence sits at the dataset root and is what OHIF uses to
    # hydrate the SEG over its source series; without it the SEG is unusable.
    referenced = dataset.ReferencedSeriesSequence[0]
    assert referenced.SeriesInstanceUID
    assert len(referenced.ReferencedInstanceSequence) == len(instance_uids)


def test_seg_rejects_a_misaligned_frame_set(exported):
    export, instance_uids = exported
    # Deliberately pass one source image for many frames.
    with pytest.raises(ExportError, match="source images"):
        build_segmentation(
            source_images=[object()],
            mask=np.zeros((5, 8, 8), dtype=np.uint8),
            segment={
                "label": "x",
                "category": {"system": "SCT", "code": "91723000", "display": "Anatomical Structure"},
                "type": {"system": "SCT", "code": "39607008", "display": "Lung"},
            },
            series_number=9999,
            content_description="test",
        )


def test_sr_is_tid_1500_with_measurements(exported):
    export, _ = exported
    assert export.sr_path is not None
    dataset = dcmread(export.sr_path)
    assert dataset.Modality == "SR"
    assert dataset.ContentTemplateSequence[0].TemplateIdentifier == "1500"
    assert dataset.CompletionFlag == "COMPLETE"
    labels = _collect_concept_meanings(dataset.ContentSequence)
    assert "Imaging Measurements" in labels
    assert any(label == "Measurement Group" for label in labels)


def test_sr_references_evidence_instances(exported):
    export, instance_uids = exported
    dataset = dcmread(export.sr_path)
    referenced = {
        item.ReferencedSOPInstanceUID
        for item in dataset.CurrentRequestedProcedureEvidenceSequence[0].ReferencedSeriesSequence[0].ReferencedSOPSequence
    }
    assert referenced <= set(instance_uids)
    assert referenced


def _collect_concept_meanings(sequence) -> list[str]:  # noqa: ANN001
    out: list[str] = []
    for item in sequence:
        name = getattr(item, "ConceptNameCodeSequence", None)
        if name:
            out.append(name[0].CodeMeaning)
        content = getattr(item, "ContentSequence", None)
        if content:
            out.extend(_collect_concept_meanings(content))
    return out


def test_older_evidence_remains_traceable(analysis):
    result, _ = analysis
    saved = result.bundle.model_dump(mode="json")
    saved["triage"] = {"urgency": "urgent"}

    bundle = EvidenceBundle.model_validate(saved)
    finding_id = bundle.findings[0].id
    assert bundle.trace(finding_id) == result.bundle.trace(finding_id)
    assert bundle.report == result.bundle.report
    assert "triage" not in bundle.model_dump()
    assert saved["triage"] == {"urgency": "urgent"}


# ---------------------------------------------------------------------------
# Narrative guardrails
# ---------------------------------------------------------------------------


def test_narrative_validation_rejects_invented_numbers():
    payload = {"findings": [{"measurements": [{"value": 8.4, "unit": "mm"}]}]}
    ok, reason = validate_narrative("A 8.4 mm nodule is seen.", payload)
    assert ok, reason
    ok, reason = validate_narrative("A 42 mm mass is seen.", payload)
    assert not ok
    assert "42" in reason


def test_narrative_is_off_by_default(analysis):
    result, _ = analysis
    config = NarrativeConfig()
    assert generate_narrative({"findings": []}, config) is None


def test_remote_provider_requires_explicit_opt_in():
    config = NarrativeConfig(
        enabled=True,
        provider="openai_compatible",
        model="x",
        base_url="https://example.invalid",
        api_key="k",
        allow_external_transmission=False,
    )
    result = generate_narrative({"findings": []}, config)
    assert result is not None
    assert not result.accepted
    assert "refusing" in result.rejection_reason.lower()


def test_unreachable_local_provider_degrades_gracefully():
    config = NarrativeConfig(
        enabled=True,
        provider="ollama",
        model="does-not-exist",
        base_url="http://127.0.0.1:9",  # closed port
        timeout_s=0.5,
    )
    # Construction succeeds; the call fails and is reported, never raised.
    import radion.reasoning.narrative as narrative

    original = narrative._provider
    narrative._provider = lambda cfg: narrative.OllamaProvider(  # type: ignore[assignment]
        cfg.base_url, cfg.model, cfg.timeout_s, cfg.temperature, cfg.max_tokens
    )
    try:
        result = generate_narrative({"findings": []}, config)
    finally:
        narrative._provider = original  # type: ignore[assignment]
    assert result is not None
    assert not result.accepted
    assert "provider error" in result.rejection_reason
