"""What happens for modalities this build does not analyse.

The failure mode that matters is not "it cannot read an X-ray". It is a report
that says "no abnormal findings" about a study nothing looked at. These tests
pin that down.
"""

from __future__ import annotations

import pytest

from radion.dicom.ingest import DirectorySource, load_study
from radion.pipeline.orchestrator import PipelineError, analyse, build_study_context


def test_xray_loads_as_projection_with_honest_geometry(synthetic_study):
    bundle = load_study(DirectorySource(synthetic_study("CR", 1)))
    volume = next(iter(bundle.volumes.values()))
    assert volume.projection and volume.shape == (1, 64, 64)
    assert volume.geometry.frame_of_reference_uid.startswith("radion.projection.")
    assert any("detector-plane" in w for w in volume.warnings)
    context = build_study_context(bundle)
    assert context.classification.is_projection and not context.classification.is_volumetric


def test_xray_without_a_tool_never_reads_as_normal(synthetic_study, tmp_path):
    """With the default registry, the report must say nothing was assessed."""
    result = analyse(
        DirectorySource(synthetic_study("CR", 1)),
        _settings(tmp_path),
    )
    assert result.bundle.metrics.tools_selected == ()
    impression = " ".join(result.bundle.report.impression)
    assert "NOT evidence of a normal study" in impression


def test_ultrasound_is_rejected_with_an_actionable_message(synthetic_study, tmp_path):
    directory = synthetic_study("US", 1)
    with pytest.raises(PipelineError) as excinfo:
        analyse(DirectorySource(directory), _settings(tmp_path))
    assert "unsupported study" in str(excinfo.value)
    assert "US" in str(excinfo.value)


def test_mr_loads_but_runs_only_the_quality_tool(synthetic_study, tmp_path):
    directory = synthetic_study("MR", 20)
    bundle = load_study(DirectorySource(directory))
    assert bundle.volumes, "MR is volumetric, so it should load"
    context = build_study_context(bundle)
    assert context.classification.modality.value == "MR"

    result = analyse(DirectorySource(directory), _settings(tmp_path))
    assert result.bundle.metrics.tools_selected == ("radion.acquisition-quality",)


def test_an_unanalysed_study_never_reads_as_normal(synthetic_study, tmp_path):
    """The report must say nothing was assessed, not that nothing was found."""
    directory = synthetic_study("MR", 20)
    report = analyse(DirectorySource(directory), _settings(tmp_path)).bundle.report
    impression = " ".join(report.impression)

    assert "No clinical analysis tool was applicable" in impression
    assert "NOT evidence of a normal study" in impression
    # The dangerous phrasing must be gone.
    assert "No abnormal findings were produced" not in impression


def test_quality_findings_are_not_phrased_as_clinical_negatives(synthetic_study, tmp_path):
    directory = synthetic_study("MR", 20)
    bundle = analyse(DirectorySource(directory), _settings(tmp_path)).bundle
    quality = [f for f in bundle.findings if f.concept.system.value == "LOCAL"]
    assert quality
    for finding in quality:
        assert not finding.summary.startswith("No "), finding.summary


def _settings(tmp_path):
    from radion.config import Settings

    return Settings(
        artifacts_dir=tmp_path / "artifacts",
        work_dir=tmp_path / "work",
        ingest_dir=tmp_path,
    )
