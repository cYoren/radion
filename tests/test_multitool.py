"""End-to-end multi-tool behaviour: corroboration, disagreement, traceability.

These tests describe the platform's central claim: independent tools produce
independent observations, the fusion layer reconciles them without hiding
disagreement, and every reconciled statement traces back to pixels.
"""

from __future__ import annotations

import pytest

from radion.dicom.ingest import DirectorySource
from radion.domain.enums import EvidenceGrade, FindingStatus, Presence
from radion.pipeline.orchestrator import analyse

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def multi_tool(phantom_dir, tmp_path_factory):
    from radion.config import Settings

    settings = Settings(
        artifacts_dir=tmp_path_factory.mktemp("mt-artifacts"),
        work_dir=tmp_path_factory.mktemp("mt-work"),
        ingest_dir=phantom_dir,
        max_per_concept=2,
    )
    return analyse(DirectorySource(phantom_dir), settings)


def test_both_nodule_detectors_run(multi_tool):
    tools = {run.tool_id for run in multi_tool.bundle.runs if run.status.value == "succeeded"}
    assert "radion.nodule-candidates" in tools
    assert "radion.nodule-blob" in tools


def test_nodule_findings_are_corroborated_by_two_tools(multi_tool):
    bundle = multi_tool.bundle
    nodule_findings = [f for f in bundle.findings if f.concept.code == "786838002"]
    assert nodule_findings
    for finding in nodule_findings:
        tools = {bundle.observation(obs_id).tool_id for obs_id in finding.observation_ids}
        assert len(tools) >= 2, f"expected corroboration, got {tools}"
        assert finding.status is FindingStatus.SUPPORTED


def test_corroboration_raises_the_evidence_grade(multi_tool):
    """Two agreeing, uncalibrated detectors reach B - not A, and not C."""
    nodule_findings = [f for f in multi_tool.bundle.findings if f.concept.code == "786838002"]
    assert nodule_findings
    for finding in nodule_findings:
        assert finding.grade is EvidenceGrade.B
        assert "independent tools agree" in finding.grade_rationale


def test_individual_measurements_are_reconciled_not_discarded(multi_tool):
    bundle = multi_tool.bundle
    finding = next(f for f in bundle.findings if f.concept.code == "786838002")
    individual = [
        m
        for obs_id in finding.observation_ids
        for obs in [bundle.observation(obs_id)]
        for m in obs.measurements
        if m.concept.urn == "SCT:81827009"
    ]
    assert len(individual) >= 2, "both tools' diameters must remain in the graph"
    merged = [m for m in finding.measurements if m.concept.urn == "SCT:81827009"]
    assert len(merged) == 1
    assert merged[0].quantity.method.startswith("mean_of_")


def test_merged_measurement_uncertainty_reflects_the_spread(multi_tool):
    bundle = multi_tool.bundle
    finding = next(f for f in bundle.findings if f.concept.code == "786838002")
    merged = next(m for m in finding.measurements if m.concept.urn == "SCT:81827009")
    assert merged.quantity.uncertainty is not None
    assert merged.quantity.uncertainty_kind.value == "range"


def test_trace_exposes_both_tools_and_their_versions(multi_tool):
    bundle = multi_tool.bundle
    finding = next(f for f in bundle.findings if f.concept.code == "786838002")
    trace = bundle.trace(finding.id)
    tools = {step["tool"]["id"] for step in trace}
    assert tools == {"radion.nodule-candidates", "radion.nodule-blob"}
    for step in trace:
        assert step["tool"]["version"]
        assert step["tool"]["license"]
        assert step["instances"], "every corroborating observation must cite source instances"


def test_observations_keep_distinct_detector_provenance(multi_tool):
    bundle = multi_tool.bundle
    finding = next(f for f in bundle.findings if f.concept.code == "786838002")
    detectors = set()
    for obs_id in finding.observation_ids:
        attributes = bundle.observation(obs_id).attributes
        detectors.add(attributes.get("detector"))
    assert len(detectors) == 2, detectors


def test_report_mentions_both_tools(multi_tool):
    report = multi_tool.bundle.report
    text = " ".join(item.text for section in report.sections for item in section.items)
    assert "radion.nodule-blob" in text
    assert "radion.nodule-candidates" in text


def test_no_finding_reaches_grade_a_without_calibration(multi_tool):
    for finding in multi_tool.bundle.findings:
        assert finding.grade is not EvidenceGrade.A, (
            f"{finding.summary} claims grade A but no tool provides calibrated probability"
        )


def test_emphysema_is_reported_as_absent_with_its_statistic(multi_tool):
    finding = next(f for f in multi_tool.bundle.findings if f.concept.code == "87433001")
    assert finding.presence is Presence.ABSENT
    quantitative = [
        section for section in multi_tool.bundle.report.sections if section.title == "Quantitative results"
    ]
    assert quantitative
