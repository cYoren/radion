"""Tool tests: do the imaging tools actually measure what they claim?

The phantom has known nodule positions and radii, so these are real accuracy
assertions rather than smoke tests. Tolerances are set from voxel size and the
algorithm's stated method, not tuned to make the test pass.
"""

from __future__ import annotations

import numpy as np
import pytest

from radion.dicom.ingest import DirectorySource, load_study
from radion.domain.enums import Derivation, ObservationKind, Presence, Severity
from radion.domain.study import StudyContext, StudyMeta
from radion.tools.base import ToolContext
from radion.tools.builtin.density import LungDensityAdapter, grade_emphysema
from radion.tools.builtin.nodules import NoduleCandidateAdapter

pytestmark = pytest.mark.slow


def _context_for(directory, run_id="test") -> tuple[ToolContext, object]:
    from radion.dicom.classify import classify

    bundle = load_study(DirectorySource(directory))
    classification = classify(bundle)
    context = StudyContext(
        meta=StudyMeta(
            study_uid=bundle.study_uid,
            study_description=bundle.study_description,
            series=bundle.series,
        ),
        classification=classification,
    )
    volume = next(iter(bundle.volumes.values()))
    tool_ctx = ToolContext(
        study=context,
        series=volume.series,
        volume=volume.array,
        geometry=volume.geometry,
        instances=volume.instances,
        run_id=run_id,
    )
    return tool_ctx, volume


# ---------------------------------------------------------------------------
# Density / emphysema
# ---------------------------------------------------------------------------


def test_density_measures_plausible_lung_volumes(tool_ctx):
    result = LungDensityAdapter().run(tool_ctx)
    total = result.attributes["total_lung_volume_ml"]
    # Adult lungs are 3-7 L; this phantom is smaller, but not implausible.
    assert 1_500 < total < 6_000
    left, right = result.observations[0], result.observations[1]
    assert left.laterality.value == "left"
    assert right.laterality.value == "right"
    # Symmetric phantom: sides must be within 10% of each other.
    lv = left.measurements[0].quantity.value
    rv = right.measurements[0].quantity.value
    assert abs(lv - rv) / max(lv, rv) < 0.10


def test_density_reports_no_emphysema_in_a_healthy_phantom(healthy_dir):
    ctx, _ = _context_for(healthy_dir)
    result = LungDensityAdapter().run(ctx)
    finding = next(o for o in result.observations if o.kind is ObservationKind.FINDING)
    assert finding.presence is Presence.ABSENT
    assert float(finding.attributes["laa_950_percent"]) < 5.0


def test_density_detects_severe_emphysema(emphysema_dir):
    ctx, _ = _context_for(emphysema_dir)
    result = LungDensityAdapter().run(ctx)
    finding = next(o for o in result.observations if o.kind is ObservationKind.FINDING)
    assert finding.presence is Presence.PRESENT
    assert finding.severity is Severity.SEVERE
    assert finding.confidence.kind.value == "heuristic"


def test_density_grades_are_ordered():
    assert grade_emphysema(0.0) is Severity.NONE
    assert grade_emphysema(8.0) is Severity.MILD
    assert grade_emphysema(20.0) is Severity.MODERATE
    assert grade_emphysema(45.0) is Severity.SEVERE


def test_density_abstains_on_a_non_ct_volume(tool_ctx):
    from radion.domain.enums import Modality

    tool_ctx.series = tool_ctx.series.model_copy(update={"modality": Modality.MR})
    result = LungDensityAdapter().run(tool_ctx)
    assert result.observations == []
    assert "not supported" in (result.skipped_reason or "")


def test_density_abstains_on_tiny_volume(tool_ctx):
    tool_ctx.volume = np.full((4, 64, 64), -900.0, dtype=np.float32)
    result = LungDensityAdapter().run(tool_ctx)
    assert result.observations == []
    assert result.skipped_reason


def test_density_mask_is_voxel_aligned(tool_ctx):
    result = LungDensityAdapter().run(tool_ctx)
    assert len(result.label_volumes) == 1
    assert result.label_volumes[0].array.shape == tool_ctx.volume.shape
    assert set(np.unique(result.label_volumes[0].array)) <= {0, 1, 2}


# ---------------------------------------------------------------------------
# Nodule candidates
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def nodule_result(phantom_dir):
    ctx, _ = _context_for(phantom_dir)
    return NoduleCandidateAdapter().run(ctx)


def test_detects_all_planted_nodules(nodule_result, phantom_truth):
    truths = sorted(n.equivalent_diameter_mm for n in phantom_truth.nodules)
    detected = sorted(
        o.attributes["equivalent_diameter_mm"]
        for o in nodule_result.observations
        if o.kind is ObservationKind.SEGMENTATION
    )
    assert len(detected) == len(truths), f"expected {truths}, got {detected}"
    for truth, measured in zip(truths, detected, strict=True):
        # Tolerance: one voxel of the z axis (1.5 mm) plus partial-volume edge.
        assert abs(truth - measured) <= 2.0, (truth, measured)


def test_nodule_laterality_matches_ground_truth(nodule_result, phantom_truth):
    expected = {"left": 0, "right": 0}
    for nodule in phantom_truth.nodules:
        expected["left" if nodule.center_mm[0] > 0 else "right"] += 1
    observed = {"left": 0, "right": 0}
    for obs in nodule_result.observations:
        observed[obs.laterality.value] += 1
    assert observed == expected


def test_nodule_measurements_have_units_and_methods(nodule_result):
    for observation in nodule_result.observations:
        assert observation.measurements
        for measurement in observation.measurements:
            assert measurement.quantity.unit
            assert measurement.quantity.method


def test_nodule_confidence_is_never_a_probability(nodule_result):
    for observation in nodule_result.observations:
        assert observation.confidence.kind.value == "heuristic"
        assert "not a probability" in (observation.confidence.interpretation or "")


def test_nodule_is_marked_predicted_not_measured(nodule_result):
    for observation in nodule_result.observations:
        assert observation.derivation is Derivation.PREDICTED


def test_nodule_masks_have_one_label_per_candidate(nodule_result):
    label_volume = nodule_result.label_volumes[0]
    labels = {lab.segment_number for lab in label_volume.labels}
    assert labels == {obs.segment_number for obs in nodule_result.observations}
    assert label_volume.array.max() == max(labels)


def test_nodule_tool_reports_its_limitations(nodule_result):
    limitations = nodule_result.observations[0].attributes["known_limitations"]
    assert any("juxta-pleural" in item for item in limitations)
    assert any("malignancy" in item for item in limitations)


def test_healthy_phantom_produces_no_nodules(healthy_dir):
    ctx, _ = _context_for(healthy_dir)
    result = NoduleCandidateAdapter().run(ctx)
    assert result.observations == []


# ---------------------------------------------------------------------------
# Adapter contract (applies to every registered tool)
# ---------------------------------------------------------------------------


def test_every_adapter_satisfies_the_contract(conformance_findings):
    """One suite, two callers: the plugin CLI runs exactly these checks.

    The checks (manifest completeness and agreement, healthcheck, supports,
    result type, input-volume mutation, observation codes, network isolation and
    determinism) live in ``radion.tools.conformance``; this test is the in-repo
    gate and ``radion plugin test`` is the one a third party runs.
    """
    assert conformance_findings
    failures = [
        finding
        for findings in conformance_findings.values()
        for finding in findings
        if not finding.ok
    ]
    assert not failures, "\n".join(finding.line() for finding in failures)


def test_manifest_rejects_weights_without_licence():
    from radion.tools.manifest import Capability, ToolManifest

    with pytest.raises(ValueError, match="weights"):
        ToolManifest(
            id="bad.tool",
            name="Bad",
            version="1.0",
            description="weights without licence",
            adapter="x:Y",
            capabilities=(
                Capability(task="segmentation", modalities=("CT",), body_regions=("chest",)),
            ),
            code_license="Apache-2.0",
            weights_source="https://example.org/weights",
        )


def test_manifest_derives_commercial_use_conservatively():
    from radion.tools.manifest import Capability, ToolManifest

    non_commercial = ToolManifest(
        id="nc.tool",
        name="NC",
        version="1.0",
        description="non-commercial weights",
        adapter="x:Y",
        capabilities=(Capability(task="segmentation", modalities=("CT",), body_regions=("chest",)),),
        code_license="Apache-2.0",
        weights_license="CC-BY-NC-4.0",
        weights_source="https://example.org/w",
    )
    assert non_commercial.commercial_use is False
