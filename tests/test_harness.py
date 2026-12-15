"""Phase 0 of the agent harness: render, measure, and the grounding contract."""

from __future__ import annotations

import math

import numpy as np
import pytest

from radion.dicom.ingest import DirectorySource
from radion.domain.codes import C
from radion.domain.enums import ConfidenceKind, Derivation, ObservationKind, Presence
from radion.domain.geometry import GeometryRef, InstanceRef, PatientPoint, VolumeGeometry
from radion.harness import (
    GroundingError,
    HarnessError,
    Proposal,
    ViewRequest,
    distance,
    load_target,
    propose,
    render,
)
from radion.storage.artifacts import ArtifactStore


@pytest.fixture(scope="module")
def target(phantom_dir):
    return load_target(DirectorySource(phantom_dir))


def _geometry(**overrides) -> VolumeGeometry:
    defaults = dict(
        frame_of_reference_uid="1.2.3",
        rows=10,
        cols=10,
        slices=5,
        row_spacing_mm=1.0,
        col_spacing_mm=0.5,
        slice_spacing_mm=2.0,
        orientation=(1.0, 0.0, 0.0, 0.0, 1.0, 0.0),
        origin=(0.0, 0.0, 0.0),
    )
    defaults.update(overrides)
    return VolumeGeometry(**defaults)


# ---------------------------------------------------------------------------
# Geometry round trip
# ---------------------------------------------------------------------------


def test_voxel_patient_round_trip_is_exact(target):
    geometry = target.geometry
    points = [
        (0, 0, 0),
        (geometry.cols - 1, 0, 0),
        (0, geometry.rows - 1, 0),
        (0, 0, geometry.slices - 1),
        (37, 81, 12),
        (geometry.cols - 1, geometry.rows - 1, geometry.slices - 1),
    ]
    for i, j, k in points:
        patient = geometry.voxel_to_patient(i, j, k)
        back = geometry.patient_to_voxel(patient)
        assert back == pytest.approx((i, j, k), abs=1e-9)


# ---------------------------------------------------------------------------
# Render
# ---------------------------------------------------------------------------


def test_full_slice_render_describes_itself(target, tmp_path):
    descriptor = render(target, ViewRequest(slice_index=10), tmp_path)
    rows, cols = target.array.shape[1], target.array.shape[2]
    assert descriptor.voxel_window == (0, cols - 1, 0, rows - 1)
    assert descriptor.slice_index == 10
    assert descriptor.sop_instance_uid == target.instances[10]
    assert descriptor.bbox_mm == (
        target.geometry.voxel_bbox_to_patient((10, 0, 0), (10, rows - 1, cols - 1)).min,
        target.geometry.voxel_bbox_to_patient((10, 0, 0), (10, rows - 1, cols - 1)).max,
    )
    assert descriptor.scale_bar_mm and descriptor.scale_bar_mm > 0
    assert (tmp_path / descriptor.artifact).exists()
    assert descriptor.pixel_digest.startswith("sha256:")

    from PIL import Image

    with Image.open(tmp_path / descriptor.artifact) as image:
        assert image.size == (descriptor.width_px, descriptor.height_px)


def test_crop_is_requested_in_patient_mm_and_maps_back(target, tmp_path):
    slice_index = 20
    center = target.geometry.voxel_to_patient(40, 60, slice_index)
    descriptor = render(
        target,
        ViewRequest(
            slice_index=slice_index,
            center_mm=center.as_tuple(),
            size_mm=(40.0, 30.0),
            window="lung",
        ),
        tmp_path,
    )
    i0, i1, j0, j1 = descriptor.voxel_window
    x_extent = descriptor.bbox_mm[1][0] - descriptor.bbox_mm[0][0]
    y_extent = descriptor.bbox_mm[1][1] - descriptor.bbox_mm[0][1]
    # Integer voxel bounds round outward, so the box covers the request and can
    # exceed it by at most one voxel on each side.
    assert x_extent == pytest.approx(40.0, abs=2 * target.geometry.col_spacing_mm)
    assert y_extent == pytest.approx(30.0, abs=2 * target.geometry.row_spacing_mm)
    assert i0 <= 40 <= i1 and j0 <= 60 <= j1
    x0, y0, z0 = descriptor.bbox_mm[0]
    x1, y1, z1 = descriptor.bbox_mm[1]
    assert x0 <= center.x <= x1 and y0 <= center.y <= y1
    assert z0 <= center.z <= z1
    assert descriptor.window["preset"] == "lung"


def test_off_plane_crop_center_is_refused(target, tmp_path):
    center = target.geometry.voxel_to_patient(40, 60, 0)
    with pytest.raises(HarnessError, match="off slice"):
        render(
            target,
            ViewRequest(slice_index=40, center_mm=center.as_tuple(), size_mm=(20.0, 20.0)),
            tmp_path,
        )


# ---------------------------------------------------------------------------
# Measure
# ---------------------------------------------------------------------------


def test_distance_uses_anisotropic_spacing_exactly():
    geometry = _geometry()
    # 8 columns * 0.5 mm and 3 rows * 1.0 mm => a 4-3-5 triangle.
    measured = distance(geometry, (0.0, 0.0, 0.0), (8.0, 3.0, 0.0))
    assert measured.mm == pytest.approx(5.0, abs=1e-12)
    through_slices = distance(geometry, (0.0, 0.0, 0.0), (0.0, 0.0, 2.0))
    assert through_slices.mm == pytest.approx(4.0, abs=1e-12)


def test_distance_accepts_patient_coordinates():
    geometry = _geometry()
    measured = distance(geometry, (0.0, 0.0, 0.0), (1.5, 4.0, 0.0), frame="patient")
    assert measured.mm == pytest.approx(4.272, abs=1e-3)
    assert measured.p1_voxel == pytest.approx((0.0, 0.0, 0.0))


def test_distance_outside_the_volume_is_refused():
    with pytest.raises(HarnessError, match="outside the volume"):
        distance(_geometry(), (0.0, 0.0, 0.0), (99.0, 0.0, 0.0))


# ---------------------------------------------------------------------------
# Grounding contract
# ---------------------------------------------------------------------------


def test_ungrounded_proposal_is_rejected():
    with pytest.raises(GroundingError, match="none was supplied"):
        propose(
            {"observations": [], "findings": []},
            Proposal(concept=C.pneumothorax, presence=Presence.PRESENT),
        )


def test_unknown_reference_is_rejected():
    with pytest.raises(GroundingError, match="unknown reference"):
        propose(
            {"observations": [{"id": "obs_real"}]},
            Proposal(
                concept=C.pneumothorax,
                presence=Presence.PRESENT,
                evidence_refs=("obs_made_up",),
            ),
        )


def test_proposal_grounded_in_an_observation_is_predicted_and_not_a_probability():
    draft = propose(
        {"observations": [{"id": "obs_real"}]},
        Proposal(
            concept=C.pneumothorax,
            presence=Presence.PRESENT,
            evidence_refs=("obs_real",),
        ),
    )
    assert draft.kind is ObservationKind.CLASSIFICATION
    assert draft.derivation is Derivation.PREDICTED
    assert draft.confidence.kind is ConfidenceKind.HEURISTIC
    assert draft.confidence.value is None
    assert draft.attributes["not_a_probability"] is True
    assert draft.attributes["grounding"]["grounded_by"] == ["evidence_ref"]


def test_proposal_grounded_in_geometry_becomes_a_finding():
    geometry = GeometryRef(
        frame_of_reference_uid="1.2.3",
        point=PatientPoint(x=1.0, y=2.0, z=3.0),
        instances=(InstanceRef(sop_instance_uid="1.2.3.4", series_uid="1.2.3"),),
    )
    draft = propose(
        {},
        Proposal(concept=C.pleural_effusion, presence=Presence.PRESENT, geometry=geometry),
    )
    assert draft.kind is ObservationKind.FINDING
    assert draft.point_mm == (1.0, 2.0, 3.0)


def test_a_measurement_needs_a_view_but_then_counts_as_grounding(target, tmp_path):
    descriptor = render(target, ViewRequest(slice_index=5), tmp_path)
    center = target.geometry.voxel_to_patient(30, 30, 5)
    measured = distance(
        target.geometry,
        center.as_tuple(),
        target.geometry.voxel_to_patient(40, 30, 5).as_tuple(),
        frame="patient",
        view_id=descriptor.view_id,
    )
    draft = propose(
        {},
        Proposal(
            concept=C.pulmonary_nodule,
            presence=Presence.PRESENT,
            measurements=(measured,),
        ),
    )
    assert draft.attributes["measurements"][0]["mm"] == pytest.approx(measured.mm)

    unanchored = distance(
        target.geometry,
        center.as_tuple(),
        target.geometry.voxel_to_patient(40, 30, 5).as_tuple(),
        frame="patient",
    )
    with pytest.raises(GroundingError, match="none was supplied"):
        propose(
            {},
            Proposal(
                concept=C.pulmonary_nodule,
                presence=Presence.PRESENT,
                measurements=(unanchored,),
            ),
        )


# ---------------------------------------------------------------------------
# Mask measurement and the scripted policy (Phase 1)
# ---------------------------------------------------------------------------


def test_measure_mask_recomputes_volume_and_diameter():
    from radion.harness.measure import measure_mask

    geometry = _geometry()  # 0.5 x 1.0 x 2.0 mm voxels
    mask = np.zeros((5, 10, 10), dtype=bool)
    mask[1:3, 2:4, 3:5] = True  # 2x2x2 voxels
    measured = measure_mask(mask, geometry)
    assert measured.voxels == 8
    assert measured.volume_mm3 == pytest.approx(8 * 1.0)
    expected = 2.0 * (3.0 * measured.volume_mm3 / (4.0 * math.pi)) ** (1.0 / 3.0)
    assert measured.equivalent_diameter_mm == pytest.approx(expected)
    assert measured.bbox_voxel == (1, 2, 2, 3, 3, 4)
    assert measured.centroid_voxel == pytest.approx((1.5, 2.5, 3.5))


def test_measure_mask_can_take_one_segment_of_a_label_volume():
    from radion.harness.measure import measure_mask

    geometry = _geometry()
    labels = np.zeros((5, 10, 10), dtype=np.uint8)
    labels[0, 0:2, 0:2] = 1
    labels[4, 8:10, 8:10] = 2
    one = measure_mask(labels, geometry, segment_number=1)
    two = measure_mask(labels, geometry, segment_number=2)
    assert one.voxels == two.voxels == 4
    assert one.centroid_voxel[0] == pytest.approx(0.0)
    assert two.centroid_voxel[0] == pytest.approx(4.0)
    with pytest.raises(HarnessError, match="empty"):
        measure_mask(labels, geometry, segment_number=3)


def test_scripted_policy_measures_the_planted_nodules(
    analysis_run, phantom_dir, phantom_truth, tmp_path
):
    from radion.agent import run_scripted
    from radion.storage.artifacts import ArtifactStore

    target = load_target(DirectorySource(phantom_dir))
    evidence = analysis_run.bundle.model_dump(mode="json")
    report = run_scripted(
        target,
        evidence,
        artifacts=ArtifactStore(analysis_run.artifacts_dir),
        views_dir=tmp_path / "views",
    )

    assert report.policy == "scripted"
    assert report.report is not None and report.report.grounded is True
    assert len(report.report.lines) == 3
    assert [s.name for s in report.report.sections] == ["impression"]
    assert len(report.claims) == 3, report.warnings
    assert not report.warnings
    assert report.budget["tool_calls"] >= 9

    truth = sorted(n.equivalent_diameter_mm for n in phantom_truth.nodules)
    measured = sorted(c.measurement.equivalent_diameter_mm for c in report.claims)
    for got, want in zip(measured, truth, strict=True):
        assert got == pytest.approx(want, abs=1.0)

    for claim in report.claims:
        assert claim.not_a_probability is True
        assert "evidence_ref" in claim.grounded_by
        assert "view_ref" in claim.grounded_by
        assert "measurement_on_view" in claim.grounded_by
        assert (tmp_path / "views" / claim.view.artifact).exists()
        assert claim.measurement.view_id == claim.view.view_id
        assert claim.view.overlay is True
        assert claim.text
    assert len(report.impression) == 3


# ---------------------------------------------------------------------------
# The rest of the tool surface: landmarks, ROI stats, ratios, report drafting
# ---------------------------------------------------------------------------


def test_landmarks_point_at_the_nodule_slices(analysis_run, phantom_dir):
    from radion.harness import landmarks

    evidence = analysis_run.bundle.model_dump(mode="json")
    target = load_target(DirectorySource(phantom_dir))
    found = landmarks(evidence, geometry=target.geometry, concept_code="786838002")
    assert len(found) >= 3
    assert all(item.slice_index is not None for item in found)
    assert all(item.presence is Presence.PRESENT for item in found)
    assert any(item.has_mask for item in found)
    assert {item.slice_index for item in found} >= {27, 40, 83}


def test_roi_stats_match_a_manual_computation_on_the_mask(analysis_run, phantom_dir):
    from radion.harness import roi_stats

    evidence = analysis_run.bundle.model_dump(mode="json")
    target = load_target(DirectorySource(phantom_dir))
    observation = next(o for o in evidence["observations"] if (o.get("geometry") or {}).get("mask"))
    ref = observation["geometry"]["mask"]
    labels = ArtifactStore(analysis_run.artifacts_dir).load_array(ref["artifact_id"])
    mask = labels == ref["segment_number"]
    values = target.array[mask]

    stats = roi_stats(target, mask=mask)
    assert stats.unit == "HU"
    assert stats.voxels == int(mask.sum())
    assert stats.mean == pytest.approx(float(values.mean()), abs=1e-3)
    assert stats.maximum == pytest.approx(float(values.max()), abs=1e-3)
    assert stats.volume_mm3 == pytest.approx(float(mask.sum()) * target.geometry.voxel_volume_mm3)


def test_roi_stats_sphere_is_in_patient_space(analysis_run, phantom_dir, phantom_truth):
    from radion.harness import roi_stats

    target = load_target(DirectorySource(phantom_dir))
    nodule = phantom_truth.nodules[0]
    stats = roi_stats(target, center_mm=nodule.center_mm, radius_mm=6.0)
    assert stats.unit == "HU"
    assert stats.voxels > 0
    # A lung window: the sphere must contain aerated lung plus the lesion.
    assert stats.p5 < -500
    assert stats.maximum > -500


def test_ratio_keeps_both_inputs():
    from radion.harness import RatioMeasurement, ratio

    measured = ratio(40.0, 80.0, label="CTR", view_refs=("view_x",))
    assert isinstance(measured, RatioMeasurement)
    assert measured.value == pytest.approx(0.5)
    assert measured.numerator == 40.0 and measured.denominator == 80.0
    with pytest.raises(HarnessError, match="denominator"):
        ratio(1.0, 0.0)


def test_mask_measurement_reads_an_existing_observation(analysis_run, phantom_dir, phantom_truth):
    from radion.harness import mask_measurement

    evidence = analysis_run.bundle.model_dump(mode="json")
    target = load_target(DirectorySource(phantom_dir))
    nodule_obs = next(o for o in evidence["observations"] if (o.get("geometry") or {}).get("mask"))
    measured = mask_measurement(
        evidence, nodule_obs["id"], target.geometry, ArtifactStore(analysis_run.artifacts_dir)
    )
    truth = [n.equivalent_diameter_mm for n in phantom_truth.nodules]
    assert any(abs(measured.equivalent_diameter_mm - value) <= 1.0 for value in truth)


def test_draft_report_rejects_a_number_with_no_measurement(analysis_run):
    from radion.harness import GroundingError, ReportLine, draft_report

    evidence = analysis_run.bundle.model_dump(mode="json")
    first = evidence["observations"][0]["id"]
    with pytest.raises(GroundingError, match="does not match any measurement"):
        draft_report(
            evidence,
            [ReportLine(text="Nodule of lung: 12.3 mm.", evidence_refs=(first,))],
        )


def test_draft_report_accepts_a_measured_line(analysis_run, phantom_dir):
    from radion.harness import ReportLine, draft_report, mask_measurement

    evidence = analysis_run.bundle.model_dump(mode="json")
    target = load_target(DirectorySource(phantom_dir))
    nodule_obs = next(o for o in evidence["observations"] if (o.get("geometry") or {}).get("mask"))
    measured = mask_measurement(
        evidence, nodule_obs["id"], target.geometry, ArtifactStore(analysis_run.artifacts_dir)
    )
    draft = draft_report(
        evidence,
        [
            ReportLine(
                text=f"Nodule of lung: {measured.equivalent_diameter_mm:.1f} mm.",
                evidence_refs=(nodule_obs["id"],),
                measurements=(measured,),
            )
        ],
    )
    assert draft.grounded is True
    assert len(draft.impression) == 1
    assert draft.study_uid == target.study.study_uid


def test_render_can_overlay_the_segmentation(analysis_run, phantom_dir, tmp_path):
    from radion.harness import mask_measurement, observation_mask, render

    evidence = analysis_run.bundle.model_dump(mode="json")
    target = load_target(DirectorySource(phantom_dir))
    observation = next(o for o in evidence["observations"] if (o.get("geometry") or {}).get("mask"))
    labels, ref = observation_mask(
        evidence, observation["id"], ArtifactStore(analysis_run.artifacts_dir)
    )
    measured = mask_measurement(
        evidence, observation["id"], target.geometry, ArtifactStore(analysis_run.artifacts_dir)
    )
    segment = ref.get("segment_number")
    lesion = labels == segment if segment is not None else labels.astype(bool)
    request = ViewRequest(
        slice_index=int(round(measured.centroid_voxel[0])),
        center_mm=measured.centroid_mm,
        size_mm=(60.0, 60.0),
        window="lung",
    )
    plain = render(target, request, tmp_path / "plain")
    overlaid = render(
        target,
        request,
        tmp_path / "overlaid",
        overlay_mask=lesion,
        overlay_artifact_id=ref["artifact_id"],
        overlay_label=ref.get("label", ""),
    )
    assert plain.overlay is False
    assert plain.pixel_digest != overlaid.pixel_digest
    assert overlaid.overlay is True
    assert overlaid.overlay_artifact_id == ref["artifact_id"]


# ---------------------------------------------------------------------------
# Segmentation, area, angles, report sections
# ---------------------------------------------------------------------------


def test_segment_region_grows_a_nodule_at_a_seed(analysis_run, phantom_dir, phantom_truth):
    from radion.harness import SegmentRequest, segment_region

    target = load_target(DirectorySource(phantom_dir))
    nodule = max(phantom_truth.nodules, key=lambda n: n.radius_mm)
    store = ArtifactStore(analysis_run.artifacts_dir)
    result = segment_region(
        target,
        SegmentRequest(
            seed_mm=nodule.center_mm,
            hu_min=-200.0,
            hu_max=200.0,
            max_radius_mm=15.0,
            label="nodule",
        ),
        store,
    )
    assert result.label == "nodule"
    assert result.measurement.voxels > 0
    assert 3.0 <= result.measurement.equivalent_diameter_mm <= 30.0
    assert result.artifact_id.startswith("sha256:")
    stored = store.load_array(result.artifact_id)
    assert stored.astype(bool).sum() == result.measurement.voxels
    assert result.measurement.artifact_id == result.artifact_id


def test_segment_region_refuses_a_projection(synthetic_study, tmp_path):
    from radion.harness import SegmentRequest, segment_region

    target = load_target(DirectorySource(synthetic_study("CR", 1)))
    with pytest.raises(HarnessError, match="volumetric CT"):
        segment_region(
            target,
            SegmentRequest(seed_voxel=(0, 10, 10), hu_min=-100, hu_max=100),
            ArtifactStore(tmp_path / "harness-unused"),
        )


def test_area_scales_with_pixel_spacing():
    from radion.harness import area

    geometry = _geometry()  # row 1.0 mm, column 0.5 mm
    mask = np.zeros((5, 10, 10), dtype=bool)
    mask[2, 1:3, 1:4] = True  # 2 rows x 3 columns on one slice
    measured = area(mask, geometry, slice_index=2)
    assert measured.voxels == 6
    assert measured.area_mm2 == pytest.approx(6 * 1.0 * 0.5)
    assert measured.slice_index == 2
    summed = area(mask, geometry)
    assert summed.area_mm2 == pytest.approx(measured.area_mm2)


def test_angle_at_a_vertex():
    from radion.harness import angle

    geometry = _geometry()
    right = angle(geometry, (0, 0, 0), (1, 0, 0), (1, 1, 0))
    assert right.degrees == pytest.approx(90.0, abs=1e-9)
    straight = angle(geometry, (0, 0, 0), (1, 0, 0), (2, 0, 0))
    assert straight.degrees == pytest.approx(180.0, abs=1e-9)
    with pytest.raises(HarnessError, match="distinct"):
        angle(geometry, (1, 0, 0), (1, 0, 0), (2, 0, 0))


def test_report_draft_groups_sections(analysis_run):
    from radion.harness import ReportLine, draft_report

    evidence = analysis_run.bundle.model_dump(mode="json")
    view = "view_test"
    draft = draft_report(
        evidence,
        [
            ReportLine(text="Nodule of lung on the left.", section="findings", view_refs=(view,)),
            ReportLine(
                text="Nodule, measure before the next scan.",
                section="impression",
                view_refs=(view,),
            ),
            ReportLine(text="No other action.", section="recommendation", view_refs=(view,)),
        ],
        known_views={view},
    )
    assert [s.name for s in draft.sections] == ["findings", "impression", "recommendation"]
    assert draft.impression == ("Nodule, measure before the next scan.",)
    assert len(draft.lines) == 3
