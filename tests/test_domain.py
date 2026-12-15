"""Domain model tests: geometry, coded concepts, evidence invariants."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from radion.domain.codes import (
    C,
    CodingSystem,
    UnknownConceptError,
    concept,
    unverified_concepts,
)
from radion.domain.enums import (
    ConfidenceKind,
    Derivation,
    ObservationKind,
    Presence,
    UncertaintyKind,
)
from radion.domain.evidence import Confidence, Measurement, Quantity, content_id, make_observation
from radion.domain.geometry import BoundingBoxMM, PatientPoint, VolumeGeometry

# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------


def axial_geometry(origin=(-10.0, -10.0, -5.0), spacing=(1.0, 1.0, 1.0), shape=(20, 20, 10)):
    rows, cols, slices = shape
    return VolumeGeometry(
        frame_of_reference_uid="1.2.3.4",
        rows=rows,
        cols=cols,
        slices=slices,
        row_spacing_mm=spacing[1],
        col_spacing_mm=spacing[0],
        slice_spacing_mm=spacing[2],
        orientation=(1, 0, 0, 0, 1, 0),
        origin=origin,
    )


def test_voxel_to_patient_matches_dicom_equation():
    geometry = axial_geometry()
    # P = S + i*di*X + j*dj*Y + k*dk*Z
    point = geometry.voxel_to_patient(4, 3, 2)
    assert point.as_tuple() == (-6.0, -7.0, -3.0)


def test_voxel_patient_roundtrip_is_lossless():
    geometry = axial_geometry(origin=(-100.0, 50.0, -30.0), spacing=(0.7, 0.8, 1.5))
    point = geometry.voxel_to_patient(11, 17, 23)
    back = geometry.patient_to_voxel(point)
    assert back == pytest.approx((11.0, 17.0, 23.0))


def test_bbox_uses_kji_order_not_ijk():
    """Regression: a swapped axis silently moves a bounding box by metres."""
    geometry = axial_geometry()
    box = geometry.voxel_bbox_to_patient((2, 3, 4), (5, 8, 9))
    assert box.min == (-6.0, -7.0, -3.0)
    assert box.max == (-1.0, -2.0, 0.0)
    # The z extent must be the slice axis (k), i.e. 3 mm here, not 5.
    assert box.max[2] - box.min[2] == pytest.approx(3.0)


def test_geometry_rejects_non_orthogonal_orientation():
    with pytest.raises(ValueError, match="orthogonal"):
        VolumeGeometry(
            frame_of_reference_uid="1.2",
            rows=10, cols=10, slices=10,
            row_spacing_mm=1.0, col_spacing_mm=1.0, slice_spacing_mm=1.0,
            # Unit-length but not perpendicular: 0.6*1 + 0.8*0 = 0.6
            orientation=(1, 0, 0, 0.6, 0.8, 0),
            origin=(0, 0, 0),
        )


def test_geometry_rejects_non_positive_spacing():
    with pytest.raises(ValueError):
        VolumeGeometry(
            frame_of_reference_uid="1.2", rows=10, cols=10, slices=10,
            row_spacing_mm=0.0, col_spacing_mm=1.0, slice_spacing_mm=1.0,
            orientation=(1, 0, 0, 0, 1, 0), origin=(0, 0, 0),
        )


def test_coronal_geometry_places_slices_along_y():
    geometry = VolumeGeometry(
        frame_of_reference_uid="1.2", rows=10, cols=10, slices=5,
        row_spacing_mm=1.0, col_spacing_mm=1.0, slice_spacing_mm=2.0,
        orientation=(1, 0, 0, 0, 0, -1), origin=(0, 0, 0),
    )
    point = geometry.voxel_to_patient(0, 0, 2)
    assert point.as_tuple() == pytest.approx((0.0, 4.0, 0.0))


def test_bbox_rejects_inverted_bounds():
    with pytest.raises(ValidationError):
        BoundingBoxMM(min=(1, 1, 1), max=(0, 2, 2))


# ---------------------------------------------------------------------------
# Codes
# ---------------------------------------------------------------------------


def test_all_shipped_concepts_are_verified():
    assert unverified_concepts() == []


def test_unknown_concept_is_an_error_not_a_guess():
    with pytest.raises(UnknownConceptError):
        concept("definitely_not_a_concept")


def test_local_codes_are_namespaced():
    assert C.emphysema_severity.system is CodingSystem.LOCAL
    assert C.emphysema_severity.code.startswith("radion.")
    assert C.pulmonary_nodule.system is CodingSystem.SCT


def test_hounsfield_unit_is_ucum():
    assert C.hounsfield_unit.code == "[hnsf'U]"
    assert C.hounsfield_unit.verified


# ---------------------------------------------------------------------------
# Evidence invariants
# ---------------------------------------------------------------------------


def test_probability_confidence_requires_calibration():
    with pytest.raises(ValidationError, match="calibration"):
        Confidence(value=0.9, kind=ConfidenceKind.PROBABILITY)


def test_probability_must_be_bounded():
    with pytest.raises(ValidationError):
        Confidence.probability(1.4, calibration="test")


def test_heuristic_confidence_cannot_claim_probability():
    confidence = Confidence.heuristic(0.8, "morphology score")
    assert confidence.kind is ConfidenceKind.HEURISTIC
    assert "not a probability" in (confidence.interpretation or "")


def test_uncertainty_must_state_its_kind():
    with pytest.raises(ValidationError, match="uncertainty"):
        Quantity(value=10.0, unit="mm", uncertainty=1.0)


def test_uncertainty_with_kind_is_accepted():
    quantity = Quantity(
        value=10.0, unit="mm", uncertainty=1.0, uncertainty_kind=UncertaintyKind.RANGE
    )
    assert quantity.unit == "mm"


def test_observation_ids_are_content_addressed():
    kwargs = dict(
        study_uid="1.2.3",
        tool_run_id="run-a",
        tool_id="tool.x",
        kind=ObservationKind.FINDING,
        concept=C.pulmonary_nodule,
        local_key="candidate:1",
    )
    first = make_observation(**kwargs)
    second = make_observation(**kwargs)
    assert first.id == second.id
    assert first.id.startswith("obs_")


def test_observation_id_changes_with_evidence():
    base = dict(
        study_uid="1.2.3",
        tool_run_id="run-a",
        tool_id="tool.x",
        kind=ObservationKind.FINDING,
        concept=C.pulmonary_nodule,
    )
    a = make_observation(**base, local_key="candidate:1")
    b = make_observation(**base, local_key="candidate:2")
    assert a.id != b.id


def test_content_id_is_order_independent_for_dicts():
    assert content_id("x", {"a": 1, "b": 2}) == content_id("x", {"b": 2, "a": 1})


def test_measurement_carries_method():
    measurement = Measurement(
        concept=C.diameter,
        quantity=Quantity(value=8.2, unit="mm", method="equivalent_sphere_diameter"),
    )
    assert measurement.quantity.method == "equivalent_sphere_diameter"


def test_derivation_defaults_to_predicted():
    observation = make_observation(
        study_uid="1.2.3",
        tool_run_id="r",
        tool_id="t",
        kind=ObservationKind.FINDING,
        concept=C.pulmonary_nodule,
    )
    assert observation.derivation is Derivation.PREDICTED


def test_patient_point_distance():
    a = PatientPoint(x=0, y=0, z=0)
    b = PatientPoint(x=3, y=4, z=0)
    assert a.distance_to(b) == pytest.approx(5.0)


def test_presence_enum_is_closed():
    assert {p.value for p in Presence} == {"present", "absent", "indeterminate"}
