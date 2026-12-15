"""Find the slice a finding lives on, so an agent does not guess.

``landmarks`` turns the evidence into a short list of places worth looking at:
concept, presence, slice index, patient-space centroid and whether a mask
exists. It is the "where do I scroll to?" tool.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from radion.domain.codes import CodedConcept
from radion.domain.enums import Presence
from radion.domain.geometry import PatientPoint, VolumeGeometry


class Landmark(BaseModel):
    """One place in a study, with the observation that put it there."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    observation_id: str
    finding_ids: tuple[str, ...] = ()
    concept: CodedConcept
    presence: Presence
    slice_index: int | None = None
    centroid_mm: tuple[float, float, float] | None = None
    bbox_mm: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None
    has_mask: bool = False


def landmarks(
    evidence: dict,
    *,
    geometry: VolumeGeometry | None = None,
    concept_code: str | None = None,
    presence: str | None = "present",
) -> tuple[Landmark, ...]:
    """Landmarks from every observation that carries a point, voxel or bbox.

    With a ``geometry``, a patient-space point is converted back to a slice
    index, so a landmark is always navigable.
    """
    by_observation: dict[str, list[str]] = {}
    for finding in evidence.get("findings", ()) or ():
        for observation_id in finding.get("observation_ids", ()) or ():
            by_observation.setdefault(str(observation_id), []).append(str(finding.get("id")))

    found: list[Landmark] = []
    for observation in evidence.get("observations", ()) or ():
        if presence and observation.get("presence") != presence:
            continue
        concept = observation.get("concept") or {}
        if concept_code and str(concept.get("code")) != concept_code:
            continue
        ref = observation.get("geometry") or {}
        voxel = ref.get("voxel")
        point = ref.get("point")
        bbox = ref.get("bbox")
        if not (voxel or point or bbox):
            continue

        slice_index = int(voxel["k"]) if voxel else None
        centroid = None
        if point:
            centroid = (float(point["x"]), float(point["y"]), float(point["z"]))
        if slice_index is None and centroid is not None and geometry is not None:
            voxel_point = geometry.patient_to_voxel(
                PatientPoint(x=centroid[0], y=centroid[1], z=centroid[2])
            )
            slice_index = int(round(voxel_point[2]))
        bbox_mm = None
        if bbox:
            bbox_mm = (tuple(bbox["min"]), tuple(bbox["max"]))
        found.append(
            Landmark(
                observation_id=str(observation.get("id")),
                finding_ids=tuple(by_observation.get(str(observation.get("id")), ())),
                concept=CodedConcept.model_validate(concept),
                presence=Presence(observation.get("presence")),
                slice_index=slice_index,
                centroid_mm=centroid,
                bbox_mm=bbox_mm,
                has_mask=bool(ref.get("mask")),
            )
        )

    found.sort(key=lambda item: (item.slice_index is None, item.slice_index or 0))
    return tuple(found)


def map_point(
    from_geometry: VolumeGeometry,
    to_geometry: VolumeGeometry,
    point: tuple[float, float, float],
    *,
    frame: str = "patient",
) -> dict:
    """Map a coordinate between two series sharing a frame of reference."""
    from radion.harness.target import HarnessError

    if frame not in ("patient", "voxel"):
        raise HarnessError("frame must be 'patient' or 'voxel'")
    if from_geometry.frame_of_reference_uid != to_geometry.frame_of_reference_uid:
        raise HarnessError(
            "cannot map a point across different frames of reference "
            f"({from_geometry.frame_of_reference_uid} vs {to_geometry.frame_of_reference_uid})"
        )
    if frame == "voxel":
        pt_mm = from_geometry.voxel_to_patient(*point)
    else:
        pt_mm = PatientPoint(x=point[0], y=point[1], z=point[2])
    voxel = to_geometry.patient_to_voxel(pt_mm)
    in_bounds = (
        -0.5 <= voxel[0] <= to_geometry.cols - 0.5
        and -0.5 <= voxel[1] <= to_geometry.rows - 0.5
        and -0.5 <= voxel[2] <= to_geometry.slices - 0.5
    )
    return {
        "point_mm": list(pt_mm.as_tuple()),
        "voxel": [round(float(v), 3) for v in voxel],
        "slice_index": int(round(voxel[2])),
        "in_bounds": bool(in_bounds),
        "frame_of_reference_uid": to_geometry.frame_of_reference_uid,
    }


def find_extreme(
    array,
    geometry: VolumeGeometry,
    mask,
    *,
    what: str = "largest_section",
    plane: str = "axial",
) -> dict:
    """Locate the largest cross-section or extreme intensity inside a mask."""
    import numpy as np

    from radion.harness.target import HarnessError

    mask_bool = np.asarray(mask, dtype=bool)
    vol = np.asarray(array, dtype=np.float32)
    if mask_bool.shape != vol.shape:
        raise HarnessError(f"mask shape {mask_bool.shape} does not match volume {vol.shape}")
    if not mask_bool.any():
        raise HarnessError("the mask is empty; no extreme exists")
    if plane not in ("axial", "coronal", "sagittal"):
        raise HarnessError(f"unknown plane {plane!r}; use 'axial', 'coronal', or 'sagittal'")

    if what == "largest_section":
        axis = {"axial": 0, "coronal": 1, "sagittal": 2}[plane]
        other_axes = tuple(a for a in (0, 1, 2) if a != axis)
        counts = mask_bool.sum(axis=other_axes)
        best_idx = int(np.argmax(counts))
        if plane == "axial":
            area_scale = geometry.row_spacing_mm * geometry.col_spacing_mm
            ys, xs = np.nonzero(mask_bool[best_idx])
            k_f, j_f, i_f = float(best_idx), float(ys.mean()), float(xs.mean())
            slice_index = best_idx
        elif plane == "coronal":
            area_scale = geometry.slice_spacing_mm * geometry.col_spacing_mm
            ks, xs = np.nonzero(mask_bool[:, best_idx, :])
            k_f, j_f, i_f = float(ks.mean()), float(best_idx), float(xs.mean())
            slice_index = int(round(k_f))
        else:
            area_scale = geometry.slice_spacing_mm * geometry.row_spacing_mm
            ks, ys = np.nonzero(mask_bool[:, :, best_idx])
            k_f, j_f, i_f = float(ks.mean()), float(ys.mean()), float(best_idx)
            slice_index = int(round(k_f))
        pt = geometry.voxel_to_patient(i_f, j_f, k_f).as_tuple()
        return {
            "what": what,
            "plane": plane,
            "slice_index": slice_index,
            "plane_index": best_idx,
            "point_mm": list(pt),
            "voxel": [round(i_f, 2), round(j_f, 2), round(k_f, 2)],
            "value": round(float(counts[best_idx]) * area_scale, 3),
            "unit": "mm2",
        }

    if what in ("max_value", "min_value"):
        coords = np.argwhere(mask_bool)
        vals = vol[mask_bool]
        pick = int(np.argmax(vals) if what == "max_value" else np.argmin(vals))
        k_i, j_i, i_i = (int(v) for v in coords[pick])
        pt = geometry.voxel_to_patient(float(i_i), float(j_i), float(k_i)).as_tuple()
        return {
            "what": what,
            "plane": plane,
            "slice_index": k_i,
            "point_mm": list(pt),
            "voxel": [i_i, j_i, k_i],
            "value": round(float(vals[pick]), 3),
        }

    raise HarnessError(
        f"unknown extreme {what!r}; choose 'largest_section', 'max_value', or 'min_value'"
    )
