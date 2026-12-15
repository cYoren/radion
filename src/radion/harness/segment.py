"""Segment a region from a seed and an HU window.

No learned model: this is deterministic region growing on the HU range around a
seed, bounded by a radius. It is the tool an agent uses to turn "this density
looks like consolidation" into a measured, citable mask. The result is stored
content-addressed, so the mask it measured is the mask in the trace.

For planar radiographs there is no HU range and no 3-D connectivity, so this
tool refuses them rather than inventing a segmenter.
"""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy import ndimage

from radion.domain.geometry import PatientPoint
from radion.harness.measure import MaskMeasurement, measure_mask
from radion.harness.target import HarnessError, HarnessTarget
from radion.storage.artifacts import ArtifactStore


class SegmentRequest(BaseModel):
    """A seed and an intensity window. One of the two seed forms is required."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    seed_voxel: tuple[int, int, int] | None = Field(
        default=None, description="(i, j, k): i column, j row, k slice"
    )
    seed_mm: tuple[float, float, float] | None = None
    hu_min: float
    hu_max: float
    max_radius_mm: float = Field(default=30.0, ge=1.0, le=60.0)
    label: str = "threshold region"

    @model_validator(mode="after")
    def _one_seed(self) -> SegmentRequest:
        if (self.seed_voxel is None) == (self.seed_mm is None):
            raise ValueError("give either seed_voxel or seed_mm, not both")
        if self.hu_max <= self.hu_min:
            raise ValueError("hu_max must be greater than hu_min")
        return self


class SegmentationResult(BaseModel):
    """A stored mask and its measurement."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    label: str
    artifact_id: str
    measurement: MaskMeasurement
    hu_min: float
    hu_max: float
    seed_voxel: tuple[float, float, float]
    seed_mm: tuple[float, float, float]
    frame_of_reference_uid: str


def segment_region(
    target: HarnessTarget,
    request: SegmentRequest,
    artifacts: ArtifactStore,
) -> SegmentationResult:
    """Grow a connected region in ``[hu_min, hu_max]`` from a seed."""
    if target.projection:
        raise HarnessError(
            "region segmentation needs a volumetric CT series; a planar radiograph "
            "has no HU range and no 3-D connectivity"
        )
    geometry = target.geometry
    if request.seed_mm is not None:
        seed = geometry.patient_to_voxel(
            PatientPoint(x=request.seed_mm[0], y=request.seed_mm[1], z=request.seed_mm[2])
        )
    else:
        seed = tuple(float(v) for v in request.seed_voxel)  # type: ignore[arg-type]

    ci, cj, ck = seed
    if not (
        0 <= ci <= geometry.cols - 1
        and 0 <= cj <= geometry.rows - 1
        and 0 <= ck <= geometry.slices - 1
    ):
        raise HarnessError("the seed is outside the volume")

    half_i = request.max_radius_mm / geometry.col_spacing_mm
    half_j = request.max_radius_mm / geometry.row_spacing_mm
    half_k = request.max_radius_mm / geometry.slice_spacing_mm
    i0 = max(0, int(np.floor(ci - half_i)))
    i1 = min(geometry.cols - 1, int(np.ceil(ci + half_i)))
    j0 = max(0, int(np.floor(cj - half_j)))
    j1 = min(geometry.rows - 1, int(np.ceil(cj + half_j)))
    k0 = max(0, int(np.floor(ck - half_k)))
    k1 = min(geometry.slices - 1, int(np.ceil(ck + half_k)))

    patch = target.array[k0 : k1 + 1, j0 : j1 + 1, i0 : i1 + 1]
    candidate = (patch >= request.hu_min) & (patch <= request.hu_max)
    local = (int(round(ck)) - k0, int(round(cj)) - j0, int(round(ci)) - i0)
    if not candidate[local]:
        raise HarnessError(
            f"the seed is {float(patch[local]):.0f} HU, outside "
            f"[{request.hu_min:.0f}, {request.hu_max:.0f}]"
        )

    labelled, _ = ndimage.label(candidate, structure=ndimage.generate_binary_structure(3, 1))
    component = labelled == labelled[local]
    if not component.any():
        raise HarnessError("the seed produced an empty region")
    if int(component.sum()) > 2_000_000:
        raise HarnessError("the region grew beyond 2M voxels; narrow the HU window")

    mask = np.zeros(target.array.shape, dtype=bool)
    mask[k0 : k1 + 1, j0 : j1 + 1, i0 : i1 + 1] = component
    measurement = measure_mask(mask, geometry, artifact_id="", view_id=None)
    stored = artifacts.save_array(mask.astype(np.uint8), kind="mask")
    measurement = measurement.model_copy(update={"artifact_id": stored.artifact_id})

    seed_mm = geometry.voxel_to_patient(ci, cj, ck)
    return SegmentationResult(
        label=request.label,
        artifact_id=stored.artifact_id,
        measurement=measurement,
        hu_min=request.hu_min,
        hu_max=request.hu_max,
        seed_voxel=(ci, cj, ck),
        seed_mm=seed_mm.as_tuple(),
        frame_of_reference_uid=geometry.frame_of_reference_uid,
    )
