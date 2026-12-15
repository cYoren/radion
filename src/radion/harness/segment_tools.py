"""Segmentation without a model, and editing a mask once it exists.

The set is deliberately small and deterministic: threshold inside a box or a
parent mask, a shape drawn from marks, and the seven edits that a radiologist
actually uses. Everything returns a stored, content-addressed mask plus its
measurement, so the outline a report cites is the outline the agent drew.

Region growing (``segment_region``) stays separate because it needs one seed and
a connectivity rule; these do not.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy import ndimage

from radion.domain.geometry import PatientPoint
from radion.harness.measure import MaskMeasurement, measure_mask
from radion.harness.target import HarnessError, HarnessTarget
from radion.storage.artifacts import ArtifactStore


class ThresholdRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    min: float
    max: float
    bbox_mm: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None
    within_mask: np.ndarray | None = Field(default=None, exclude=True)
    connected_to: tuple[int, int, int] | None = Field(
        default=None, description="(i, j, k) voxel: keep only the component touching it"
    )

    @model_validator(mode="after")
    def _window(self) -> ThresholdRequest:
        if self.max <= self.min:
            raise ValueError("max must be greater than min")
        return self


class ShapeRequest(BaseModel):
    """An ellipse or polygon drawn on one or more slices.

    ``slices`` are ``(slice_index, points_mm)``. An ellipse is described by its
    two axis endpoints; a polygon by three or more vertices.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    shape: Literal["ellipse", "polygon"]
    slices: tuple[tuple[int, tuple[tuple[float, float, float], ...]], ...]
    interpolate: bool = True

    @model_validator(mode="after")
    def _enough_points(self) -> ShapeRequest:
        if not self.slices:
            raise ValueError("a shape needs at least one slice")
        for slice_index, points in self.slices:
            minimum = 2 if self.shape == "ellipse" else 3
            if len(points) < minimum:
                raise ValueError(
                    f"slice {slice_index}: a {self.shape} needs at least {minimum} points"
                )
        return self


class EditRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    op: Literal[
        "union", "intersect", "subtract", "grow", "shrink", "keep_largest", "fill_holes"
    ]
    radius_mm: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _radius(self) -> EditRequest:
        if self.op in ("grow", "shrink") and self.radius_mm is None:
            raise ValueError("grow and shrink take a radius_mm")
        return self


@dataclass(frozen=True)
class MaskResult:
    """A stored mask and its measurement."""

    label: str
    artifact_id: str
    measurement: MaskMeasurement
    mask: np.ndarray
    operation: str


# -- helpers ----------------------------------------------------------------


def _bbox_mask(
    target: HarnessTarget, bbox_mm: tuple[tuple[float, float, float], tuple[float, float, float]]
) -> np.ndarray:
    geometry = target.geometry
    low = geometry.patient_to_voxel(
        PatientPoint(x=bbox_mm[0][0], y=bbox_mm[0][1], z=bbox_mm[0][2])
    )
    high = geometry.patient_to_voxel(
        PatientPoint(x=bbox_mm[1][0], y=bbox_mm[1][1], z=bbox_mm[1][2])
    )
    i0, i1 = sorted((int(np.floor(low[0])), int(np.ceil(high[0]))))
    j0, j1 = sorted((int(np.floor(low[1])), int(np.ceil(high[1]))))
    k0, k1 = sorted((int(np.floor(low[2])), int(np.ceil(high[2]))))
    i0, j0, k0 = max(0, i0), max(0, j0), max(0, k0)
    i1 = min(geometry.cols - 1, i1)
    j1 = min(geometry.rows - 1, j1)
    k1 = min(geometry.slices - 1, k1)
    if i0 > i1 or j0 > j1 or k0 > k1:
        raise HarnessError("the box does not intersect the volume")
    mask = np.zeros((geometry.slices, geometry.rows, geometry.cols), dtype=bool)
    mask[k0 : k1 + 1, j0 : j1 + 1, i0 : i1 + 1] = True
    return mask


def _sphere_mm_to_voxels(geometry, radius_mm: float) -> tuple[float, float, float]:
    return (
        radius_mm / geometry.col_spacing_mm,
        radius_mm / geometry.row_spacing_mm,
        radius_mm / geometry.slice_spacing_mm,
    )


def _store(
    target: HarnessTarget,
    mask: np.ndarray,
    *,
    artifacts: ArtifactStore,
    label: str,
    operation: str,
    view_id: str | None = None,
) -> MaskResult:
    if not mask.any():
        raise HarnessError("the result is empty; an empty mask is an error, not a finding")
    ref = artifacts.save_array(mask.astype(np.uint8), kind="mask")
    measured = measure_mask(
        mask, target.geometry, artifact_id=ref.artifact_id, view_id=view_id
    )
    return MaskResult(
        label=label,
        artifact_id=ref.artifact_id,
        measurement=measured,
        mask=mask,
        operation=operation,
    )


def _grow_or_shrink(mask: np.ndarray, geometry, radius_mm: float, *, grow: bool) -> np.ndarray:
    """Grow or shrink by a distance in patient millimetres.

    A distance transform, not a dilation with a ball-shaped structuring element:
    both give the same set in patient space, but a dilation over a large kernel
    allocates a temporary the size of the volume per offset and exhausts memory on
    a real series. Sample spacing is in millimetres, so one radius applies
    uniformly across anisotropic voxels.

    scipy builds a ``np.indices`` array of the *input's* shape whatever
    ``return_indices`` says, which on 512 x 512 x 120 is 360 MB of int32 for a
    number nobody reads. The transform therefore runs on a sub-volume holding the
    mask plus a margin of the radius: outside that box nothing can be within
    ``radius_mm`` of the mask, so the result is identical and the cost is
    proportional to the lesion rather than to the field of view.
    """
    if not mask.any():
        return np.zeros_like(mask)
    sampling = (geometry.slice_spacing_mm, geometry.row_spacing_mm, geometry.col_spacing_mm)
    margin = [int(math.ceil(radius_mm / step)) + 1 for step in sampling]
    indices = np.argwhere(mask)
    low = np.maximum(indices.min(axis=0) - np.array(margin), 0)
    high = np.minimum(indices.max(axis=0) + np.array(margin) + 1, np.array(mask.shape))
    window = np.zeros(tuple(int(value) for value in (high - low)), dtype=bool)
    local = indices - low
    window[local[:, 0], local[:, 1], local[:, 2]] = True

    distance = ndimage.distance_transform_edt(
        ~window if grow else window,
        sampling=sampling,
        return_distances=True,
        return_indices=False,
    )
    inside = distance <= radius_mm if grow else distance > radius_mm
    result = np.zeros_like(mask)
    result[
        int(low[0]) : int(high[0]),
        int(low[1]) : int(high[1]),
        int(low[2]) : int(high[2]),
    ] = inside
    return result


# -- threshold --------------------------------------------------------------


def segment_threshold(
    target: HarnessTarget,
    request: ThresholdRequest,
    artifacts: ArtifactStore,
    *,
    label: str = "threshold mask",
) -> MaskResult:
    """Every voxel in the intensity window, optionally inside a box or a mask."""
    array = np.asarray(target.array, dtype=np.float32)
    region = (array >= request.min) & (array <= request.max)
    if request.bbox_mm is not None:
        region &= _bbox_mask(target, request.bbox_mm)
    if request.within_mask is not None:
        parent = np.asarray(request.within_mask, dtype=bool)
        if parent.shape != array.shape:
            raise HarnessError(
                f"parent mask shape {parent.shape} does not match the volume {array.shape}"
            )
        region &= parent
    if request.connected_to is not None:
        label_array, count = ndimage.label(region)
        i, j, k = request.connected_to
        if not 0 <= k < array.shape[0] or not 0 <= j < array.shape[1] or not 0 <= i < array.shape[2]:
            raise HarnessError(f"({i}, {j}, {k}) is outside the volume")
        component = label_array[k, j, i]
        if component == 0:
            raise HarnessError(
                "the connect point is not inside the threshold window; nothing to keep"
            )
        region = label_array == component
        del count
    return _store(target, region, artifacts=artifacts, label=label, operation="threshold")


# -- shape ------------------------------------------------------------------


def _rasterise_shape(
    target: HarnessTarget,
    shape: str,
    points_mm: tuple[tuple[float, float, float], ...],
    *,
    slice_index: int,
) -> np.ndarray:
    """Rasterise one slice of an ellipse or polygon, in voxel index space."""
    from PIL import Image, ImageDraw

    geometry = target.geometry
    voxels = [geometry.patient_to_voxel(PatientPoint(x=p[0], y=p[1], z=p[2])) for p in points_mm]
    image = Image.new("L", (geometry.cols, geometry.rows), 0)
    draw = ImageDraw.Draw(image)
    xy = [(float(v[0]), float(v[1])) for v in voxels]
    if shape == "ellipse":
        if len(xy) < 2:
            raise HarnessError("an ellipse needs its two axis endpoints")
        (x1, y1), (x2, y2) = xy[0], xy[1]
        box = [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
        if box[2] - box[0] < 1 or box[3] - box[1] < 1:
            raise HarnessError("the ellipse has no area")
        draw.ellipse(box, fill=1)
    else:
        if len(xy) < 3:
            raise HarnessError("a polygon needs three vertices")
        draw.polygon(xy, fill=1)
    section = np.asarray(image) > 0
    volume = np.zeros((geometry.slices, geometry.rows, geometry.cols), dtype=bool)
    if 0 <= slice_index < geometry.slices:
        volume[slice_index] = section
    return volume


def segment_shape(
    target: HarnessTarget,
    request: ShapeRequest,
    artifacts: ArtifactStore,
    *,
    label: str = "shape mask",
) -> MaskResult:
    """A drawn ellipse or polygon, interpolated between the drawn slices."""
    if target.projection:
        raise HarnessError(
            "a radiograph has one image: draw the shape on that slice, and it is the whole mask"
        )
    drawn: dict[int, np.ndarray] = {}
    for slice_index, points in request.slices:
        if not 0 <= slice_index < target.geometry.slices:
            raise HarnessError(f"slice {slice_index} is outside the volume")
        drawn[slice_index] = _rasterise_shape(
            target, request.shape, points, slice_index=slice_index
        )[slice_index]

    volume = np.zeros(
        (target.geometry.slices, target.geometry.rows, target.geometry.cols), dtype=bool
    )
    indices = sorted(drawn)
    for slice_index in indices:
        volume[slice_index] = drawn[slice_index]
    if request.interpolate and len(indices) > 1:
        # Linear interpolation of the occupancy fraction between drawn slices.
        for left, right in zip(indices, indices[1:], strict=False):
            if right - left <= 1:
                continue
            for between in range(left + 1, right):
                weight = (between - left) / (right - left)
                blended = (
                    1 - weight
                ) * drawn[left].astype(np.float32) + weight * drawn[right].astype(np.float32)
                volume[between] = blended >= 0.5
    return _store(target, volume, artifacts=artifacts, label=label, operation="shape")


# -- edit -------------------------------------------------------------------


def edit_mask(
    target: HarnessTarget,
    masks: list[np.ndarray],
    request: EditRequest,
    artifacts: ArtifactStore,
    *,
    label: str = "edited mask",
) -> MaskResult:
    """Union, intersect, subtract, grow, shrink, keep the largest part, fill holes."""
    if not masks:
        raise HarnessError("editing needs at least one mask")
    arrays = [np.asarray(mask, dtype=bool) for mask in masks]
    for array in arrays:
        if array.shape != target.array.shape:
            raise HarnessError(
                f"mask shape {array.shape} does not match the volume {target.array.shape}"
            )

    if request.op == "union":
        result = np.logical_or.reduce(arrays)
    elif request.op == "intersect":
        result = np.logical_and.reduce(arrays)
    elif request.op == "subtract":
        if len(arrays) < 2:
            raise HarnessError("subtract needs the parent mask and at least one mask to remove")
        result = arrays[0].copy()
        for other in arrays[1:]:
            result &= ~other
    elif request.op in ("grow", "shrink"):
        if len(arrays) != 1:
            raise HarnessError(f"{request.op} takes one mask")
        # A distance transform, not a dilation with a ball-shaped structuring
        # element. Both give the same set in patient space; the transform needs one
        # float array and one pass, while a dilation over a large kernel allocates
        # a temporary of the volume's size per offset and can exhaust memory on a
        # real 512 x 512 x 120 series. Growth and shrinkage honour anisotropic
        # spacing because the sampling is in millimetres.
        result = _grow_or_shrink(
            arrays[0], target.geometry, float(request.radius_mm or 0.0), grow=request.op == "grow"
        )
    elif request.op == "keep_largest":
        if len(arrays) != 1:
            raise HarnessError("keep_largest takes one mask")
        labelled, count = ndimage.label(arrays[0])
        if count == 0:
            raise HarnessError("the mask is empty; there is no largest part")
        sizes = np.bincount(labelled.ravel())
        sizes[0] = 0
        result = labelled == int(np.argmax(sizes))
    elif request.op == "fill_holes":
        if len(arrays) != 1:
            raise HarnessError("fill_holes takes one mask")
        result = ndimage.binary_fill_holes(arrays[0])
    else:  # pragma: no cover - guarded by the model
        raise HarnessError(f"unknown edit {request.op!r}")

    return _store(
        target, result, artifacts=artifacts, label=label, operation=f"edit:{request.op}"
    )


__all__ = [
    "EditRequest",
    "MaskResult",
    "ShapeRequest",
    "ThresholdRequest",
    "edit_mask",
    "segment_shape",
    "segment_threshold",
]
