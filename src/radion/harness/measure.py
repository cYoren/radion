"""Measure in millimetres and cubic millimetres, from geometry, never from pixels.

Two measurements cover the first slice of the harness:

* ``distance`` - two points, in voxels or patient space;
* ``mask`` - a segmentation's volume, equivalent diameter and centroid.

Both carry the coordinates they came from, so a number in a report can be
recomputed and checked.
"""

from __future__ import annotations

import math
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from radion.domain.geometry import PatientPoint, VolumeGeometry
from radion.harness.target import HarnessError, HarnessTarget, value_unit


class DistanceMeasurement(BaseModel):
    """A distance between two points, with the coordinates it came from."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["distance"] = "distance"
    mm: float
    p1_mm: tuple[float, float, float]
    p2_mm: tuple[float, float, float]
    p1_voxel: tuple[float, float, float]
    p2_voxel: tuple[float, float, float]
    frame_of_reference_uid: str
    frame: str
    view_id: str | None = Field(
        default=None, description="the rendered view the points were measured on, if any"
    )

    def summary(self) -> str:
        return f"{self.mm:.2f} mm"


class MaskMeasurement(BaseModel):
    """A segmentation measured in patient space."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["mask"] = "mask"
    voxels: int
    volume_mm3: float
    equivalent_diameter_mm: float
    centroid_voxel: tuple[float, float, float] = Field(description="(k, j, i)")
    centroid_mm: tuple[float, float, float]
    bbox_voxel: tuple[int, int, int, int, int, int] = Field(
        description="(k0, k1, j0, j1, i0, i1) inclusive"
    )
    bbox_mm: tuple[tuple[float, float, float], tuple[float, float, float]]
    segment_number: int | None = None
    artifact_id: str = ""
    frame_of_reference_uid: str
    view_id: str | None = None
    phase: int = Field(default=0, description="time point of a 4D series it was read at")

    def summary(self) -> str:
        return f"{self.equivalent_diameter_mm:.2f} mm"


def _check_bounds(geometry: VolumeGeometry, i: float, j: float, k: float) -> None:
    # Half a voxel of slack: a point on the outer surface is still in the volume.
    limits = (
        ("column", i, geometry.cols),
        ("row", j, geometry.rows),
        ("slice", k, geometry.slices),
    )
    for name, value, size in limits:
        if not (-0.5 <= value <= size - 0.5):
            raise HarnessError(
                f"{name} coordinate {value:.2f} is outside the volume (0..{size - 1})"
            )


def distance(
    geometry: VolumeGeometry,
    p1: tuple[float, float, float],
    p2: tuple[float, float, float],
    *,
    frame: str = "voxel",
    view_id: str | None = None,
) -> DistanceMeasurement:
    """Euclidean distance between two points given in voxels or patient mm."""
    if frame not in ("voxel", "patient"):
        raise HarnessError("frame must be 'voxel' or 'patient'")

    if frame == "voxel":
        v1, v2 = p1, p2
        _check_bounds(geometry, *v1)
        _check_bounds(geometry, *v2)
        m1 = geometry.voxel_to_patient(*v1)
        m2 = geometry.voxel_to_patient(*v2)
    else:
        m1 = PatientPoint(x=p1[0], y=p1[1], z=p1[2])
        m2 = PatientPoint(x=p2[0], y=p2[1], z=p2[2])
        v1 = geometry.patient_to_voxel(m1)
        v2 = geometry.patient_to_voxel(m2)
        _check_bounds(geometry, *v1)
        _check_bounds(geometry, *v2)

    value = math.dist(m1.as_tuple(), m2.as_tuple())
    return DistanceMeasurement(
        mm=value,
        p1_mm=m1.as_tuple(),
        p2_mm=m2.as_tuple(),
        p1_voxel=tuple(float(v) for v in v1),
        p2_voxel=tuple(float(v) for v in v2),
        frame_of_reference_uid=geometry.frame_of_reference_uid,
        frame=frame,
        view_id=view_id,
    )


def measure_mask(
    mask: np.ndarray,
    geometry: VolumeGeometry,
    *,
    segment_number: int | None = None,
    artifact_id: str = "",
    view_id: str | None = None,
) -> MaskMeasurement:
    """Volume, equivalent diameter, centroid and bbox of a mask or one segment."""
    array = np.asarray(mask)
    array = array == segment_number if segment_number is not None else array.astype(bool)
    if array.ndim != 3:
        raise HarnessError(f"mask must be 3-D (k, j, i), got shape {array.shape}")
    if array.shape != (geometry.slices, geometry.rows, geometry.cols):
        raise HarnessError(
            f"mask shape {array.shape} does not match the volume "
            f"({geometry.slices}, {geometry.rows}, {geometry.cols})"
        )
    indices = np.argwhere(array)
    if indices.size == 0:
        raise HarnessError("the mask is empty; nothing to measure")
    if indices.shape[0] > 4_000_000:
        raise HarnessError(
            f"mask has {indices.shape[0]} voxels; this tool is for focal structures, "
            "not whole-organ masks"
        )

    voxels = int(indices.shape[0])
    volume_mm3 = voxels * geometry.voxel_volume_mm3
    lo = indices.min(axis=0)
    hi = indices.max(axis=0)
    k0, j0, i0 = (int(v) for v in lo)
    k1, j1, i1 = (int(v) for v in hi)
    centroid = indices.mean(axis=0)
    centroid_mm = geometry.voxel_to_patient(
        float(centroid[2]), float(centroid[1]), float(centroid[0])
    )
    bbox = geometry.voxel_bbox_to_patient((k0, j0, i0), (k1, j1, i1))
    diameter = 2.0 * (3.0 * volume_mm3 / (4.0 * math.pi)) ** (1.0 / 3.0)

    return MaskMeasurement(
        voxels=voxels,
        volume_mm3=volume_mm3,
        equivalent_diameter_mm=diameter,
        centroid_voxel=tuple(float(v) for v in centroid),
        centroid_mm=centroid_mm.as_tuple(),
        bbox_voxel=(k0, k1, j0, j1, i0, i1),
        bbox_mm=(bbox.min, bbox.max),
        segment_number=segment_number,
        artifact_id=artifact_id,
        frame_of_reference_uid=geometry.frame_of_reference_uid,
        view_id=view_id,
    )


class RoiStats(BaseModel):
    """Density statistics inside a mask or a spherical region."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["roi"] = "roi"
    unit: str = Field(
        description="'HU' on CT, 'a.u.' on another modality, 'value' for a projection"
    )
    voxels: int
    volume_mm3: float
    mean: float
    std: float
    minimum: float
    maximum: float
    p5: float
    p95: float
    centroid_mm: tuple[float, float, float]
    center_mm: tuple[float, float, float] | None = None
    radius_mm: float | None = None
    frame_of_reference_uid: str
    view_id: str | None = None
    phase: int = Field(default=0, description="time point of a 4D series it was read at")

    def summary(self) -> str:
        return f"{self.mean:.0f} {self.unit} mean (p5 {self.p5:.0f}, p95 {self.p95:.0f})"


class RatioMeasurement(BaseModel):
    """A dimensionless ratio of two measured quantities (e.g. CTR)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["ratio"] = "ratio"
    value: float
    numerator: float
    denominator: float
    label: str | None = None
    evidence_refs: tuple[str, ...] = ()
    view_refs: tuple[str, ...] = ()
    view_id: str | None = None

    def summary(self) -> str:
        return f"{self.value:.3f}"


def _sphere_mask(
    target, center_mm: tuple[float, float, float], radius_mm: float
) -> tuple[np.ndarray, tuple[int, int, int], tuple[int, int, int]]:
    geometry = target.geometry
    if not 1.0 <= radius_mm <= 60.0:
        raise HarnessError("radius_mm must be between 1 and 60")
    cv = geometry.patient_to_voxel(PatientPoint(x=center_mm[0], y=center_mm[1], z=center_mm[2]))
    ci, cj, ck = cv
    half_i = radius_mm / geometry.col_spacing_mm
    half_j = radius_mm / geometry.row_spacing_mm
    half_k = radius_mm / geometry.slice_spacing_mm
    i0 = max(0, int(np.floor(ci - half_i)))
    i1 = min(geometry.cols - 1, int(np.ceil(ci + half_i)))
    j0 = max(0, int(np.floor(cj - half_j)))
    j1 = min(geometry.rows - 1, int(np.ceil(cj + half_j)))
    k0 = max(0, int(np.floor(ck - half_k)))
    k1 = min(geometry.slices - 1, int(np.ceil(ck + half_k)))
    if i0 > i1 or j0 > j1 or k0 > k1:
        raise HarnessError("the sphere does not intersect the volume")

    kk, jj, ii = np.ogrid[k0 : k1 + 1, j0 : j1 + 1, i0 : i1 + 1]
    rc, cc, nc = geometry.row_cosine, geometry.col_cosine, geometry.normal
    px = (
        geometry.origin[0]
        + ii * geometry.col_spacing_mm * rc[0]
        + jj * geometry.row_spacing_mm * cc[0]
        + kk * geometry.slice_spacing_mm * nc[0]
    )
    py = (
        geometry.origin[1]
        + ii * geometry.col_spacing_mm * rc[1]
        + jj * geometry.row_spacing_mm * cc[1]
        + kk * geometry.slice_spacing_mm * nc[1]
    )
    pz = (
        geometry.origin[2]
        + ii * geometry.col_spacing_mm * rc[2]
        + jj * geometry.row_spacing_mm * cc[2]
        + kk * geometry.slice_spacing_mm * nc[2]
    )
    inside = (px - center_mm[0]) ** 2 + (py - center_mm[1]) ** 2 + (
        pz - center_mm[2]
    ) ** 2 <= radius_mm**2
    if int(inside.sum()) > 2_000_000:
        raise HarnessError("the sphere contains more than 2M voxels; use a smaller radius")
    return inside, (k0, j0, i0), (k1, j1, i1)


def roi_stats(
    target: HarnessTarget,
    *,
    mask: np.ndarray | None = None,
    center_mm: tuple[float, float, float] | None = None,
    radius_mm: float | None = None,
    view_id: str | None = None,
) -> RoiStats:
    """Density statistics for a boolean mask or a sphere around a point."""
    if (mask is None) == (center_mm is None):
        raise HarnessError("give either a mask or center_mm+radius_mm, not both")
    geometry = target.geometry

    if mask is not None:
        array = np.asarray(mask, dtype=bool)
        if array.shape != target.array.shape:
            raise HarnessError(
                f"mask shape {array.shape} does not match the volume {target.array.shape}"
            )
        indices = np.argwhere(array)
        if indices.size == 0:
            raise HarnessError("the ROI is empty")
        values = target.array[array]
    else:
        if radius_mm is None:
            raise HarnessError("radius_mm is required with center_mm")
        inside, (k0, j0, i0), (k1, j1, i1) = _sphere_mask(target, center_mm, radius_mm)
        patch = target.array[k0 : k1 + 1, j0 : j1 + 1, i0 : i1 + 1]
        values = patch[inside]
        local = np.argwhere(inside)
        indices = local + np.array([k0, j0, i0])

    centroid = indices.mean(axis=0)
    centroid_mm = geometry.voxel_to_patient(
        float(centroid[2]), float(centroid[1]), float(centroid[0])
    )
    values = np.asarray(values, dtype=np.float64)
    p5, p95 = np.percentile(values, (5.0, 95.0))
    return RoiStats(
        unit=value_unit(target),
        voxels=int(values.size),
        volume_mm3=float(values.size) * geometry.voxel_volume_mm3,
        mean=float(values.mean()),
        std=float(values.std()),
        minimum=float(values.min()),
        maximum=float(values.max()),
        p5=float(p5),
        p95=float(p95),
        centroid_mm=centroid_mm.as_tuple(),
        center_mm=center_mm,
        radius_mm=radius_mm,
        frame_of_reference_uid=geometry.frame_of_reference_uid,
        view_id=view_id,
    )


def ratio(
    numerator: float,
    denominator: float,
    *,
    label: str | None = None,
    evidence_refs: tuple[str, ...] = (),
    view_refs: tuple[str, ...] = (),
    view_id: str | None = None,
) -> RatioMeasurement:
    """A ratio of two measured quantities, keeping both inputs."""
    if denominator == 0:
        raise HarnessError("denominator must not be zero")
    return RatioMeasurement(
        value=float(numerator) / float(denominator),
        numerator=float(numerator),
        denominator=float(denominator),
        label=label,
        evidence_refs=evidence_refs,
        view_refs=view_refs,
        view_id=view_id,
    )


class AreaMeasurement(BaseModel):
    """Area of a mask on one slice, or summed over slices, in mm²."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["area"] = "area"
    area_mm2: float
    voxels: int
    slice_index: int | None = None
    frame_of_reference_uid: str
    view_id: str | None = None

    def summary(self) -> str:
        return f"{self.area_mm2:.1f} mm²"


class AngleMeasurement(BaseModel):
    """Angle at a vertex, in patient space."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["angle"] = "angle"
    degrees: float
    p1_mm: tuple[float, float, float]
    vertex_mm: tuple[float, float, float]
    p2_mm: tuple[float, float, float]
    frame_of_reference_uid: str
    frame: str
    view_id: str | None = None

    def summary(self) -> str:
        return f"{self.degrees:.1f}°"


def area(
    mask: np.ndarray,
    geometry: VolumeGeometry,
    *,
    slice_index: int | None = None,
    view_id: str | None = None,
) -> AreaMeasurement:
    """In-plane area in mm², on one slice or summed over the mask."""
    array = np.asarray(mask, dtype=bool)
    if array.shape != (geometry.slices, geometry.rows, geometry.cols):
        raise HarnessError(
            f"mask shape {array.shape} does not match the volume "
            f"({geometry.slices}, {geometry.rows}, {geometry.cols})"
        )
    if slice_index is not None:
        if not 0 <= slice_index < geometry.slices:
            raise HarnessError(f"slice {slice_index} is outside the volume")
        array = array[slice_index]
    voxels = int(array.sum())
    value = voxels * geometry.row_spacing_mm * geometry.col_spacing_mm
    return AreaMeasurement(
        area_mm2=float(value),
        voxels=voxels,
        slice_index=slice_index,
        frame_of_reference_uid=geometry.frame_of_reference_uid,
        view_id=view_id,
    )


def angle(
    geometry: VolumeGeometry,
    p1: tuple[float, float, float],
    vertex: tuple[float, float, float],
    p2: tuple[float, float, float],
    *,
    frame: str = "voxel",
    view_id: str | None = None,
) -> AngleMeasurement:
    """Angle at ``vertex`` between ``p1`` and ``p2``, in degrees."""
    if frame not in ("voxel", "patient"):
        raise HarnessError("frame must be 'voxel' or 'patient'")

    if frame == "voxel":
        for point in (p1, vertex, p2):
            _check_bounds(geometry, *point)
        a = geometry.voxel_to_patient(*p1)
        b = geometry.voxel_to_patient(*vertex)
        c = geometry.voxel_to_patient(*p2)
    else:
        a = PatientPoint(x=p1[0], y=p1[1], z=p1[2])
        b = PatientPoint(x=vertex[0], y=vertex[1], z=vertex[2])
        c = PatientPoint(x=p2[0], y=p2[1], z=p2[2])
        for point in (a, b, c):
            _check_bounds(geometry, *geometry.patient_to_voxel(point))

    v1 = tuple(a.as_tuple()[i] - b.as_tuple()[i] for i in range(3))
    v2 = tuple(c.as_tuple()[i] - b.as_tuple()[i] for i in range(3))
    n1 = math.sqrt(sum(v * v for v in v1))
    n2 = math.sqrt(sum(v * v for v in v2))
    if n1 == 0 or n2 == 0:
        raise HarnessError("the angle needs three distinct points")
    cosine = max(-1.0, min(1.0, sum(x * y for x, y in zip(v1, v2, strict=True)) / (n1 * n2)))
    return AngleMeasurement(
        degrees=math.degrees(math.acos(cosine)),
        p1_mm=a.as_tuple(),
        vertex_mm=b.as_tuple(),
        p2_mm=c.as_tuple(),
        frame_of_reference_uid=geometry.frame_of_reference_uid,
        frame=frame,
        view_id=view_id,
    )


class BidimensionalMeasurement(BaseModel):
    """Longest in-plane diameter and the longest perpendicular to it, one slice.

    The definition is the one a radiologist uses with calipers: the slice where
    the lesion's cross-section is largest, a line between the two most distant
    edge points, then the longest line perpendicular to it through the middle.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["bidimensional"] = "bidimensional"
    long_mm: float
    short_mm: float
    long_endpoints_mm: tuple[tuple[float, float, float], tuple[float, float, float]]
    short_endpoints_mm: tuple[tuple[float, float, float], tuple[float, float, float]]
    slice_index: int
    angle_deg: float = Field(description="orientation of the long axis, in the image plane")
    frame_of_reference_uid: str
    artifact_id: str = ""
    view_id: str | None = None

    def summary(self) -> str:
        return f"{self.long_mm:.1f} x {self.short_mm:.1f} mm"


def bidimensional(
    mask: np.ndarray,
    geometry: VolumeGeometry,
    *,
    slice_index: int | None = None,
    artifact_id: str = "",
    view_id: str | None = None,
) -> BidimensionalMeasurement:
    """Longest in-plane diameter and the longest perpendicular to it, in mm.

    Computed in patient space from the mask, never from a rendered image. The
    slice with the largest in-plane extent is chosen unless one is given.

    ``long_mm`` is an exhaustive search over the mask's boundary points: it is
    *the* longest distance between two edge points, which is what a caliper
    placed on the boundary measures. A principal-axis projection is cheaper but
    systematically under-reads a lobulated lesion, so it is not used here.
    """
    from scipy import ndimage

    array = np.asarray(mask).astype(bool)
    expected = (geometry.slices, geometry.rows, geometry.cols)
    if array.ndim != 3:
        raise HarnessError(f"mask must be 3-D (k, j, i), got shape {array.shape}")
    if array.shape != expected:
        raise HarnessError(
            f"mask shape {array.shape} does not match the volume "
            f"({geometry.slices}, {geometry.rows}, {geometry.cols})"
        )
    if not array.any():
        raise HarnessError("the mask is empty; nothing to measure")

    counts = array.reshape(array.shape[0], -1).sum(axis=1)
    k = int(np.argmax(counts)) if slice_index is None else int(slice_index)
    if not 0 <= k < geometry.slices:
        raise HarnessError(f"slice {k} is outside the volume")
    section = ndimage.binary_fill_holes(array[k])
    if int(section.sum()) < 4:
        raise HarnessError("the mask is too small on this slice for a bidimensional measurement")

    spacing_row, spacing_col = geometry.row_spacing_mm, geometry.col_spacing_mm
    border = section & ~ndimage.binary_erosion(section)
    ys, xs = np.nonzero(border if border.sum() >= 2 else section)
    # Physical in-plane coordinates: (u along columns, v along rows).
    u = xs.astype(np.float64) * spacing_col
    v = ys.astype(np.float64) * spacing_row

    def longest(origin_u, origin_v, mask_points) -> tuple[float, int, int]:  # noqa: ANN001
        best = 0.0
        best_pair = (0, 0)
        points = np.column_stack([u[mask_points], v[mask_points]])
        for start in range(0, points.shape[0], 256):
            block = points[start : start + 256]
            deltas = block[:, None, :] - points[None, :, :]
            dist = np.hypot(deltas[..., 0], deltas[..., 1])
            flat = int(np.argmax(dist))
            row, col = divmod(flat, dist.shape[1])
            if dist[row, col] > best:
                best = float(dist[row, col])
                best_pair = (start + row, col)
        del origin_u, origin_v
        return best, best_pair[0], best_pair[1]

    every = np.arange(u.size)
    long_mm, i_long, j_long = longest(0.0, 0.0, every)
    if long_mm <= 0:
        raise HarnessError("the mask's boundary collapses to one point; no diameter")

    axis = np.array([u[j_long] - u[i_long], v[j_long] - v[i_long]])
    axis /= np.linalg.norm(axis)
    perpendicular = np.array([-axis[1], axis[0]])
    projection = (u - u[i_long]) * perpendicular[0] + (v - v[i_long]) * perpendicular[1]
    short_mm = float(projection.max() - projection.min())
    i_short = int(np.argmin(projection))
    j_short = int(np.argmax(projection))

    normal_offset = [
        geometry.origin[axis_index] + k * geometry.slice_spacing_mm * geometry.normal[axis_index]
        for axis_index in range(3)
    ]
    rc, cc = geometry.row_cosine, geometry.col_cosine

    def to_world(index: int) -> tuple[float, float, float]:
        i = float(xs[index])
        j = float(ys[index])
        return tuple(
            normal_offset[axis_index]
            + i * geometry.col_spacing_mm * rc[axis_index]
            + j * geometry.row_spacing_mm * cc[axis_index]
            for axis_index in range(3)
        )

    angle = float(np.degrees(np.arctan2(axis[1], axis[0])) % 180.0)
    return BidimensionalMeasurement(
        long_mm=long_mm,
        short_mm=short_mm,
        long_endpoints_mm=(to_world(i_long), to_world(j_long)),
        short_endpoints_mm=(to_world(i_short), to_world(j_short)),
        slice_index=k,
        angle_deg=angle,
        frame_of_reference_uid=geometry.frame_of_reference_uid,
        artifact_id=artifact_id,
        view_id=view_id,
    )


def bidimensional_from_points(
    geometry: VolumeGeometry,
    points: tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
    ],
    *,
    frame: str = "voxel",
    view_id: str | None = None,
) -> BidimensionalMeasurement:
    """Bidimensional caliper from four points: two for long, two for perpendicular short."""
    if frame not in ("voxel", "patient"):
        raise HarnessError("frame must be 'voxel' or 'patient'")
    if len(points) != 4:
        raise HarnessError("bidimensional point measurement requires exactly four points")

    world: list[tuple[float, float, float]] = []
    voxels: list[tuple[float, float, float]] = []
    for pt in points:
        if frame == "voxel":
            _check_bounds(geometry, *pt)
            m = geometry.voxel_to_patient(*pt).as_tuple()
            v = (float(pt[0]), float(pt[1]), float(pt[2]))
        else:
            p_obj = PatientPoint(x=pt[0], y=pt[1], z=pt[2])
            v = geometry.patient_to_voxel(p_obj)
            _check_bounds(geometry, *v)
            m = p_obj.as_tuple()
        world.append(m)
        voxels.append(v)

    v_long = tuple(world[1][a] - world[0][a] for a in range(3))
    v_short = tuple(world[3][a] - world[2][a] for a in range(3))
    long_mm = math.sqrt(sum(c * c for c in v_long))
    short_mm = math.sqrt(sum(c * c for c in v_short))
    if long_mm <= 0 or short_mm <= 0:
        raise HarnessError("caliper endpoints must be distinct")

    cos_theta = max(
        -1.0,
        min(1.0, sum(a * b for a, b in zip(v_long, v_short, strict=True)) / (long_mm * short_mm)),
    )
    between_deg = math.degrees(math.acos(abs(cos_theta)))
    # between_deg is the acute angle between the two axes: perpendicular is 90 deg.
    if abs(90.0 - between_deg) > 10.0:
        raise HarnessError(
            f"short axis is {between_deg:.1f}° from the long axis; must be within 10° of 90°"
        )

    slice_index = int(round(sum(v[2] for v in voxels) / 4.0))
    slice_index = max(0, min(geometry.slices - 1, slice_index))
    return BidimensionalMeasurement(
        long_mm=long_mm,
        short_mm=short_mm,
        long_endpoints_mm=(world[0], world[1]),
        short_endpoints_mm=(world[2], world[3]),
        slice_index=slice_index,
        angle_deg=round(between_deg, 2),
        frame_of_reference_uid=geometry.frame_of_reference_uid,
        view_id=view_id,
    )


class CobbMeasurement(BaseModel):
    """Acute Cobb angle between two endplate or reference lines."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["cobb"] = "cobb"
    degrees: float
    line1_mm: tuple[tuple[float, float, float], tuple[float, float, float]]
    line2_mm: tuple[tuple[float, float, float], tuple[float, float, float]]
    frame_of_reference_uid: str
    frame: str
    view_id: str | None = None

    def summary(self) -> str:
        return f"{self.degrees:.1f}°"


def cobb(
    geometry: VolumeGeometry,
    line1: tuple[tuple[float, float, float], tuple[float, float, float]],
    line2: tuple[tuple[float, float, float], tuple[float, float, float]],
    *,
    frame: str = "voxel",
    plane_normal: tuple[float, float, float] | None = None,
    view_id: str | None = None,
) -> CobbMeasurement:
    """Acute angle in degrees between two lines, optionally projected onto a view plane."""
    if frame not in ("voxel", "patient"):
        raise HarnessError("frame must be 'voxel' or 'patient'")

    def to_mm(pt: tuple[float, float, float]) -> tuple[float, float, float]:
        if frame == "voxel":
            _check_bounds(geometry, *pt)
            return geometry.voxel_to_patient(*pt).as_tuple()
        p_obj = PatientPoint(x=pt[0], y=pt[1], z=pt[2])
        _check_bounds(geometry, *geometry.patient_to_voxel(p_obj))
        return p_obj.as_tuple()

    a1, a2 = to_mm(line1[0]), to_mm(line1[1])
    b1, b2 = to_mm(line2[0]), to_mm(line2[1])
    v1 = [a2[i] - a1[i] for i in range(3)]
    v2 = [b2[i] - b1[i] for i in range(3)]

    normal = plane_normal or geometry.normal
    norm_len = math.sqrt(sum(n * n for n in normal))
    if norm_len > 0:
        unit_n = [n / norm_len for n in normal]
        dot1 = sum(v1[i] * unit_n[i] for i in range(3))
        dot2 = sum(v2[i] * unit_n[i] for i in range(3))
        p_v1 = [v1[i] - dot1 * unit_n[i] for i in range(3)]
        p_v2 = [v2[i] - dot2 * unit_n[i] for i in range(3)]
        if math.sqrt(sum(c * c for c in p_v1)) > 1e-6 and math.sqrt(sum(c * c for c in p_v2)) > 1e-6:
            v1, v2 = p_v1, p_v2

    n1 = math.sqrt(sum(c * c for c in v1))
    n2 = math.sqrt(sum(c * c for c in v2))
    if n1 == 0 or n2 == 0:
        raise HarnessError("each Cobb line needs two distinct endpoints")
    cos_val = max(-1.0, min(1.0, abs(sum(x * y for x, y in zip(v1, v2, strict=True)) / (n1 * n2))))
    return CobbMeasurement(
        degrees=math.degrees(math.acos(cos_val)),
        line1_mm=(a1, a2),
        line2_mm=(b1, b2),
        frame_of_reference_uid=geometry.frame_of_reference_uid,
        frame=frame,
        view_id=view_id,
    )


AnyMeasurement = Annotated[
    DistanceMeasurement
    | MaskMeasurement
    | RatioMeasurement
    | RoiStats
    | AreaMeasurement
    | AngleMeasurement
    | BidimensionalMeasurement
    | CobbMeasurement,
    Field(discriminator="kind"),
]
