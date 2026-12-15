"""Derive the true answer from a reference mask, with the tools' own geometry.

The point of this module: a public segmentation mask is a measurement benchmark
for free. The answer a task expects is computed from the reference mask by the
same primitives ``measure_mask``, ``measure_bidimensional`` and friends use, so
the oracle baseline (reference mask → real tool) agrees with the derivation. A
disagreement is a real bug and the pack does not publish until it is fixed.

Every function is versioned (``NAME@VERSION``) and recorded in the answer as
``derived_by``. Axis order is ``(k, j, i)`` everywhere, because ``numpy`` and
``measure_mask`` agree on it; ``VolumeGeometry.voxel_to_patient`` is the only
conversion point.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from radion.domain.geometry import PatientPoint, VolumeGeometry

VERSION = 1


class DerivationError(ValueError):
    """A mask that cannot answer the question asked of it."""


@dataclass(frozen=True)
class Derived:
    """One derived number, with everything needed to explain it."""

    value: float
    unit: str
    name: str
    extra: dict


def _as_mask(mask: np.ndarray, geometry: VolumeGeometry) -> np.ndarray:
    array = np.asarray(mask).astype(bool)
    expected = (geometry.slices, geometry.rows, geometry.cols)
    if array.shape != expected:
        raise DerivationError(f"mask shape {array.shape} does not match the volume {expected}")
    if not array.any():
        raise DerivationError("the reference mask is empty")
    return array


# -- volume and size --------------------------------------------------------


def volume_mm3(mask: np.ndarray, geometry: VolumeGeometry) -> Derived:
    array = _as_mask(mask, geometry)
    value = float(array.sum()) * geometry.voxel_volume_mm3
    return Derived(value, "mm3", f"volume_mm3@{VERSION}", {"voxels": int(array.sum())})


def equivalent_diameter_mm(mask: np.ndarray, geometry: VolumeGeometry) -> Derived:
    """Diameter of the sphere with the mask's volume.

    This is what ``measure_mask`` reports, so a task asking for it is scored
    against the exact quantity the tool returns.
    """
    volume = volume_mm3(mask, geometry)
    value = 2.0 * (3.0 * volume.value / (4.0 * math.pi)) ** (1.0 / 3.0)
    return Derived(
        value, "mm", f"equivalent_diameter_mm@{VERSION}", {"volume_mm3": volume.value}
    )


def mean_value(mask: np.ndarray, geometry: VolumeGeometry, array: np.ndarray) -> Derived:
    """Mean intensity inside the mask. HU on a calibrated CT, raw value otherwise."""
    masks = _as_mask(mask, geometry)
    values = np.asarray(array)[masks].astype(np.float64)
    return Derived(
        float(values.mean()),
        "HU",
        f"mean_value@{VERSION}",
        {"voxels": int(masks.sum()), "sd": float(values.std())},
    )


# -- bidimensional ----------------------------------------------------------


def _largest_section(mask: np.ndarray) -> int:
    counts = mask.reshape(mask.shape[0], -1).sum(axis=1)
    return int(np.argmax(counts))


def _max_inplane_diameter(section: np.ndarray, spacing_ij: tuple[float, float]) -> tuple[float, float]:
    """Longest in-plane diameter of a 2-D mask, as ``(length_mm, angle_deg, ...)``.

    Exhaustive over boundary points: for a focal structure (the only thing this
    is asked about) the boundary is small, and an exhaustive answer is exactly
    reproducible, which is the point of a reference standard.
    """
    from scipy import ndimage

    filled = ndimage.binary_fill_holes(section)
    border = filled & ~ndimage.binary_erosion(filled)
    ys, xs = np.nonzero(border)
    if xs.size < 2:
        ys, xs = np.nonzero(filled)
    if xs.size < 2:
        raise DerivationError("the reference section is a single voxel; no diameter")

    # Physical coordinates so anisotropic spacing is honoured.
    dx = xs * spacing_ij[1]
    dy = ys * spacing_ij[0]
    points = np.column_stack([dx, dy])

    best = 0.0
    best_pair = (0, 0)
    # Chunked exhaustive search: 1024 points × 1024 points is 1M distances, fine.
    for start in range(0, points.shape[0], 256):
        block = points[start : start + 256]
        deltas = block[:, None, :] - points[None, :, :]
        dist = np.hypot(deltas[..., 0], deltas[..., 1])
        flat = int(np.argmax(dist))
        row, col = divmod(flat, dist.shape[1])
        if dist[row, col] > best:
            best = float(dist[row, col])
            best_pair = (start + row, col)
    a, b = points[best_pair[0]], points[best_pair[1]]
    angle = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])) % 180.0
    return best, angle


def max_axial_diameter_mm(
    mask: np.ndarray,
    geometry: VolumeGeometry,
    *,
    slice_index: int | None = None,
) -> Derived:
    """Longest in-plane diameter on the slice where the mask is widest."""
    array = _as_mask(mask, geometry)
    k = _largest_section(array) if slice_index is None else slice_index
    if not 0 <= k < geometry.slices:
        raise DerivationError(f"slice {k} is outside the volume")
    length, angle = _max_inplane_diameter(
        array[k], (geometry.row_spacing_mm, geometry.col_spacing_mm)
    )
    return Derived(
        length,
        "mm",
        f"max_axial_diameter_mm@{VERSION}",
        {"slice_index": k, "angle_deg": round(angle, 3)},
    )


def bidimensional_mm(
    mask: np.ndarray, geometry: VolumeGeometry, *, slice_index: int | None = None
) -> Derived:
    """Longest in-plane diameter and the longest perpendicular to it, on one slice.

    Same definition as ``measure_bidimensional`` in ``docs/TOOL-CONTRACTS.md``:
    the slice where the in-plane extent is largest, then the perpendicular
    through the midpoint of the long axis. The perpendicular is measured on the
    mask's projection onto that line, which is what a radiologist's caliper does.
    """
    from scipy import ndimage

    array = _as_mask(mask, geometry)
    k = _largest_section(array) if slice_index is None else slice_index
    section = array[k]
    filled = ndimage.binary_fill_holes(section)
    ys, xs = np.nonzero(filled)
    if xs.size < 3:
        raise DerivationError("the reference section is too small for a bidimensional measurement")

    # The tool and the derivation must agree on the *definition*, so both call
    # the same primitive; only the reference mask differs between them.
    from radion.harness.measure import bidimensional

    measured = bidimensional(array, geometry, slice_index=k)
    long_len = measured.long_mm
    short_len = measured.short_mm
    angle = measured.angle_deg
    return Derived(
        long_len,
        "mm",
        f"bidimensional_mm@{VERSION}",
        {
            "slice_index": k,
            "long_mm": round(long_len, 3),
            "short_mm": round(short_len, 3),
            "angle_deg": round(angle, 3),
        },
    )


# -- ratios and angles ------------------------------------------------------


def ratio(
    numerator: Derived, denominator: Derived, *, name: str
) -> Derived:
    if denominator.value == 0:
        raise DerivationError("the denominator of the ratio is zero")
    return Derived(
        numerator.value / denominator.value,
        "ratio",
        f"{name}@{VERSION}",
        {"numerator": numerator.value, "denominator": denominator.value},
    )


def width_mm(
    mask: np.ndarray, geometry: VolumeGeometry, *, axis: str, slice_index: int | None = None
) -> Derived:
    """Extent of a mask along a patient axis, on its widest in-plane slice.

    ``axis`` is ``"x"`` (transverse, patient left-right) or ``"y"``
    (anteroposterior). For a frontal radiograph ``x`` is the horizontal width, so
    cardiothoracic ratio is ``width(heart, x) / width(thorax, x)``.
    """
    array = _as_mask(mask, geometry)
    k = _largest_section(array) if slice_index is None else slice_index
    section = array[k]
    ys, xs = np.nonzero(section)
    if axis == "x":
        lo, hi = xs.min(), xs.max()
        value = (hi - lo + 1) * geometry.col_spacing_mm
    elif axis == "y":
        lo, hi = ys.min(), ys.max()
        value = (hi - lo + 1) * geometry.row_spacing_mm
    else:
        raise DerivationError(f"axis must be 'x' or 'y', got {axis!r}")
    return Derived(
        float(value), "mm", f"width_mm@{VERSION}", {"axis": axis, "slice_index": k}
    )


def area_mm2(mask: np.ndarray, geometry: VolumeGeometry, *, slice_index: int | None = None) -> Derived:
    """Projected area of a mask: voxel count × in-plane voxel area.

    For a projection the whole mask is one image, so the sum over slices *is* the
    projected area. For a volume it is the area on one slice.
    """
    array = _as_mask(mask, geometry)
    if slice_index is None and geometry.slices == 1:
        count = int(array.sum())
        k = 0
    else:
        k = _largest_section(array) if slice_index is None else slice_index
        count = int(array[k].sum())
    value = count * geometry.row_spacing_mm * geometry.col_spacing_mm
    return Derived(
        float(value), "mm2", f"area_mm2@{VERSION}", {"pixels": count, "slice_index": k}
    )


def width_ratio(
    numerator: np.ndarray,
    denominator: np.ndarray,
    geometry: VolumeGeometry,
    *,
    axis: str = "x",
    name: str = "width_ratio",
) -> Derived:
    """Ratio of two masks' widths along one patient axis, on each one's widest slice."""
    top = width_mm(numerator, geometry, axis=axis)
    bottom = width_mm(denominator, geometry, axis=axis)
    combined = ratio(top, bottom, name=name)
    combined.extra.update({"numerator_mm": top.value, "denominator_mm": bottom.value})
    return combined


def angle_deg(
    p1: tuple[float, float, float],
    vertex: tuple[float, float, float],
    p2: tuple[float, float, float],
) -> Derived:
    """Angle at ``vertex`` between ``p1`` and ``p2``, in degrees, patient space."""
    v1 = [p1[i] - vertex[i] for i in range(3)]
    v2 = [p2[i] - vertex[i] for i in range(3)]
    n1 = math.sqrt(sum(v * v for v in v1))
    n2 = math.sqrt(sum(v * v for v in v2))
    if n1 == 0 or n2 == 0:
        raise DerivationError("the angle needs three distinct points")
    cosine = max(-1.0, min(1.0, sum(a * b for a, b in zip(v1, v2, strict=True)) / (n1 * n2)))
    return Derived(math.degrees(math.acos(cosine)), "deg", f"angle_deg@{VERSION}", {})


# -- locate -----------------------------------------------------------------


def centroid_mm(mask: np.ndarray, geometry: VolumeGeometry) -> Derived:
    array = _as_mask(mask, geometry)
    centroid = np.argwhere(array).mean(axis=0)
    point: PatientPoint = geometry.voxel_to_patient(
        float(centroid[2]), float(centroid[1]), float(centroid[0])
    )
    return Derived(
        0.0,
        "mm",
        f"centroid_mm@{VERSION}",
        {"point_mm": point.as_tuple(), "voxel": tuple(float(v) for v in centroid)},
    )


__all__ = [
    "VERSION",
    "DerivationError",
    "Derived",
    "angle_deg",
    "area_mm2",
    "bidimensional_mm",
    "centroid_mm",
    "equivalent_diameter_mm",
    "max_axial_diameter_mm",
    "mean_value",
    "ratio",
    "volume_mm3",
    "width_mm",
    "width_ratio",
]
