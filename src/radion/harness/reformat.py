"""Reformats: other planes, thick slabs, montages, and the pointing aids.

Split out of :mod:`radion.harness.render` because it is a different kind of work:
a slice render is a crop, and a reformat is a resample. Both produce a
:class:`~radion.harness.render.ViewDescriptor`, both go through the same window,
scale bar and digest code, and both carry the pixel→patient affine so an agent
can say where it pointed at the PNG.

Interpolation is **trilinear** and the descriptor says so. Nothing here is
claimed to be as sharp as the acquisition, and a measurement is never taken from
a reformatted PNG: measurements go back to the source volume through
``domain/geometry.py``.
"""

from __future__ import annotations

import numpy as np

from radion.harness.target import HarnessError, HarnessTarget


def plane_normal(target: HarnessTarget, request) -> tuple[float, float, float]:  # noqa: ANN001
    """The unit normal of the requested plane, in patient space."""
    geometry = target.geometry
    if request.plane == "axial":
        return geometry.normal
    if request.plane == "coronal":
        # Across the rows: the anteroposterior axis, i.e. the row cosine.
        return geometry.row_cosine
    if request.plane == "sagittal":
        return geometry.col_cosine
    if request.plane == "oblique":
        if request.oblique_normal is not None:
            vector = np.array(request.oblique_normal, dtype=np.float64)
        else:
            points = request.oblique_points_mm
            if points is None:
                raise HarnessError("an oblique plane needs a normal or three points")
            a, b, c = (np.array(point, dtype=np.float64) for point in points)
            vector = np.cross(b - a, c - a)
        norm = float(np.linalg.norm(vector))
        if norm == 0:
            raise HarnessError("the oblique plane's normal is degenerate")
        return tuple(float(v / norm) for v in vector)
    raise HarnessError(f"unknown plane {request.plane!r}")


def _inplane_axes(
    target: HarnessTarget, normal: tuple[float, float, float]
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Two orthonormal in-plane axes: ``u`` (columns) and ``v`` (rows).

    For axial/coronal/sagittal these are the acquisition's own cosines, so a
    reformat in those planes is a transpose of the volume and not a resample.
    """
    geometry = target.geometry
    n = np.array(normal, dtype=np.float64)
    if np.allclose(n, geometry.normal):
        return geometry.row_cosine, geometry.col_cosine
    if np.allclose(n, geometry.row_cosine):
        return geometry.col_cosine, geometry.normal
    if np.allclose(n, geometry.col_cosine):
        return geometry.normal, geometry.row_cosine
    # Oblique: pick the acquisition row cosine projected into the plane.
    seed = np.array(geometry.row_cosine, dtype=np.float64)
    projected = seed - n * float(seed @ n)
    if np.linalg.norm(projected) < 1e-6:
        seed = np.array(geometry.col_cosine, dtype=np.float64)
        projected = seed - n * float(seed @ n)
    if np.linalg.norm(projected) < 1e-6:
        seed = np.array((0.0, 0.0, 1.0))
        projected = seed - n * float(seed @ n)
    u = projected / np.linalg.norm(projected)
    v = np.cross(n, u)
    return tuple(float(x) for x in u), tuple(float(x) for x in v)


def _volume_samples(
    target: HarnessTarget,
    *,
    normal: tuple[float, float, float],
    u: tuple[float, float, float],
    v: tuple[float, float, float],
    center_mm: tuple[float, float, float],
    size_mm: tuple[float, float],
    out_size: int,
    slab: tuple[str, float] | None,
) -> tuple[np.ndarray, np.ndarray, dict, float]:
    """Sample a plane out of the volume by trilinear interpolation.

    Returns the patch, a per-pixel mask of "inside the volume", the applied
    slab description, and the millimetres per output pixel.
    """
    from scipy import ndimage

    array = np.asarray(target.array, dtype=np.float32)
    if array.ndim != 3:
        raise HarnessError("a reformat needs a volumetric series")
    geometry = target.geometry
    n = np.array(normal, dtype=np.float64)
    uu = np.array(u, dtype=np.float64)
    vv = np.array(v, dtype=np.float64)
    center = np.array(center_mm, dtype=np.float64)

    # Output pixel size: use the acquisition's in-plane spacing so the reformat
    # is neither upsampled nor silently blurred.
    step = min(geometry.row_spacing_mm, geometry.col_spacing_mm)
    width_mm, height_mm = size_mm
    cols = max(2, int(round(width_mm / step)))
    rows = max(2, int(round(height_mm / step)))
    if max(rows, cols) > 1024:
        factor = max(rows, cols) / 1024.0
        cols = max(2, int(cols / factor))
        rows = max(2, int(rows / factor))

    offsets_u = (np.arange(cols) - (cols - 1) / 2.0) * step
    offsets_v = (np.arange(rows) - (rows - 1) / 2.0) * step
    gu, gv = np.meshgrid(offsets_u, offsets_v)

    origin = np.array(geometry.origin, dtype=np.float64)
    # Index of a patient point in the volume.
    #
    #   P = origin + i*Δi*row_cosine + j*Δj*col_cosine + k*Δk*normal
    #
    # so projecting the delta onto each axis and dividing by that axis's spacing
    # gives (i, j, k) - column, row, slice - in that order. The array is
    # (k, j, i), so the components are reversed only at the point where they reach
    # ``map_coordinates``. Dividing by a reversed spacing would scale the axes
    # wrongly and quietly produce a plausible image from the wrong geometry.
    basis = np.array([geometry.row_cosine, geometry.col_cosine, geometry.normal])
    index_spacing = np.array(
        [geometry.col_spacing_mm, geometry.row_spacing_mm, geometry.slice_spacing_mm]
    )

    def to_index(points: np.ndarray) -> np.ndarray:
        delta = points - origin
        ijk = (delta @ basis) / index_spacing
        return ijk[..., ::-1]

    applied: dict = {}
    if slab is None:
        points = (
            center[None, None, :]
            + gu[..., None] * uu[None, None, :]
            + gv[..., None] * vv[None, None, :]
        )
        indices = to_index(points)
        sampled = ndimage.map_coordinates(
            array, indices.reshape(-1, 3).T, order=1, mode="nearest"
        ).reshape(rows, cols)
        inside = np.ones((rows, cols), dtype=bool)
    else:
        mode, thickness_mm = slab
        slice_spacing = geometry.slice_spacing_mm
        half = max(1, int(round(thickness_mm / (2 * slice_spacing))))
        # Slab normal offsets along `n`, at the acquisition's slice spacing.
        layers = np.arange(-half, half + 1) * slice_spacing
        stack = np.empty((layers.size, rows, cols), dtype=np.float32)
        for index, offset in enumerate(layers):
            points = (
                center[None, None, :]
                + gu[..., None] * uu[None, None, :]
                + gv[..., None] * vv[None, None, :]
                + offset * n[None, None, :]
            )
            indices = to_index(points)
            stack[index] = ndimage.map_coordinates(
                array, indices.reshape(-1, 3).T, order=1, mode="nearest"
            ).reshape(rows, cols)
        if mode == "mip":
            sampled = stack.max(axis=0)
        elif mode == "minip":
            sampled = stack.min(axis=0)
        else:
            sampled = stack.mean(axis=0)
        applied = {
            "mode": mode,
            "thickness_mm": round(layers.size * slice_spacing, 3),
            "requested_thickness_mm": thickness_mm,
            "slices_used": int(layers.size),
        }
        inside = np.ones((rows, cols), dtype=bool)

    # Shrink to the requested output size, keeping the aspect ratio.
    if max(rows, cols) > out_size:
        factor = out_size / max(rows, cols)
        new_rows = max(1, int(round(rows * factor)))
        new_cols = max(1, int(round(cols * factor)))
        sampled = np.asarray(
            ndimage.zoom(sampled, (new_rows / rows, new_cols / cols), order=1)
        )
        inside = np.asarray(
            ndimage.zoom(inside.astype(np.float32), (new_rows / rows, new_cols / cols), order=0)
        ) > 0.5
        rows, cols = new_rows, new_cols
        step = step / factor

    width_mm_used = cols * step
    del width_mm_used
    affine = {
        "pixel_origin": {
            "x": float(center[0] - (cols - 1) / 2.0 * step * uu[0] - (rows - 1) / 2.0 * step * vv[0]),
            "y": float(center[1] - (cols - 1) / 2.0 * step * uu[1] - (rows - 1) / 2.0 * step * vv[1]),
            "z": float(center[2] - (cols - 1) / 2.0 * step * uu[2] - (rows - 1) / 2.0 * step * vv[2]),
        },
        "column_step_mm": [float(step * value) for value in uu],
        "row_step_mm": [float(step * value) for value in vv],
    }
    return sampled, inside, {**applied, "affine": affine}, step


def _patient_to_pixel(
    point_mm: tuple[float, float, float],
    *,
    center_mm: tuple[float, float, float],
    u: tuple[float, float, float],
    v: tuple[float, float, float],
    step_mm: float,
    rows: int,
    cols: int,
) -> tuple[float, float]:
    delta = np.array(point_mm) - np.array(center_mm)
    column = float(delta @ np.array(u)) / step_mm + (cols - 1) / 2.0
    row = float(delta @ np.array(v)) / step_mm + (rows - 1) / 2.0
    return row, column


def plane_position_mm(target: HarnessTarget, request) -> tuple[float, float, float]:  # noqa: ANN001
    """Where the requested plane sits, as a patient-space point."""
    geometry = target.geometry
    normal = plane_normal(target, request)
    if request.center_mm is not None:
        return request.center_mm
    if request.position_mm is None:
        # Default to the volume's centre.
        centre_voxel = (
            (geometry.cols - 1) / 2.0,
            (geometry.rows - 1) / 2.0,
            (geometry.slices - 1) / 2.0,
        )
        point = geometry.voxel_to_patient(*centre_voxel)
        return point.as_tuple()
    centre_voxel = (
        (geometry.cols - 1) / 2.0,
        (geometry.rows - 1) / 2.0,
        (geometry.slices - 1) / 2.0,
    )
    base = np.array(geometry.voxel_to_patient(*centre_voxel).as_tuple())
    return tuple(float(value) for value in base + np.array(normal) * request.position_mm)


def default_size_mm(target: HarnessTarget, normal: tuple[float, float, float]) -> tuple[float, float]:
    """A field of view that covers the volume in the plane."""
    geometry = target.geometry
    in_plane_axes = _inplane_axes(target, normal)
    extents = []
    for axis in in_plane_axes:
        projection = [
            (geometry.cols - 1) * geometry.col_spacing_mm * abs(axis[0]),
            (geometry.rows - 1) * geometry.row_spacing_mm * abs(axis[1]),
            (geometry.slices - 1) * geometry.slice_spacing_mm * abs(axis[2]),
        ]
        extents.append(sum(projection))
    width = max(1.0, max(extents))
    return (width, width * 1.0)


def montage_slices(target: HarnessTarget, request) -> list[int]:
    """The slice indices a montage shows, evenly spaced and numbered."""
    if request.montage_count is None:
        raise HarnessError("a montage needs montage_count")
    start = 0 if request.montage_start is None else int(request.montage_start)
    stop = target.array.shape[0] - 1 if request.montage_stop is None else int(request.montage_stop)
    if not (0 <= start < target.array.shape[0] and 0 <= stop < target.array.shape[0]):
        raise HarnessError("montage_start/montage_stop are outside the series")
    if stop < start:
        raise HarnessError("montage_stop must be at or after montage_start")
    count = int(request.montage_count)
    if count == 1:
        return [start]
    step = (stop - start) / (count - 1)
    return sorted({int(round(start + index * step)) for index in range(count)})


def _nice_grid_step(target_mm: float) -> float:
    for candidate in (1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0):
        if candidate >= target_mm:
            return candidate
    return 100.0


__all__ = [
    "_inplane_axes",
    "_nice_grid_step",
    "_patient_to_pixel",
    "_volume_samples",
    "default_size_mm",
    "montage_slices",
    "plane_normal",
    "plane_position_mm",
]
