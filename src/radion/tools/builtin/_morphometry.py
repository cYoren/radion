"""Shared morphometry.

Both nodule tools measure the same quantities. Sharing the implementations is
not just DRY: it guarantees that a disagreement between two detectors is a
disagreement about *lesion delineation*, not about how sphericity or diameter is
computed. If the two tools used different formulas, a "conflict" would be an
artefact of our own code.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from radion.domain.geometry import VolumeGeometry


def surface_area(component: np.ndarray, spacing_mm: tuple[float, float, float]) -> float:
    """Exposed-face area, using true anisotropic voxel face areas."""
    dk, dj, di = spacing_mm
    padded = np.pad(component, 1, mode="constant", constant_values=False)
    inner = padded[1:-1, 1:-1, 1:-1]
    faces_k = int(np.sum(inner & ~padded[:-2, 1:-1, 1:-1])) + int(
        np.sum(inner & ~padded[2:, 1:-1, 1:-1])
    )
    faces_j = int(np.sum(inner & ~padded[1:-1, :-2, 1:-1])) + int(
        np.sum(inner & ~padded[1:-1, 2:, 1:-1])
    )
    faces_i = int(np.sum(inner & ~padded[1:-1, 1:-1, :-2])) + int(
        np.sum(inner & ~padded[1:-1, 1:-1, 2:])
    )
    return float(faces_k * (dj * di) + faces_j * (dk * di) + faces_i * (dk * dj))


def sphericity(component: np.ndarray, volume_mm3: float, spacing_mm: tuple[float, float, float]) -> float:
    area = surface_area(component, spacing_mm)
    if area <= 0 or volume_mm3 <= 0:
        return 0.0
    return float((np.pi ** (1.0 / 3.0)) * (6.0 * volume_mm3) ** (2.0 / 3.0) / area)


def max_axial_diameter(component: np.ndarray, col_mm: float, row_mm: float) -> float:
    best = 0.0
    pixel_area = col_mm * row_mm
    for slice_index in range(component.shape[0]):
        area_voxels = float(component[slice_index].sum())
        if area_voxels <= 0:
            continue
        best = max(best, 2.0 * float(np.sqrt(area_voxels * pixel_area / np.pi)))
    return best


def pca_longest_axis(component: np.ndarray, spacing: tuple[float, float, float]) -> float:
    coords = np.argwhere(component).astype(np.float64)
    if coords.shape[0] < 4:
        return 0.0
    coords *= np.array(spacing)
    centred = coords - coords.mean(axis=0)
    eigenvalues = np.linalg.eigvalsh(np.cov(centred, rowvar=False))
    largest = float(max(eigenvalues[-1], 0.0))
    # For a uniform solid sphere of radius r, variance along an axis is r^2/5.
    return float(2.0 * np.sqrt(5.0 * largest))


def equivalent_diameter(volume_mm3: float) -> float:
    return float((6.0 * volume_mm3 / np.pi) ** (1.0 / 3.0))


def spacing_tuple(geometry: VolumeGeometry) -> tuple[float, float, float]:
    return (geometry.slice_spacing_mm, geometry.row_spacing_mm, geometry.col_spacing_mm)


def body_center_x(body: np.ndarray, geometry: VolumeGeometry) -> float:
    """Patient-space x of the body midline, used for laterality."""
    centre = ndimage.center_of_mass(body)
    if centre is None or not np.isfinite(centre).all():
        centre = (body.shape[0] // 2, body.shape[1] // 2, body.shape[2] // 2)
    k, j, i = (int(round(value)) for value in centre)
    return geometry.voxel_to_patient(i, j, k).x


def centroid(component: np.ndarray, offset: tuple[int, int, int] = (0, 0, 0)) -> tuple[int, int, int]:
    coords = np.argwhere(component)
    local = coords.mean(axis=0)
    return (
        int(round(offset[0] + local[0])),
        int(round(offset[1] + local[1])),
        int(round(offset[2] + local[2])),
    )
