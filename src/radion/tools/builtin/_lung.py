"""Lung segmentation from Hounsfield units.

Deliberately *not* a deep model. Two reasons:

1. Independence. If the density tool borrowed its mask from the segmentation
   model, "agreement" between them would be circular. Each tool derives its own
   evidence, so disagreement means something.
2. Auditability. Threshold + morphology can be explained to a clinician in one
   sentence, and it is deterministic on any CPU.

It is also the fallback that lets the whole pipeline run without downloading
model weights. Where a learned segmentation is available, it is run *as an
additional* tool, not as a replacement.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

LUNG_HU = -400.0
BODY_HU = -500.0
MIN_LUNG_ML = 150.0


@dataclass(frozen=True)
class LungMask:
    left: np.ndarray
    right: np.ndarray
    warnings: tuple[str, ...] = ()

    @property
    def combined(self) -> np.ndarray:
        return self.left | self.right

    @property
    def voxels_left(self) -> int:
        return int(self.left.sum())

    @property
    def voxels_right(self) -> int:
        return int(self.right.sum())


def body_mask(volume: np.ndarray) -> np.ndarray:
    """Everything that is not surrounding air, with internal air filled in.

    The z-padding is not cosmetic: a lung apex that touches the first or last
    slice is a border-connected air region, which ``binary_fill_holes`` will
    (correctly, but unhelpfully) treat as outside the body. Sealing the volume
    in z makes the lung an enclosed cavity, which is what it anatomically is.
    """
    mask = volume > BODY_HU
    # Close small gaps (e.g. skin/air boundary) then keep the largest component.
    mask = ndimage.binary_closing(mask, structure=np.ones((1, 5, 5)), iterations=2)
    labelled, count = ndimage.label(mask)
    if count == 0:
        return mask
    sizes = ndimage.sum(mask, labelled, range(1, count + 1))
    largest = int(np.argmax(sizes)) + 1
    body = labelled == largest
    padded = np.pad(body, ((1, 1), (0, 0), (0, 0)), mode="constant", constant_values=True)
    return ndimage.binary_fill_holes(padded)[1:-1]


def segment_lungs(volume: np.ndarray, voxel_volume_mm3: float, geometry=None) -> LungMask:
    warnings: list[str] = []
    body = body_mask(volume)
    candidate = (volume < LUNG_HU) & body
    candidate = ndimage.binary_opening(candidate, structure=np.ones((1, 3, 3)))
    candidate = ndimage.binary_closing(candidate, structure=np.ones((1, 5, 5)))

    labelled, count = ndimage.label(candidate)
    if count == 0:
        return LungMask(np.zeros_like(candidate), np.zeros_like(candidate), ("no aerated regions found",))

    sizes = ndimage.sum(candidate, labelled, range(1, count + 1))
    min_voxels = MIN_LUNG_ML * 1000.0 / max(voxel_volume_mm3, 1e-6)
    keep = [idx + 1 for idx, size in enumerate(sizes) if size >= min_voxels]

    if not keep:
        largest = int(np.argmax(sizes)) + 1
        warnings.append(
            f"no component reached {MIN_LUNG_ML:.0f} mL; using the largest aerated region "
            "(this may not be lung)"
        )
        keep = [largest]

    keep.sort(key=lambda idx: sizes[idx - 1], reverse=True)
    if len(keep) > 2:
        warnings.append(f"{len(keep)} aerated components >= threshold; using the two largest as lungs")
    keep = keep[:2]

    components = [labelled == idx for idx in keep]
    if len(components) == 2:
        # Laterality from patient-space X: DICOM LPS has +x to the patient's left.
        centres = [ndimage.center_of_mass(comp) for comp in components]
        if geometry is not None:
            # Patient-space x of each centre (centre_of_mass is (k, j, i)), so a
            # prone or flipped series keeps the right labels.
            xs = [geometry.voxel_to_patient(c[2], c[1], c[0]).x for c in centres]
        else:
            # Column means stand in for patient x only with standard axial IOP.
            xs = [_x_of(components[0], centres[0]), _x_of(components[1], centres[1])]
        left_index = 1 if xs[0] < xs[1] else 0
        left = components[left_index]
        right = components[1 - left_index]
    elif len(components) == 1:
        left = components[0]
        right = np.zeros_like(left)
        warnings.append("only one lung component found; laterality is not reliable")
    else:  # pragma: no cover - guarded above
        left = np.zeros_like(candidate)
        right = np.zeros_like(candidate)

    return LungMask(left=left, right=right, warnings=tuple(warnings))


def _x_of(component: np.ndarray, centre: tuple[float, float, float]) -> float:
    """Mean column index weighted by the component (a proxy for patient x)."""
    cols = np.nonzero(component)[2]
    return float(cols.mean()) if cols.size else float(centre[2])


def laterality_from_geometry(geometry_x: float, body_centre_x: float) -> str:
    """Patient-space laterality: +x is the patient's left in DICOM LPS."""
    return "left" if geometry_x >= body_centre_x else "right"
