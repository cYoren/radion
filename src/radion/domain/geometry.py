"""Geometry: the bridge between voxels, millimetres and DICOM instances.

Every spatial claim in the evidence graph is expressed in one of two spaces:

* ``patient`` - DICOM patient coordinates (LPS, millimetres), tied to a
  Frame of Reference UID. This is what DICOM SR ``SCOORD3D`` needs and what
  makes a finding comparable across series.
* ``voxel`` - zero-based ``(i, j, k)`` index into the ingested volume, where
  ``i`` is the column index, ``j`` the row index and ``k`` the slice index.

Index conversion is explicit here and nowhere else. Getting this wrong is the
classic way to put a bounding box on the wrong organ, so it is implemented in
one place, with a round-trip test.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field, model_validator


class InstanceRef(BaseModel):
    """A specific SOP instance (optionally a specific frame)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sop_instance_uid: str
    series_uid: str
    frame: int | None = Field(default=None, ge=0)


class VoxelPoint(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    i: int = Field(ge=0)
    j: int = Field(ge=0)
    k: int = Field(ge=0)


class PatientPoint(BaseModel):
    """DICOM patient coordinate, LPS, millimetres."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    x: float
    y: float
    z: float

    def as_tuple(self) -> tuple[float, float, float]:
        return (self.x, self.y, self.z)

    def distance_to(self, other: PatientPoint) -> float:
        return math.dist(self.as_tuple(), other.as_tuple())


class BoundingBoxMM(BaseModel):
    """Axis-aligned bounding box in patient space (LPS mm)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    min: tuple[float, float, float]
    max: tuple[float, float, float]

    @model_validator(mode="after")
    def _ordered(self) -> BoundingBoxMM:
        if any(lo > hi for lo, hi in zip(self.min, self.max, strict=True)):
            raise ValueError("bounding box min must be <= max on every axis")
        return self

    @property
    def center(self) -> PatientPoint:
        return PatientPoint(
            x=(self.min[0] + self.max[0]) / 2,
            y=(self.min[1] + self.max[1]) / 2,
            z=(self.min[2] + self.max[2]) / 2,
        )

    @property
    def diagonal_mm(self) -> float:
        return math.dist(self.min, self.max)


class MaskRef(BaseModel):
    """A labelled mask stored as a content-addressed artifact.

    ``artifact_id`` is the SHA-256 of the mask array bytes (see
    :mod:`radion.storage.artifacts`). ``segment_number`` is the DICOM SEG
    segment this mask becomes, so a report can link to the exact segment a PACS
    will display.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    artifact_id: str
    segment_number: int = Field(ge=1)
    label: str
    num_voxels: int = Field(ge=0)
    voxel_volume_mm3: float | None = None


class GeometryRef(BaseModel):
    """Where an observation lives in the image.

    ``instances`` is what makes click-to-source possible: it names the exact
    SOP instances the evidence came from. ``point``/``bbox`` are in patient
    space; ``voxel`` is the index in the source volume.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    frame_of_reference_uid: str
    point: PatientPoint | None = None
    voxel: VoxelPoint | None = None
    bbox: BoundingBoxMM | None = None
    instances: tuple[InstanceRef, ...] = ()
    mask: MaskRef | None = None

    @property
    def has_pixel_evidence(self) -> bool:
        return bool(self.instances) and (self.point is not None or self.bbox is not None or self.mask is not None)


@dataclass(frozen=True)
class VolumeGeometry:
    """Affine mapping for an ingested volume, shape ``(k, j, i)``.

    Implements the standard DICOM pixel-to-patient equation
    ``P = S + i*Δi*X + j*Δj*Y + k*Δk*Z`` where ``X`` and ``Y`` are the row and
    column direction cosines from Image Orientation (Patient) and ``Δi``/``Δj``
    are the column/row spacings from Pixel Spacing.
    """

    frame_of_reference_uid: str
    rows: int
    cols: int
    slices: int
    row_spacing_mm: float
    col_spacing_mm: float
    slice_spacing_mm: float
    orientation: tuple[float, float, float, float, float, float]
    origin: tuple[float, float, float]
    # False when the source carried no pixel spacing and 1 mm/px was assumed:
    # sizes are then in pixels, and nothing may draw a millimetre scale.
    spacing_known: bool = True

    def __post_init__(self) -> None:
        if self.rows <= 0 or self.cols <= 0 or self.slices <= 0:
            raise ValueError("volume dimensions must be positive")
        for name in ("row_spacing_mm", "col_spacing_mm", "slice_spacing_mm"):
            value = getattr(self, name)
            if not (value > 0):
                raise ValueError(f"{name} must be > 0, got {value}")
        for name, sl in (("row", slice(0, 3)), ("column", slice(3, 6))):
            norm = math.sqrt(sum(c * c for c in self.orientation[sl]))
            if not (0.98 < norm < 1.02):
                raise ValueError(f"{name} direction cosines are not unit length (norm={norm:.3f})")
        dot = sum(a * b for a, b in zip(self.orientation[0:3], self.orientation[3:6], strict=True))
        if abs(dot) > 1e-2:
            raise ValueError(f"row and column cosines are not orthogonal (dot={dot:.3f})")

    @property
    def row_cosine(self) -> tuple[float, float, float]:
        return self.orientation[0:3]

    @property
    def col_cosine(self) -> tuple[float, float, float]:
        return self.orientation[3:6]

    @property
    def normal(self) -> tuple[float, float, float]:
        r = self.row_cosine
        c = self.col_cosine
        n = (
            r[1] * c[2] - r[2] * c[1],
            r[2] * c[0] - r[0] * c[2],
            r[0] * c[1] - r[1] * c[0],
        )
        return n

    @property
    def voxel_volume_mm3(self) -> float:
        return self.row_spacing_mm * self.col_spacing_mm * self.slice_spacing_mm

    def voxel_to_patient(self, i: float, j: float, k: float) -> PatientPoint:
        rc, cc, nc = self.row_cosine, self.col_cosine, self.normal
        di, dj, dk = self.col_spacing_mm, self.row_spacing_mm, self.slice_spacing_mm
        x = self.origin[0] + i * di * rc[0] + j * dj * cc[0] + k * dk * nc[0]
        y = self.origin[1] + i * di * rc[1] + j * dj * cc[1] + k * dk * nc[1]
        z = self.origin[2] + i * di * rc[2] + j * dj * cc[2] + k * dk * nc[2]
        return PatientPoint(x=x, y=y, z=z)

    def patient_to_voxel(self, point: PatientPoint) -> tuple[float, float, float]:
        """Invert the affine map (orthonormal basis, so a transpose solves it)."""
        rc, cc, nc = self.row_cosine, self.col_cosine, self.normal
        d = (
            point.x - self.origin[0],
            point.y - self.origin[1],
            point.z - self.origin[2],
        )
        i = sum(a * b for a, b in zip(d, rc, strict=True)) / self.col_spacing_mm
        j = sum(a * b for a, b in zip(d, cc, strict=True)) / self.row_spacing_mm
        k = sum(a * b for a, b in zip(d, nc, strict=True)) / self.slice_spacing_mm
        return (i, j, k)

    def voxel_bbox_to_patient(self, lo: tuple[int, int, int], hi: tuple[int, int, int]) -> BoundingBoxMM:
        """Convert an inclusive voxel bbox to patient space.

        ``lo``/``hi`` are ``(k, j, i)`` - array order, which is how masks and
        ``argwhere`` report indices. Passing ``(i, j, k)`` here silently swaps
        the slice axis; that is exactly the class of bug this method exists to
        prevent, so the order is stated in the signature's contract and covered
        by a round-trip test.
        """
        k0, j0, i0 = lo
        k1, j1, i1 = hi
        corners = [
            self.voxel_to_patient(i, j, k)
            for i in (i0, i1)
            for j in (j0, j1)
            for k in (k0, k1)
        ]
        xs = [c.x for c in corners]
        ys = [c.y for c in corners]
        zs = [c.z for c in corners]
        return BoundingBoxMM(min=(min(xs), min(ys), min(zs)), max=(max(xs), max(ys), max(zs)))

    def instance_index(self, k: int) -> int:
        return k


def orientation_from_ipp(ipp: list[float] | tuple[float, ...], iop: list[float] | tuple[float, ...]) -> tuple[float, ...]:
    """Compose ``(orientation, origin)`` from DICOM tags, validating them."""
    if len(ipp) != 3 or len(iop) != 6:
        raise ValueError("IPP must have 3 values and IOP must have 6")
    r = tuple(float(v) for v in iop[0:3])
    c = tuple(float(v) for v in iop[3:6])
    dot = sum(a * b for a, b in zip(r, c, strict=True))
    if abs(dot) > 1e-3:
        raise ValueError(f"Image Orientation (Patient) row/column cosines are not orthogonal (dot={dot:.4f})")
    return tuple(float(v) for v in ipp), tuple(float(v) for v in iop)
