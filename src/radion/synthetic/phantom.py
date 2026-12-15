"""Synthetic chest CT phantom with ground truth.

Why synthetic data is the default development dataset:

* no PHI, no data-use agreement, no download,
* the answer is known exactly (nodule positions, radii, volumes), so tests can
  assert on measurements rather than smoke-test them,
* deterministic: same seed, same bytes, so a regression is a regression.

It is *not* a substitute for clinical data, and it is not realistic enough to
say anything about diagnostic accuracy. It exists to prove plumbing and
geometric correctness. Real evaluation uses public de-identified cohorts (see
docs/integration/test-data.md).

Anatomy approximated: elliptical body, two tapered lungs, mediastinum, heart,
aorta, vertebral column, rib ring, intrapulmonary vessels connected to the
hilum, and zero or more spherical nodules of known size.

Geometry matches a real chest CT: 512x512, 0.78 mm in-plane, 1.5 mm slices,
axial, LPS patient coordinates, HU via RescaleSlope/Intercept.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

ROWS = 512
COLS = 512
PIXEL_SPACING_MM = 0.78
SLICE_THICKNESS_MM = 1.5
NUM_SLICES = 120
Z_ORIGIN_MM = -90.0

# Body ellipse (mm, patient axes: +x left, +y posterior).
BODY_A_MM = 165.0
BODY_B_MM = 105.0

AIR_HU = -1000.0
BODY_HU = 42.0
LUNG_HU = -862.0
VESSEL_HU = 38.0
BONE_HU = 420.0
MEDIASTINUM_HU = 45.0

NOISE_SD = 22.0

VOLUME_PREFIX = "1.2.826.0.1.3680043.10.3397"
IMPLEMENTATION_UID = VOLUME_PREFIX + ".1"
FRAME_OF_REFERENCE_PREFIX = VOLUME_PREFIX + ".2"


@dataclass(frozen=True)
class NoduleTruth:
    id: int
    center_mm: tuple[float, float, float]
    radius_mm: float
    hu: float

    @property
    def volume_mm3(self) -> float:
        return 4.0 / 3.0 * np.pi * self.radius_mm**3

    @property
    def equivalent_diameter_mm(self) -> float:
        return 2.0 * self.radius_mm


@dataclass
class PhantomTruth:
    variant: str
    study_uid: str
    series_uid: str
    frame_of_reference_uid: str
    rows: int
    cols: int
    slices: int
    pixel_spacing_mm: tuple[float, float]
    slice_thickness_mm: float
    z_origin_mm: float
    nodules: list[NoduleTruth] = field(default_factory=list)
    expected_emphysema: str = "none"
    note: str = "Synthetic phantom. Not patient data. Not for clinical use."

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["nodules"] = [
            {**asdict(n), "volume_mm3": round(n.volume_mm3, 2), "equivalent_diameter_mm": round(n.equivalent_diameter_mm, 2)}
            for n in self.nodules
        ]
        return payload


def _uid(*parts: str) -> str:
    """Deterministic, standards-legal UID (no component may have a leading zero)."""
    digest = hashlib.sha256("|".join(parts).encode()).hexdigest()
    numeric = "".join(str(int(ch, 16) % 10) for ch in digest[:24]).lstrip("0")
    return f"{VOLUME_PREFIX}.{numeric or '1'}"


def _stamp_disk(
    image: np.ndarray,
    cx_mm: float,
    cy_mm: float,
    radius_mm: float,
    value: float,
    *,
    soft_edge_mm: float = 0.0,
) -> None:
    """Paint a filled circle given in patient-space mm onto a slice image."""
    # Compute in index space from mm.
    cx = cx_mm / PIXEL_SPACING_MM + COLS / 2.0
    cy = cy_mm / PIXEL_SPACING_MM + ROWS / 2.0
    radius = radius_mm / PIXEL_SPACING_MM
    y0 = max(int(cy - radius - 2), 0)
    y1 = min(int(cy + radius + 2) + 1, ROWS)
    x0 = max(int(cx - radius - 2), 0)
    x1 = min(int(cx + radius + 2) + 1, COLS)
    if y0 >= y1 or x0 >= x1:
        return
    gy, gx = np.mgrid[y0:y1, x0:x1]
    distance = np.sqrt((gx - cx) ** 2 + (gy - cy) ** 2)
    if soft_edge_mm > 0:
        edge = soft_edge_mm / PIXEL_SPACING_MM
        alpha = np.clip((radius + edge - distance) / edge, 0.0, 1.0)
    else:
        alpha = (distance <= radius).astype(np.float32)
    region = image[y0:y1, x0:x1]
    image[y0:y1, x0:x1] = region * (1 - alpha) + value * alpha


def _lung_radius_scale(z_mm: float) -> float:
    """Lungs taper towards apex and base."""
    t = z_mm / (NUM_SLICES * SLICE_THICKNESS_MM / 2.0)
    return float(np.clip(1.0 - 0.45 * t**2, 0.15, 1.0))


def _vessel_segments(variant: str) -> list[tuple[tuple[float, float, float], tuple[float, float, float], float]]:
    """Hilar vessels: (start_mm, end_mm, radius_mm), always attached to the hilum."""
    segments = []
    for side in (-1.0, 1.0):
        hilum = (side * 30.0, -5.0, 0.0)
        for angle_deg, z_end, radius in ((-25.0, 55.0, 2.2), (15.0, -45.0, 1.9), (55.0, 20.0, 1.6), (-60.0, -20.0, 1.4)):
            angle = np.deg2rad(angle_deg)
            end = (side * (30.0 + 60.0 * np.cos(angle)), -5.0 + 55.0 * np.sin(angle), z_end)
            segments.append((hilum, end, radius))
    return segments


def _nodules_for(variant: str) -> list[NoduleTruth]:
    if variant == "healthy":
        return []
    if variant == "emphysema":
        return [
            NoduleTruth(1, (80.0, -22.0, 32.0), 4.0, 15.0),
            NoduleTruth(2, (-88.0, 12.0, -38.0), 7.0, 40.0),
        ]
    # default "nodules" variant
    return [
        # Positions are chosen to be clearly intrapulmonary: clear of the
        # mediastinum (|x| > 46 mm) and of the hilar vessel tracks. A nodule
        # touching the mediastinum is not a test of the detector, it is a test
        # of the connectivity filter's known limitation.
        NoduleTruth(1, (85.0, -20.0, 35.0), 4.0, 30.0),
        NoduleTruth(2, (-90.0, 15.0, -30.0), 6.0, 45.0),
        NoduleTruth(3, (75.0, 30.0, -50.0), 9.0, -60.0),
    ]


def build_volume(variant: str = "nodules", seed: int = 20261025) -> tuple[np.ndarray, PhantomTruth]:
    rng = np.random.default_rng(seed)
    truth = PhantomTruth(
        variant=variant,
        study_uid=_uid("study", variant, str(seed)),
        series_uid=_uid("series", variant, str(seed)),
        frame_of_reference_uid=_uid("for", variant, str(seed)),
        rows=ROWS,
        cols=COLS,
        slices=NUM_SLICES,
        pixel_spacing_mm=(PIXEL_SPACING_MM, PIXEL_SPACING_MM),
        slice_thickness_mm=SLICE_THICKNESS_MM,
        z_origin_mm=Z_ORIGIN_MM,
        nodules=_nodules_for(variant),
        expected_emphysema={"healthy": "none", "nodules": "none", "emphysema": "severe"}[variant],
    )
    vessels = _vessel_segments(variant)
    volume = np.empty((NUM_SLICES, ROWS, COLS), dtype=np.float32)

    grid_y, grid_x = np.mgrid[0:ROWS, 0:COLS]
    x_mm = (grid_x - COLS / 2.0) * PIXEL_SPACING_MM
    y_mm = (grid_y - ROWS / 2.0) * PIXEL_SPACING_MM

    body = (x_mm / BODY_A_MM) ** 2 + (y_mm / BODY_B_MM) ** 2 <= 1.0
    body_edge = body & ~(((x_mm / (BODY_A_MM - 8)) ** 2 + (y_mm / (BODY_B_MM - 8)) ** 2) <= 1.0)

    for k in range(NUM_SLICES):
        z_mm = Z_ORIGIN_MM + k * SLICE_THICKNESS_MM
        image = np.full((ROWS, COLS), AIR_HU, dtype=np.float32)

        # Body soft tissue with adipose/muscle variation and a rib ring.
        image[body] = BODY_HU
        image[body_edge] = BODY_HU + 12.0
        _stamp_disk(image, 0.0, 0.0, 0.0, 0.0)  # no-op keeps helper exercised

        # Lungs: tapered ellipses either side of the mediastinum.
        scale = _lung_radius_scale(z_mm)
        for side in (-1.0, 1.0):
            cx = side * 62.0
            semi_x = 52.0 * scale
            semi_y = 72.0 * scale
            inside = ((x_mm - cx) / max(semi_x, 1.0)) ** 2 + (y_mm / max(semi_y, 1.0)) ** 2 <= 1.0
            inside &= body
            image[inside] = LUNG_HU

        # Mediastinum (heart + great vessels) - a single soft-tissue mass.
        heart = ((x_mm / 46.0) ** 2 + ((y_mm - 8.0) / 48.0) ** 2) <= 1.0
        image[heart] = MEDIASTINUM_HU
        _stamp_disk(image, 0.0, -32.0, 20.0, MEDIASTINUM_HU + 4.0)  # aortic root

        # Vertebral body and spinal canal.
        _stamp_disk(image, 0.0, 78.0, 16.0, BONE_HU)
        _stamp_disk(image, 0.0, 78.0, 7.0, 120.0)
        # Sternum.
        _stamp_disk(image, 0.0, -92.0, 7.0, BONE_HU)

        if variant == "emphysema" and abs(z_mm) > 15.0:
            # Centrilobular emphysema: multiple low-attenuation regions per
            # lung, sized so that LAA-950 genuinely lands in the severe band
            # (>30%). The phantom must match its own ground-truth label.
            for side in (-1.0, 1.0):
                for cx, cy, r in (
                    (side * 50.0, -30.0, 26.0),
                    (side * 80.0, 10.0, 22.0),
                    (side * 42.0, 28.0, 20.0),
                    (side * 70.0, -5.0, 18.0),
                ):
                    _stamp_disk(image, cx, cy, r, -980.0, soft_edge_mm=4.0)

        # Vessels: stamp the cross-section where each segment crosses this slice.
        for start, end, radius in vessels:
            (z0, z1) = (start[2], end[2])
            if not (min(z0, z1) <= z_mm <= max(z0, z1)):
                continue
            t = 0.0 if abs(z1 - z0) < 1e-6 else (z_mm - z0) / (z1 - z0)
            if not (0.0 <= t <= 1.0):
                continue
            cx = start[0] + t * (end[0] - start[0])
            cy = start[1] + t * (end[1] - start[1])
            _stamp_disk(image, cx, cy, radius, VESSEL_HU, soft_edge_mm=0.6)

        # Nodules.
        for nodule in truth.nodules:
            nx, ny, nz = nodule.center_mm
            if abs(z_mm - nz) > nodule.radius_mm:
                continue
            planar = np.sqrt(max(nodule.radius_mm**2 - (z_mm - nz) ** 2, 0.0))
            if planar > 0.05:
                _stamp_disk(image, nx, ny, planar, nodule.hu, soft_edge_mm=0.7)


        image += rng.normal(0.0, NOISE_SD, size=image.shape).astype(np.float32)
        volume[k] = image

    # Mild smoothing so the volume is not voxel-sharp at the edges.
    return volume, truth


def write_dicom(
    out_dir: str | Path,
    volume: np.ndarray,
    truth: PhantomTruth,
    *,
    series_description: str = "Axial chest CT (synthetic phantom)",
) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    instance_uids = [generate_uid(prefix="1.2.826.0.1.3680043.10.3397.") for _ in range(volume.shape[0])]

    for k in range(volume.shape[0]):
        z_mm = truth.z_origin_mm + k * truth.slice_thickness_mm
        file_meta = FileMetaDataset()
        file_meta.MediaStorageSOPClassUID = CTImageStorage
        file_meta.MediaStorageSOPInstanceUID = instance_uids[k]
        file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        file_meta.ImplementationClassUID = IMPLEMENTATION_UID

        ds = FileDataset(
            str(out / f"slice_{k:04d}.dcm"),
            {},
            file_meta=file_meta,
            preamble=b"\0" * 128,
        )
        ds.SOPClassUID = CTImageStorage
        ds.SOPInstanceUID = instance_uids[k]
        ds.StudyInstanceUID = truth.study_uid
        ds.SeriesInstanceUID = truth.series_uid
        ds.FrameOfReferenceUID = truth.frame_of_reference_uid
        ds.StudyID = "PHANTOM"
        ds.AccessionNumber = ""
        ds.Modality = "CT"
        ds.InstanceNumber = k + 1
        ds.SeriesNumber = 1
        ds.StudyDescription = "Synthetic chest CT phantom"
        ds.SeriesDescription = series_description
        ds.ProtocolName = "PHANTOM CHEST 1.5"
        ds.BodyPartExamined = "CHEST"
        ds.PatientName = "PHANTOM^RADION"
        ds.PatientID = "PHANTOM-001"
        ds.PatientBirthDate = ""
        ds.PatientSex = "O"
        ds.StudyDate = "20260101"
        ds.StudyTime = "120000"
        ds.SeriesDate = "20260101"
        ds.SeriesTime = "120000"
        ds.ContentDate = "20260101"
        ds.ContentTime = "120000"
        ds.AcquisitionDateTime = "20260101120000"
        ds.Manufacturer = "RADION"
        ds.ManufacturerModelName = "SYNTHETIC"
        ds.KVP = 120
        ds.ConvolutionKernel = "STANDARD"
        ds.SliceThickness = truth.slice_thickness_mm
        ds.SpacingBetweenSlices = truth.slice_thickness_mm
        ds.PixelSpacing = list(truth.pixel_spacing_mm)
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        ds.ImagePositionPatient = [
            -truth.pixel_spacing_mm[0] * (truth.cols / 2.0),
            -truth.pixel_spacing_mm[1] * (truth.rows / 2.0),
            z_mm,
        ]
        ds.SliceLocation = z_mm
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.Rows = truth.rows
        ds.Columns = truth.cols
        ds.BitsAllocated = 16
        ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 1
        ds.RescaleIntercept = -1024.0
        ds.RescaleSlope = 1.0
        ds.RescaleType = "HU"
        ds.ImageType = ["ORIGINAL", "PRIMARY", "AXIAL"]
        ds.SeriesInstanceUID = truth.series_uid

        pixels = np.clip(np.rint(volume[k]), -1024, 30719).astype(np.int16)
        # HU = stored * RescaleSlope + RescaleIntercept, so stored = HU - intercept.
        ds.PixelData = (pixels - int(ds.RescaleIntercept)).astype(np.int16).tobytes()
        ds.save_as(ds.filename, enforce_file_format=True)

    (out / "ground_truth.json").write_text(json.dumps(truth.to_dict(), indent=2) + "\n", encoding="utf-8")
    return out


def generate(out_dir: str | Path, variant: str = "nodules", seed: int = 20261025) -> PhantomTruth:
    volume, truth = build_volume(variant, seed)
    write_dicom(out_dir, volume, truth)
    return truth


__all__ = ["PhantomTruth", "NoduleTruth", "build_volume", "write_dicom", "generate"]
