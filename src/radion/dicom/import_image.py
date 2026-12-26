"""Wrap a plain raster image as a single-image DX DICOM.

Use this wrapper to open a research image that arrived as PNG or JPEG in the
reading room. It does not replace the source DICOM for a real study:

* no patient identifiers are written;
* no patient-space geometry is written (no PixelSpacing/ImagerPixelSpacing, so
  the ingest path records that sizes are in pixels);
* BodyPartExamined and ViewPosition are assumptions supplied by the caller.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import numpy as np
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

DX_SOP_CLASS = "1.2.840.10008.5.1.4.1.1.1.1"


# A chest radiograph is tens of megapixels at most. Refuse a header claiming
# far more before decoding, so a tiny crafted file cannot expand into
# gigabytes of pixels in memory.
MAX_RASTER_PIXELS = 100_000_000


def load_raster(path: Path) -> np.ndarray:
    """Read an image as a 2-D array, preserving 16-bit depth when present."""
    from PIL import Image

    try:
        opened = Image.open(path)
    except Image.DecompressionBombError as exc:
        raise ValueError(
            f"{path}: image exceeds the {MAX_RASTER_PIXELS} pixel limit; "
            "supply a smaller image and retry"
        ) from exc
    with opened as image:
        width, height = image.size
        if width <= 0 or height <= 0 or width * height > MAX_RASTER_PIXELS:
            raise ValueError(
                f"{path}: image is {width}x{height} pixels, over the "
                f"{MAX_RASTER_PIXELS} pixel limit; supply a smaller image and retry"
            )
        if image.mode in ("I;16", "I;16B", "I;16L", "I"):
            array = np.asarray(image).astype(np.uint16)
            return array
        return np.asarray(image.convert("L"))


def write_projection_dicom(
    source: Path,
    out_dir: Path,
    *,
    body_part: str = "CHEST",
    view: str = "PA",
    description: str | None = None,
) -> str:
    """Write ``source`` into ``out_dir`` as one DX instance; return the study UID."""
    pixels = load_raster(source)
    if pixels.ndim != 2:
        raise ValueError(f"{source}: expected a 2-D image, got shape {pixels.shape}")
    if pixels.size == 0:
        raise ValueError(f"{source}: empty image")

    bits = 16 if pixels.dtype == np.uint16 else 8
    out_dir.mkdir(parents=True, exist_ok=True)
    study_uid, series_uid, sop_uid = generate_uid(), generate_uid(), generate_uid()

    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = DX_SOP_CLASS
    meta.MediaStorageSOPInstanceUID = sop_uid
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.ImplementationClassUID = "1.2.826.0.1.3680043.8.498.1"

    dataset = FileDataset(str(out_dir / f"{sop_uid}.dcm"), {}, file_meta=meta, preamble=b"\0" * 128)
    dataset.SOPClassUID = DX_SOP_CLASS
    dataset.SOPInstanceUID = sop_uid
    dataset.StudyInstanceUID = study_uid
    dataset.SeriesInstanceUID = series_uid
    dataset.Modality = "DX"
    dataset.PatientName = ""
    dataset.PatientID = ""
    dataset.PatientBirthDate = ""
    dataset.StudyDate = "20000101"
    dataset.SeriesDate = "20000101"
    dataset.StudyDescription = description or "Imported raster (assumed frontal chest)"
    dataset.SeriesDescription = f"{view} chest"
    dataset.BodyPartExamined = body_part
    dataset.ViewPosition = view
    dataset.SeriesNumber = 1
    dataset.InstanceNumber = 1
    dataset.Rows, dataset.Columns = (int(value) for value in pixels.shape)
    dataset.SamplesPerPixel = 1
    dataset.PhotometricInterpretation = "MONOCHROME2"
    dataset.BitsAllocated = bits
    dataset.BitsStored = bits
    dataset.HighBit = bits - 1
    dataset.PixelRepresentation = 0
    # Deliberately no PixelSpacing / ImagerPixelSpacing: they would be invented
    # physical claims. The ingester records "sizes are in pixels, not mm".
    dataset.PixelData = pixels.astype(np.uint16 if bits == 16 else np.uint8).tobytes()
    dataset.save_as(dataset.filename, enforce_file_format=True)
    return study_uid


def image_to_dicom(source: Path, target: Path) -> str:
    """Write one raster image as a DX DICOM at ``target`` and return its study UID.
    Used by the Worklist single-image upload path (PNG/JPEG).
    """
    source = Path(source)
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="radion-image-") as tmp:
        study_uid = write_projection_dicom(
            source, Path(tmp), description=f"Imported image ({source.name})"
        )
        written = next(Path(tmp).glob("*.dcm"))
        shutil.move(str(written), target)
    return study_uid
