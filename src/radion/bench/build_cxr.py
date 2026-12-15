"""A chest-radiograph pack from a public set with heart and lung contours.

Dataset: the **SCR database** of the JSRT images (Bram van Ginneken, Zenodo record
7056076, CC-BY-4.0). It ships 247 chest radiographs at 1024 x 1024 with a mask for
each, plus polygon ``.pfs`` files for the right lung, left lung, heart and both
clavicles. That is enough for two task families with a real reference standard:

* **cardiothoracic ratio** — heart width over thoracic width, from the heart mask
  and the union of the two lungs;
* **lung field area** — the projected area of both lungs, in mm².

Why this matters for phase B2: a radiograph has no patient-space geometry, so the
whole point is that the instrument refuses a length without a stated spacing. The
pack states one, records that it is an assumption about the digitisation, and the
tasks that need millimetres say so.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from radion.config import Settings, get_settings

from . import build, derive
from .build import PackWriter
from .models import (
    AnswerSpec,
    Budget,
    DatasetLicence,
    PackMeta,
    TargetHint,
    Task,
    TaskAnswer,
    Tolerance,
)

SCR_LICENCE = DatasetLicence(
    name="SCR database (JSRT chest radiographs with anatomical contours)",
    source="https://zenodo.org/records/7056076 (Bram van Ginneken)",
    licence="CC-BY-4.0",
    commercial_use=True,
    redistribution="derived-answers",
    retrieved="2026-11-12",
    notes=(
        "247 frontal chest radiographs with right/left lung, heart and clavicle contours, "
        "published for evaluating anatomical segmentation. Attribution required. The images "
        "are not republished in the pack: a fetch pointer is shipped instead."
    ),
)

#: The SCR record ships its contours on the 1024 x 1024 grid (0.171 mm per pixel)
#: but its JPEGs are 256 x 256 copies of the same field, so one pixel of the image
#: we actually measure is 0.171 x 4 = 0.684 mm. The source records no
#: PixelSpacing at all, and a length without a stated spacing must be refused, so
#: the assumption is written down here and repeated in every task that uses it.
SCR_CONTOUR_GRID = 1024
SCR_FIELD_MM = 0.171 * SCR_CONTOUR_GRID
SCR_PIXEL_SPACING_MM = SCR_FIELD_MM / 256


def _parse_pfs(path: Path) -> dict[str, list[tuple[float, float]]]:
    """Read the ``.pfs`` contour format: labelled blocks of ``{ x, y }`` points."""
    text = path.read_text(encoding="utf-8")
    contours: dict[str, list[tuple[float, float]]] = {}
    blocks = re.findall(r"\[Label=([^\]]+)\](.*?)(?=\[Label=|\Z)", text, re.S)
    for label, body in blocks:
        points = [
            (float(x), float(y))
            for x, y in re.findall(r"\{\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\}", body)
        ]
        if len(points) >= 3:
            contours[label.strip()] = points
    return contours


def _rasterise(
    points: list[tuple[float, float]], shape: tuple[int, int]
) -> np.ndarray:
    """Fill a closed contour into a boolean mask, at the contour's own resolution."""
    from PIL import Image, ImageDraw

    rows, cols = shape
    image = Image.new("L", (cols, rows), 0)
    ImageDraw.Draw(image).polygon(points, fill=1)
    return np.asarray(image) > 0


def _write_radiograph_dicom(
    out: Path,
    pixels: np.ndarray,
    *,
    pixel_spacing_mm: float,
    study_uid: str,
    series_uid: str,
    description: str,
) -> Path:
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import DigitalXRayImageStorageForPresentation, ExplicitVRLittleEndian

    out.mkdir(parents=True, exist_ok=True)
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = DigitalXRayImageStorageForPresentation
    meta.MediaStorageSOPInstanceUID = f"{series_uid}.1"
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.ImplementationClassUID = "1.2.826.0.1.3680043.8.498.3"
    dataset = FileDataset(
        str(out / "image.dcm"), {}, file_meta=meta, preamble=b"\0" * 128
    )
    dataset.SOPClassUID = DigitalXRayImageStorageForPresentation
    dataset.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    dataset.StudyInstanceUID = study_uid
    dataset.SeriesInstanceUID = series_uid
    dataset.Modality = "DX"
    dataset.PatientName = ""
    dataset.PatientID = ""
    dataset.PatientBirthDate = ""
    dataset.StudyDate = "20000101"
    dataset.SeriesDate = "20000101"
    dataset.StudyDescription = description
    dataset.SeriesDescription = description
    dataset.BodyPartExamined = "CHEST"
    dataset.ViewPosition = "PA"
    dataset.SeriesNumber = 1
    dataset.InstanceNumber = 1
    dataset.Rows, dataset.Columns = (int(value) for value in pixels.shape)
    dataset.SamplesPerPixel = 1
    dataset.PhotometricInterpretation = "MONOCHROME2"
    dataset.BitsAllocated = 8
    dataset.BitsStored = 8
    dataset.HighBit = 7
    dataset.PixelRepresentation = 0
    # A stated spacing, because the pack's tasks measure in millimetres and the
    # ingest path must not invent one. `ImagerPixelSpacing` is the honest tag: it
    # is detector-plane spacing, not magnification-corrected.
    dataset.ImagerPixelSpacing = [float(pixel_spacing_mm), float(pixel_spacing_mm)]
    dataset.PixelData = pixels.astype(np.uint8).tobytes()
    dataset.save_as(dataset.filename, enforce_file_format=True)
    return out


def build_radiograph_mask_pack(
    source: str | Path,
    out: str | Path,
    *,
    settings: Settings | None = None,
    pack_id: str = "cxr-scr",
    version: str = "1.0.0",
    limit: int = 0,
    pixel_spacing_mm: float | None = None,
) -> build.BuiltPack:
    """Build the radiograph pack from an unpacked SCR record.

    ``source`` holds ``jpg/`` (one ``.jpg`` per case) and ``landmarks/`` (one
    ``.pfs`` per case with the lung, heart and clavicle contours).
    """
    settings = settings or get_settings()
    root = Path(source)
    images = _pick_dir(root, "jpg")
    contours_dir = _pick_dir(root, "landmarks")

    cases = sorted(path.stem for path in contours_dir.glob("*.pfs"))
    if not cases:
        raise FileNotFoundError(f"{contours_dir} holds no .pfs contours")
    if limit:
        cases = cases[:limit]

    meta = PackMeta(
        id=pack_id,
        version=version,
        title="SCR / JSRT chest radiographs: cardiothoracic ratio and lung area",
        modalities=("CR", "DX"),
        families=("cardiothoracic-ratio", "lung-area"),
        licences=(SCR_LICENCE,),
        default_budget=Budget(max_calls=30, max_images=12, max_seconds=300.0),
        salt=f"{pack_id}-{version}",
        hidden_fraction=0.3,
        notes=(
            f"The source records no pixel spacing. Its contours are drawn on a "
            f"{SCR_CONTOUR_GRID} x {SCR_CONTOUR_GRID} grid of a {SCR_FIELD_MM:.0f} mm field; "
            f"the images here are 256 x 256 copies of the same field, so the pack states "
            f"{SCR_PIXEL_SPACING_MM:.4f} mm per image pixel as an explicit assumption. Every "
            "task that depends on it says so. Without a stated spacing a length must be "
            "refused, which is why this is written down instead of left implicit."
        ),
    )
    writer = PackWriter(meta, Path(out), settings=settings)

    for case in cases:
        image_path = _find_image(images, case)
        contour_path = contours_dir / f"{case}.pfs"
        if image_path is None or not contour_path.is_file():
            continue
        pixels = _read_grey(image_path)
        shape = pixels.shape
        spacing = float(pixel_spacing_mm) if pixel_spacing_mm else SCR_FIELD_MM / shape[1]
        contours = _parse_pfs(contour_path)
        if "heart" not in contours:
            continue
        # The contours are in the source's contour grid; scale them onto the image
        # we measure. One scale factor, computed from the image width, so a
        # different copy of the same film keeps its physical size.
        scale = shape[1] / SCR_CONTOUR_GRID
        contours = {
            label: [(x * scale, y * scale) for x, y in points]
            for label, points in contours.items()
        }
        heart = _rasterise(contours["heart"], shape)
        lungs = [
            _rasterise(contours[label], shape)
            for label in ("right lung", "left lung")
            if label in contours
        ]
        if not lungs:
            continue
        both_lungs = np.logical_or.reduce(lungs)
        thorax = both_lungs | heart
        if heart.sum() < 200 or both_lungs.sum() < 2000:
            continue

        study_uid = f"1.2.826.0.1.3680043.10.3399.{abs(hash(case)) % 10**18}"
        series_uid = f"{study_uid}.1"
        written = _write_radiograph_dicom(
            Path(settings.work_dir) / "bench-build" / "cxr" / case,
            pixels,
            pixel_spacing_mm=spacing,
            study_uid=study_uid,
            series_uid=series_uid,
            description=f"SCR {case}",
        )
        writer.add_study_directory(study_uid, written)

        from radion.domain.geometry import VolumeGeometry

        geometry = VolumeGeometry(
            frame_of_reference_uid=f"radion.projection.{series_uid}",
            rows=int(shape[0]),
            cols=int(shape[1]),
            slices=1,
            row_spacing_mm=spacing,
            col_spacing_mm=spacing,
            slice_spacing_mm=1.0,
            orientation=(1.0, 0.0, 0.0, 0.0, 1.0, 0.0),
            origin=(0.0, 0.0, 0.0),
        )
        heart_mask = heart[np.newaxis]
        thorax_mask = thorax[np.newaxis]
        lung_mask = both_lungs[np.newaxis]

        heart_width = derive.width_mm(heart_mask, geometry, axis="x")
        thorax_width = derive.width_mm(thorax_mask, geometry, axis="x")
        ctr = derive.width_ratio(
            heart_mask, thorax_mask, geometry, axis="x", name="cardiothoracic_ratio"
        )

        heart_name = writer.add_reference_mask(f"{pack_id}.{case}.ctr-heart", heart_mask)
        thorax_name = writer.add_reference_mask(f"{pack_id}.{case}.ctr-thorax", thorax_mask)
        lung_name = writer.add_reference_mask(f"{pack_id}.{case}.lung-area", lung_mask)

        writer.add_task(
            Task(
                id=f"{pack_id}.{case}.ctr",
                family="cardiothoracic-ratio",
                skill="measure",
                modality="DX",
                study=study_uid,
                question=(
                    "What is the cardiothoracic ratio on this frontal chest radiograph? "
                    "Measure the widest transverse cardiac diameter and the widest internal "
                    "thoracic diameter and report their ratio."
                ),
                definition=build._definition_for("cardiothoracic-ratio"),
                answer=AnswerSpec(kind="scalar", unit="ratio", quantity="ratio"),
                tolerance=Tolerance(
                    abs=0.04,
                    reason=(
                        "four hundredths: inter-observer variation in placing the cardiac "
                        "and thoracic borders on a chest film is a few millimetres each, "
                        "which is 0.02-0.04 of the ratio at this field size"
                    ),
                ),
                target_hint=TargetHint(
                    kind="bbox",
                    bbox_mm=_bbox_of(heart_mask, geometry),
                ),
                split="public",
                patient_key=case,
            ),
            TaskAnswer(
                task_id=f"{pack_id}.{case}.ctr",
                kind="scalar",
                value=round(ctr.value, 6),
                unit="ratio",
                mask=heart_name,
                derived_by=ctr.name,
                source=f"SCR {case}: heart and lung contours by the dataset's authors",
                extra={
                    "heart_width_mm": round(heart_width.value, 3),
                    "thorax_width_mm": round(thorax_width.value, 3),
                    "thorax_mask": thorax_name,
                    "pixel_spacing_mm": spacing,
                },
            ),
        )

        writer.add_task(
            Task(
                id=f"{pack_id}.{case}.lung-area",
                family="lung-area",
                skill="measure",
                modality="DX",
                study=study_uid,
                question=(
                    "What is the projected area of both lung fields, in mm2, on this frontal "
                    "chest radiograph?"
                ),
                definition=build._definition_for("lung-field-area"),
                answer=AnswerSpec(kind="scalar", unit="mm2", quantity="area"),
                tolerance=Tolerance(
                    rel=0.10,
                    reason=(
                        "ten percent: the lung field's lower border is the least reproducible "
                        "part of the contour, and the dataset's own annotations differ from a "
                        "second observer's there by more than the rest of the border"
                    ),
                ),
                target_hint=TargetHint(kind="bbox", bbox_mm=_bbox_of(lung_mask, geometry)),
                split="public",
                patient_key=case,
            ),
            TaskAnswer(
                task_id=f"{pack_id}.{case}.lung-area",
                kind="scalar",
                value=round(derive.area_mm2(lung_mask, geometry).value, 4),
                unit="mm2",
                mask=lung_name,
                derived_by=f"area_mm2@{derive.VERSION}",
                source=f"SCR {case}: lung contours by the dataset's authors",
                extra={"pixels": int(lung_mask.sum()), "pixel_spacing_mm": spacing},
            ),
        )

    return writer.write()


def _pick_dir(root: Path, name: str) -> Path:
    direct = root / name
    if direct.is_dir():
        return direct
    nested = root / name / name
    if nested.is_dir():
        return nested
    matches = list(root.rglob(name))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"{root} has no {name}/ directory")


def _find_image(images: Path, case: str) -> Path | None:
    for suffix in (".jpg", ".jpeg", ".png", ".tif", ".tiff"):
        candidate = images / f"{case}{suffix}"
        if candidate.is_file():
            return candidate
    matches = list(images.glob(f"{case}.*"))
    return matches[0] if matches else None


def _read_grey(path: Path) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as image:
        return np.asarray(image.convert("L"))


def _bbox_of(
    mask: np.ndarray, geometry
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:  # noqa: ANN001
    indices = np.argwhere(mask)
    k0, j0, i0 = (int(value) for value in indices.min(axis=0))
    k1, j1, i1 = (int(value) for value in indices.max(axis=0))
    bbox = geometry.voxel_bbox_to_patient((k0, j0, i0), (k1, j1, i1))
    return bbox.min, bbox.max


__all__ = ["SCR_PIXEL_SPACING_MM", "build_radiograph_mask_pack", "_parse_pfs"]
