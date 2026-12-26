"""Study upload (DICOM folder / zip / radiograph) and NIfTI-1 import.

Implements ``docs/READING-ROOM.md`` ("Upload and import"):

* **DICOM upload** — accepts ``.dcm`` files, a ``.zip`` archive of DICOM files,
  or a single PNG/JPEG chest radiograph; validates geometry through
  :func:`load_study`, stores a local working copy, pushes to the DICOMweb archive
  when reachable, and registers the study as ``restricted`` (ADR 0014).
* **NIfTI-1 import** — pure-Python ``.nii`` / ``.nii.gz`` reader requiring no
  extra package. Validates ``sform`` / ``qform`` affine and stated spatial units
  (``xyzt_units``), converts RAS to DICOM LPS geometry, materialises local slices
  so every harness instrument works identically, and marks ``from_dicom=False``
  so ``export_annotations`` refuses cleanly.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import math
import re
import shutil
import struct
import threading
import uuid
import zipfile
from datetime import date
from pathlib import Path

import numpy as np
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid

from radion.config import Settings, get_settings
from radion.dicom.ingest import DirectorySource, IngestError, load_study
from radion.pipeline.orchestrator import build_study_context
from radion.service import _stow_source, enqueue_analysis
from radion.storage.db import Store


class UploadError(ValueError):
    """A rejected upload or NIfTI import, carrying the reason for the caller."""


# A DICOM UID is digits and dots, at most 64 characters (PS3.5). Anything else
# in StudyInstanceUID is not a study identity, and joining it into a filesystem
# path would let an uploaded file choose where its bytes land, including an
# absolute path or a parent directory that the replace step then deletes.
_UID_RE = re.compile(r"[0-9]+(?:\.[0-9]+)*\Z")


def _validate_study_uid(study_uid: str) -> str:
    if len(study_uid) > 64 or not _UID_RE.fullmatch(study_uid):
        raise UploadError(
            f"StudyInstanceUID {study_uid!r} is not a valid DICOM UID; "
            "nothing was stored. Fix the UID in the source study and upload again."
        )
    return study_uid


def _contained_dest(base: Path, study_uid: str) -> Path:
    root = base.resolve()
    dest = (root / _validate_study_uid(study_uid)).resolve()
    if dest == root or not dest.is_relative_to(root):
        raise UploadError(
            f"StudyInstanceUID {study_uid!r} escapes the local study store; "
            "nothing was stored. Fix the UID in the source study and upload again."
        )
    return dest


_NIFTI_DTYPES: dict[int, str] = {
    2: "u1",
    4: "i2",
    8: "i4",
    16: "f4",
    64: "f8",
    256: "i1",
    512: "u2",
    768: "u4",
}

_MODALITY_SOP = {
    "CT": "1.2.840.10008.5.1.4.1.1.2",
    "MR": "1.2.840.10008.5.1.4.1.1.4",
    "CR": "1.2.840.10008.5.1.4.1.1.1",
    "DX": "1.2.840.10008.5.1.4.1.1.1.1",
    "PT": "1.2.840.10008.5.1.4.1.1.128",
}


# One lock per study uid: duplicate or concurrent uploads of the same study
# must serialize the replace of local_studies/<uid>, or they rmtree and move
# over each other and fail with OSError after partial registration.
_STUDY_LOCKS: dict[str, threading.Lock] = {}
_STUDY_LOCKS_GUARD = threading.Lock()


def _study_lock(study_uid: str) -> threading.Lock:
    with _STUDY_LOCKS_GUARD:
        return _STUDY_LOCKS.setdefault(study_uid, threading.Lock())


def ingest_uploaded_files(
    files: list[tuple[str, bytes]],
    *,
    settings: Settings | None = None,
    store: Store | None = None,
    analyse_async: bool = False,
) -> dict:
    """Unpack uploaded DICOM/zip/image bytes, ingest, stow if reachable, and register."""
    settings = settings or get_settings()
    store = store or Store(settings.database_url)
    if not files:
        raise UploadError("no files were uploaded")

    total = sum(len(data) for _, data in files)
    if total > settings.upload_max_bytes:
        raise UploadError(
            f"upload size ({total} bytes) exceeds limit ({settings.upload_max_bytes} bytes)"
        )

    staging = settings.work_dir / "uploads" / f"up_{uuid.uuid4().hex[:12]}"
    staging.mkdir(parents=True, exist_ok=True)
    try:
        for index, (filename, raw) in enumerate(files):
            safe_name = Path(filename or f"file_{index}").name
            lower = safe_name.lower()
            if lower.endswith(".zip"):
                _extract_zip_safely(raw, staging, limit_bytes=settings.upload_max_bytes)
            elif lower.endswith((".png", ".jpg", ".jpeg")) and len(files) == 1:
                from radion.dicom.import_image import image_to_dicom

                img_path = staging / safe_name
                img_path.write_bytes(raw)
                dcm_dir = staging / "wrapped"
                image_to_dicom(img_path, dcm_dir / "image.dcm")
                img_path.unlink(missing_ok=True)
            else:
                (staging / f"{index:04d}_{safe_name}").write_bytes(raw)

        try:
            source = DirectorySource(staging)
            study = load_study(source)
        except IngestError as exc:
            raise UploadError(str(exc)) from exc
        if not study.volumes:
            raise UploadError(
                "uploaded files contain no supported volumetric or projection series"
            )

        context = build_study_context(study)
        with _study_lock(context.study_uid):
            study_uid = context.study_uid
            dest = _contained_dest(settings.work_dir / "local_studies", study_uid)
            if dest.exists():
                shutil.rmtree(dest)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(staging), str(dest))

            local_source = DirectorySource(dest)
            store.upsert_study(
                {
                    "study_uid": study_uid,
                    "study_date": context.meta.study_date,
                    "description": context.meta.study_description or "Uploaded study",
                    "modality": context.classification.modality.value,
                    "body_region": context.classification.body_region.value,
                    "primary_series_uid": context.classification.primary_series_uid,
                    "classification": json.dumps(context.classification.model_dump(mode="json")),
                    "series": json.dumps([s.model_dump(mode="json") for s in context.meta.series]),
                    "data_class": "restricted",
                    "from_dicom": True,
                }
            )
            stowed, stow_error = _stow_source(local_source, study_uid, settings, store)
            warnings = list(study.warnings)
            if not stowed:
                warnings.append(
                    f"source images not stored in the archive: {stow_error}; "
                    "the local copy is registered and analysis can proceed"
                )
            store.audit(
                action="upload_study",
                study_uid=study_uid,
                detail={"files": len(files), "bytes": total, "data_class": "restricted"},
            )
            job_id = None
            if analyse_async:
                job_id = enqueue_analysis(
                    store=store,
                    study_uid=study_uid,
                    kind="study",
                    value=study_uid,
                )
            return {
                "study_uid": study_uid,
                "modality": context.classification.modality.value,
                "body_region": context.classification.body_region.value,
                "data_class": "restricted",
                "from_dicom": True,
                "series_count": len(context.meta.series),
                "warnings": warnings,
                "queued_job_id": job_id,
            }
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)


def _extract_zip_safely(
    raw: bytes, dest: Path, *, limit_bytes: int, max_entries: int = 10_000
) -> None:
    try:
        zf = zipfile.ZipFile(io.BytesIO(raw))
    except zipfile.BadZipFile as exc:
        raise UploadError(f"invalid zip archive: {exc}") from exc

    extracted = 0
    entries = 0
    root = dest.resolve()
    for info in zf.infolist():
        if info.is_dir():
            continue
        entries += 1
        if entries > max_entries:
            raise UploadError(
                f"zip archive has more than {max_entries} entries; "
                "split the study into smaller uploads and retry"
            )
        extracted += info.file_size
        if extracted > limit_bytes:
            raise UploadError("uncompressed zip exceeds upload size limit")
        target_path = (root / Path(info.filename).name).resolve()
        if not target_path.is_relative_to(root):
            raise UploadError("zip archive contains unsafe path")
        # Prefix with index hash so nested folders with same filenames (0001.dcm) do not collide.
        prefix = hashlib.sha256(info.filename.encode()).hexdigest()[:8]
        out_path = root / f"{prefix}_{Path(info.filename).name}"
        out_path.write_bytes(zf.read(info))


def parse_nifti1(
    raw: bytes,
    *,
    filename: str = "volume.nii",
    max_decompressed_bytes: int = 536_870_912,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Parse a NIfTI-1 volume, returning ``(array_zyx, affine_lps_4x4, unit_to_mm)``."""
    if filename.lower().endswith(".gz") or raw[:2] == b"\x1f\x8b":
        try:
            # Stream with a cap: gzip.decompress would happily expand a small
            # upload into gigabytes before any size check could run.
            with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
                raw = stream.read(max_decompressed_bytes + 1)
        except OSError as exc:
            raise UploadError(f"cannot decompress gzipped NIfTI: {exc}") from exc
        if len(raw) > max_decompressed_bytes:
            raise UploadError(
                f"decompressed NIfTI exceeds the {max_decompressed_bytes} byte limit; "
                "nothing was stored. Supply a smaller volume and retry."
            )

    if len(raw) < 352:
        raise UploadError("file is too short to be a NIfTI-1 volume")

    le_hdr = struct.unpack("<i", raw[:4])[0]
    be_hdr = struct.unpack(">i", raw[:4])[0]
    if le_hdr == 348:
        endian = "<"
    elif be_hdr == 348:
        endian = ">"
    else:
        raise UploadError(
            f"not a NIfTI-1 header (sizeof_hdr={le_hdr}, expected 348); NIfTI-2 or non-NIfTI refused"
        )

    magic = raw[344:348]
    if magic not in (b"n+1\x00", b"ni1\x00"):
        raise UploadError(f"invalid NIfTI magic {magic!r}")
    if magic == b"ni1\x00":
        raise UploadError("detached .hdr/.img pair refused; upload a single-file .nii or .nii.gz")

    dims = struct.unpack(f"{endian}8h", raw[40:56])
    ndim = dims[0]
    if ndim < 3 or dims[1] < 2 or dims[2] < 2 or dims[3] < 1:
        raise UploadError(f"NIfTI must be 3-D with positive dimensions, got dim={dims[:4]}")
    if ndim >= 4 and dims[4] > 1:
        raise UploadError(f"4-D NIfTI time series ({dims[4]} volumes) refused; supply one 3-D volume")
    if ndim > 4 or any(dim > 1 for dim in dims[5:]) or (ndim == 3 and dims[4] > 1):
        # Extra axes would be silently dropped, importing a different volume
        # than the file declares. Refuse instead of guessing which slice wins.
        raise UploadError(
            f"NIfTI declares extra dimensions dim={dims}; supply one 3-D volume"
        )
    nx, ny, nz = int(dims[1]), int(dims[2]), int(dims[3])

    datatype, _bitpix = struct.unpack(f"{endian}2h", raw[70:74])
    if datatype not in _NIFTI_DTYPES:
        raise UploadError(f"unsupported NIfTI datatype code {datatype}")

    pixdim = struct.unpack(f"{endian}8f", raw[76:108])
    vox_offset = int(round(struct.unpack(f"{endian}f", raw[108:112])[0]))
    scl_slope, scl_inter = struct.unpack(f"{endian}2f", raw[112:120])
    xyzt_units = struct.unpack(f"{endian}B", raw[123:124])[0]

    spatial_code = xyzt_units & 0x07
    unit_scales = {1: 1000.0, 2: 1.0, 3: 0.001}
    if spatial_code not in unit_scales:
        raise UploadError(
            "NIfTI header does not state valid spatial units (xyzt_units spatial code is 0/'unknown'); "
            "header must declare mm, m, or um"
        )
    unit_to_mm = unit_scales[spatial_code]

    qform_code, sform_code = struct.unpack(f"{endian}2h", raw[252:256])
    if sform_code <= 0 and qform_code <= 0:
        raise UploadError(
            "NIfTI header has neither sform_code > 0 nor qform_code > 0; uncalibrated voxel grid refused"
        )

    if sform_code > 0:
        srow_x = struct.unpack(f"{endian}4f", raw[280:296])
        srow_y = struct.unpack(f"{endian}4f", raw[296:312])
        srow_z = struct.unpack(f"{endian}4f", raw[312:328])
        affine_ras = np.array([srow_x, srow_y, srow_z, [0.0, 0.0, 0.0, 1.0]], dtype=np.float64)
    else:
        qb, qc, qd, qx, qy, qz = struct.unpack(f"{endian}6f", raw[256:280])
        qa_sq = max(0.0, 1.0 - (qb * qb + qc * qc + qd * qd))
        qa = math.sqrt(qa_sq)
        qfac = -1.0 if pixdim[0] < 0 else 1.0
        dx, dy, dz = float(pixdim[1]), float(pixdim[2]), float(pixdim[3]) * qfac
        if dx <= 0 or dy <= 0 or abs(dz) <= 0:
            raise UploadError(f"invalid NIfTI pixdim spacing {pixdim[1:4]}")
        rot = np.array(
            [
                [
                    qa * qa + qb * qb - qc * qc - qd * qd,
                    2 * (qb * qc - qa * qd),
                    2 * (qb * qd + qa * qc),
                ],
                [
                    2 * (qb * qc + qa * qd),
                    qa * qa + qc * qc - qb * qb - qd * qd,
                    2 * (qc * qd - qa * qb),
                ],
                [
                    2 * (qb * qd - qa * qc),
                    2 * (qc * qd + qa * qb),
                    qa * qa + qd * qd - qb * qb - qc * qc,
                ],
            ],
            dtype=np.float64,
        )
        affine_ras = np.eye(4, dtype=np.float64)
        affine_ras[:3, :3] = rot @ np.diag([dx, dy, dz])
        affine_ras[:3, 3] = [qx, qy, qz]

    if not np.all(np.isfinite(affine_ras)):
        raise UploadError("NIfTI affine contains non-finite values")
    det = float(np.linalg.det(affine_ras[:3, :3]))
    if abs(det) < 1e-8:
        raise UploadError("NIfTI affine is singular (determinant ~ 0); invalid geometry")

    # Convert spatial coordinates from NIfTI RAS (+R, +A, +S) in header units
    # into DICOM LPS (-R=+L, -A=+P, +S) in millimetres.
    affine_ras_mm = affine_ras.copy()
    affine_ras_mm[:3, :] *= unit_to_mm
    ras_to_lps = np.diag([-1.0, -1.0, 1.0, 1.0])
    affine_lps = ras_to_lps @ affine_ras_mm

    dtype = np.dtype(f"{endian}{_NIFTI_DTYPES[datatype]}")
    count = nx * ny * nz
    byte_len = count * dtype.itemsize
    if vox_offset < 348 or vox_offset + byte_len > len(raw):
        raise UploadError("NIfTI voxel payload is truncated")

    flat = np.frombuffer(raw, dtype=dtype, count=count, offset=vox_offset)
    # NIfTI stores x fastest, then y, then z (Fortran order for (nx, ny, nz)).
    arr_xyz = flat.reshape((nx, ny, nz), order="F").astype(np.float32)
    if math.isfinite(scl_slope) and scl_slope != 0.0:
        arr_xyz = arr_xyz * float(scl_slope) + (float(scl_inter) if math.isfinite(scl_inter) else 0.0)

    if not np.all(np.isfinite(arr_xyz)):
        raise UploadError(
            "NIfTI voxels contain NaN or infinite values; nothing was stored. "
            "Fix the source volume and import again."
        )

    # Transpose (i=x, j=y, k=z) -> (k, j, i) to match radion Volume convention.
    arr_kji = np.transpose(arr_xyz, (2, 1, 0)).copy()
    return arr_kji, affine_lps, unit_to_mm


def _ds_float(val: float) -> str:
    """Format a float as a valid PS3.5 DS string (<= 16 chars) without losing small magnitudes."""
    formatted = f"{float(val):.9g}"
    return formatted if len(formatted) <= 16 else f"{float(val):.7g}"


def import_nifti_volume(
    raw: bytes,
    *,
    modality: str,
    filename: str = "volume.nii.gz",
    description: str | None = None,
    settings: Settings | None = None,
    store: Store | None = None,
) -> dict:
    """Validate and import a NIfTI-1 volume with stated modality (``from_dicom=False``)."""
    settings = settings or get_settings()
    store = store or Store(settings.database_url)
    mod = (modality or "").strip().upper()
    if mod not in _MODALITY_SOP:
        raise UploadError(
            f"stated modality {modality!r} is not supported; state one of {sorted(_MODALITY_SOP)}"
        )
    if len(raw) > settings.upload_max_bytes:
        raise UploadError("NIfTI file exceeds upload size limit")

    arr_kji, affine_lps, _ = parse_nifti1(
        raw, filename=filename, max_decompressed_bytes=settings.upload_max_bytes
    )
    slices, rows, cols = arr_kji.shape
    if slices < 8:
        raise UploadError(
            f"volumetric NIfTI import requires at least 8 slices (got {slices})"
        )

    col_vec = affine_lps[:3, 0]
    row_vec = affine_lps[:3, 1]
    slc_vec = affine_lps[:3, 2]
    origin_lps = affine_lps[:3, 3]

    col_spacing = float(np.linalg.norm(col_vec))
    row_spacing = float(np.linalg.norm(row_vec))
    slc_spacing = float(np.linalg.norm(slc_vec))
    if col_spacing <= 0 or row_spacing <= 0 or slc_spacing <= 0:
        raise UploadError("NIfTI spacing along one or more axes is zero")

    row_cos = (col_vec / col_spacing).tolist()
    col_cos = (row_vec / row_spacing).tolist()

    digest = hashlib.sha256(raw).hexdigest()[:16]
    study_uid = generate_uid(prefix="1.2.826.0.1.3680043.10.1143.9.")
    series_uid = generate_uid(prefix="1.2.826.0.1.3680043.10.1143.9.")
    for_uid = generate_uid(prefix="1.2.826.0.1.3680043.10.1143.9.")

    dest = settings.work_dir / "local_studies" / study_uid
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)

    # Rescale float values into int16 with RescaleSlope/RescaleIntercept so no precision is lost.
    vmin, vmax = float(arr_kji.min()), float(arr_kji.max())
    if mod == "CT" and vmin >= -4096.0 and vmax <= 8192.0:
        slope, intercept = 1.0, 0.0
        stored_vol = np.rint(arr_kji).astype(np.int16)
    elif vmax > vmin:
        slope = (vmax - vmin) / 30000.0
        intercept = vmin
        stored_vol = np.clip(np.rint((arr_kji - intercept) / slope), -32768, 32767).astype(np.int16)
    else:
        slope, intercept = 1.0, vmin
        stored_vol = np.zeros_like(arr_kji, dtype=np.int16)

    sop_class = _MODALITY_SOP.get(mod, SecondaryCaptureImageStorage)
    desc = (description or f"NIfTI import ({mod}) [{digest[:8]}]").strip()

    for k in range(slices):
        meta = FileMetaDataset()
        sop_uid = generate_uid(prefix="1.2.826.0.1.3680043.10.1143.9.")
        meta.MediaStorageSOPClassUID = sop_class
        meta.MediaStorageSOPInstanceUID = sop_uid
        meta.TransferSyntaxUID = ExplicitVRLittleEndian

        ds = FileDataset(str(dest / f"slice_{k:04d}.dcm"), {}, file_meta=meta, preamble=b"\0" * 128)
        ds.SOPClassUID = sop_class
        ds.SOPInstanceUID = sop_uid
        ds.StudyInstanceUID = study_uid
        ds.SeriesInstanceUID = series_uid
        ds.FrameOfReferenceUID = for_uid
        ds.Modality = mod
        ds.StudyDescription = desc
        ds.SeriesDescription = f"Imported NIfTI ({mod})"
        ds.SeriesNumber = 1
        ds.InstanceNumber = k + 1
        ds.ImageType = ["DERIVED", "SECONDARY", "AXIAL"]
        ds.Rows = rows
        ds.Columns = cols
        ds.PixelSpacing = [f"{row_spacing:.6f}", f"{col_spacing:.6f}"]
        ds.SliceThickness = f"{slc_spacing:.6f}"
        pos = origin_lps + k * slc_vec
        ds.ImagePositionPatient = [f"{pos[0]:.6f}", f"{pos[1]:.6f}", f"{pos[2]:.6f}"]
        ds.ImageOrientationPatient = [f"{v:.6f}" for v in (*row_cos, *col_cos)]
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated = 16
        ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 1
        ds.RescaleIntercept = _ds_float(intercept)
        ds.RescaleSlope = _ds_float(slope)
        ds.BurnedInAnnotation = "NO"
        ds.PixelData = np.ascontiguousarray(stored_vol[k]).tobytes()
        ds.save_as(dest / f"slice_{k:04d}.dcm", enforce_file_format=True)

    source = DirectorySource(dest)
    bundle = load_study(source)
    context = build_study_context(bundle)
    store.upsert_study(
        {
            "study_uid": study_uid,
            "study_date": date.today(),
            "description": desc,
            "modality": mod,
            "body_region": context.classification.body_region.value,
            "primary_series_uid": series_uid,
            "classification": json.dumps(context.classification.model_dump(mode="json")),
            "series": json.dumps([s.model_dump(mode="json") for s in context.meta.series]),
            "data_class": "restricted",
            "from_dicom": False,
        }
    )
    store.audit(
        action="import_nifti",
        study_uid=study_uid,
        detail={"modality": mod, "shape": list(arr_kji.shape), "from_dicom": False},
    )
    return {
        "study_uid": study_uid,
        "modality": mod,
        "shape": list(arr_kji.shape),
        "spacing_mm": [round(row_spacing, 4), round(col_spacing, 4), round(slc_spacing, 4)],
        "data_class": "restricted",
        "from_dicom": False,
    }


__all__ = ["UploadError", "import_nifti_volume", "ingest_uploaded_files", "parse_nifti1"]
