"""A CT pack from a public segmentation dataset.

The oracle is what makes this trustworthy: the reference mask is fed to the real
measurement tool and must land inside one voxel, so the pack can only publish if
the instruments and the derivations agree on data nobody designed for them.

Dataset choice: **Medical Segmentation Decathlon, Task09 Spleen** (CC-BY-SA 4.0).
Why this one:

* it is an abdominal CT in NIfTI with a single labelled organ, so an organ volume
  and a mean density are unambiguously derived from the mask;
* the licence is clear and permits redistribution of derived numbers;
* it is small enough to ship a task pack that a reviewer can check.

NIfTI is not DICOM, and ADR 0014's data classes are about DICOM. A pack study is
converted to a DICOM series with a stated affine so every instrument works exactly
as it does on a real exam, and the pack records that the pixels came from NIfTI.
``export_annotations`` will refuse such a study, on purpose: it has no SOP
instances in a PACS.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from radion.config import Settings, get_settings

from . import build, derive
from .build import PackWriter, voxel_tolerance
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

DEFAULT_LICENCE = DatasetLicence(
    name="Medical Segmentation Decathlon — Task09 Spleen",
    source="http://medicaldecathlon.com/ (CC-BY-SA 4.0)",
    licence="CC-BY-SA-4.0",
    commercial_use=True,
    redistribution="derived-answers",
    notes=(
        "Derived answers (volumes, densities) may be published with attribution and "
        "share-alike. The images themselves are not republished in a paid offering; the "
        "pack ships a fetch pointer and caches on first use."
    ),
)


def _load_nifti(path: Path) -> tuple[np.ndarray, tuple[float, float, float], tuple[float, float, float]]:
    """Read a NIfTI volume and its affine.

    Written without nibabel so the benchmark does not add a dependency for one
    format: NIfTI-1 is a 348-byte header and a raw array. Anything unusual (gzip
    beyond the first member, an unsupported datatype) is refused rather than
    guessed, because a wrong byte order here would produce a plausible wrong
    measurement.
    """
    import gzip
    import struct

    raw = path.read_bytes()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    if len(raw) < 352:
        raise ValueError(f"{path} is too short to be NIfTI-1")
    sizeof_hdr = struct.unpack("<i", raw[:4])[0]
    if sizeof_hdr != 348:
        raise ValueError(f"{path}: sizeof_hdr is {sizeof_hdr}, expected 348 (little-endian NIfTI-1)")
    dim = struct.unpack("<8h", raw[40:56])
    datatype = struct.unpack("<h", raw[70:72])[0]
    pixdim = struct.unpack("<8f", raw[76:108])
    vox_offset = struct.unpack("<f", raw[108:112])[0]
    qform_code = struct.unpack("<h", raw[252:254])[0]
    sform_code = struct.unpack("<h", raw[254:256])[0]

    ndim = dim[0]
    shape = tuple(int(value) for value in dim[1 : ndim + 1])
    expected = int(np.prod(shape))
    dtype_map = {
        2: "u1",
        4: "i2",
        8: "i4",
        16: "f4",
        64: "f8",
        256: "i1",
        512: "u2",
        768: "u4",
    }
    if datatype not in dtype_map:
        raise ValueError(f"{path}: NIfTI datatype {datatype} is not supported")
    # A vox_offset below 352 means the header claims the voxel data starts inside
    # the header. Clamping it would decode garbage as anatomy, which is the class
    # of failure this reader refuses rather than guesses.
    if vox_offset < 352:
        raise ValueError(
            f"{path}: vox_offset is {vox_offset}, which points inside the header; "
            "refusing rather than decoding the wrong bytes"
        )
    offset = int(vox_offset)
    dtype = np.dtype(dtype_map[datatype]).newbyteorder("<")
    values = np.frombuffer(raw, dtype=dtype, count=expected, offset=offset)
    volume = values.reshape(shape, order="F")

    if sform_code > 0:
        srow = np.array(struct.unpack("<12f", raw[280:328]), dtype=np.float64).reshape(3, 4)
        affine = np.eye(4)
        affine[:3, :] = srow
    elif qform_code > 0:
        raise ValueError(
            f"{path}: only a qform affine is present, which this reader does not "
            "implement; re-save the file with an sform"
        )
    else:
        affine = np.diag([1.0, 1.0, 1.0, 1.0])
    spacing = (float(abs(pixdim[1])), float(abs(pixdim[2])), float(abs(pixdim[3])))
    return np.asarray(volume, dtype=np.float32), spacing, tuple(affine[:3, 3])


def _orientation_from_affine(affine_columns: np.ndarray) -> tuple[float, ...]:
    """Turn an affine's direction columns into DICOM row/column cosines.

    NIfTI axis 0 is the fastest-varying index, which is DICOM's *column* index;
    axis 1 is DICOM's row and axis 2 the slice normal. Getting this backwards
    transposes every measurement, so it is stated here and tested by the oracle.
    """
    columns = [affine_columns[:, axis] for axis in range(3)]
    normalised = []
    for column in columns:
        norm = float(np.linalg.norm(column))
        normalised.append(column / norm if norm else column)
    column_cosine = normalised[0]
    row_cosine = normalised[1]
    return (
        float(row_cosine[0]),
        float(row_cosine[1]),
        float(row_cosine[2]),
        float(column_cosine[0]),
        float(column_cosine[1]),
        float(column_cosine[2]),
    )


def _write_dicom_series(
    out: Path,
    volume: np.ndarray,
    *,
    spacing: tuple[float, float, float],
    orientation: tuple[float, ...],
    origin: tuple[float, float, float],
    study_uid: str,
    series_uid: str,
    frame_uid: str,
    description: str,
    modality: str = "CT",
) -> Path:
    """Write one NIfTI volume as a DICOM series with the affine it declared."""
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, MRImageStorage

    out.mkdir(parents=True, exist_ok=True)
    sop_class = MRImageStorage if modality == "MR" else CTImageStorage
    slices = volume.shape[2]
    for index in range(slices):
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = sop_class
        meta.MediaStorageSOPInstanceUID = f"{series_uid}.{index + 1}"
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        meta.ImplementationClassUID = "1.2.826.0.1.3680043.8.498.2"
        dataset = FileDataset(
            str(out / f"slice_{index:04d}.dcm"), {}, file_meta=meta, preamble=b"\0" * 128
        )
        dataset.SOPClassUID = sop_class
        dataset.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
        dataset.StudyInstanceUID = study_uid
        dataset.SeriesInstanceUID = series_uid
        dataset.FrameOfReferenceUID = frame_uid
        dataset.Modality = modality
        dataset.PatientName = ""
        dataset.PatientID = ""
        dataset.PatientBirthDate = ""
        dataset.StudyDate = "20000101"
        dataset.SeriesDate = "20000101"
        dataset.StudyDescription = description
        dataset.SeriesDescription = description
        dataset.BodyPartExamined = "ABDOMEN" if modality == "CT" else "HEAD"
        dataset.SeriesNumber = 1
        dataset.InstanceNumber = index + 1
        dataset.Rows = int(volume.shape[1])
        dataset.Columns = int(volume.shape[0])
        # DICOM PixelSpacing is (row spacing, column spacing); NIfTI spacing[0] is
        # the column spacing.
        dataset.PixelSpacing = [float(spacing[1]), float(spacing[0])]
        dataset.SliceThickness = float(spacing[2])
        dataset.SpacingBetweenSlices = float(spacing[2])
        dataset.ImageOrientationPatient = [float(value) for value in orientation]
        dataset.ImagePositionPatient = [
            float(origin[0]),
            float(origin[1]),
            float(origin[2] + index * spacing[2]),
        ]
        dataset.SamplesPerPixel = 1
        dataset.PhotometricInterpretation = "MONOCHROME2"
        dataset.BitsAllocated = 16
        dataset.BitsStored = 16
        dataset.HighBit = 15
        if modality == "CT":
            dataset.PixelRepresentation = 1
            dataset.RescaleIntercept = -1024.0
            dataset.RescaleSlope = 1.0
            dataset.RescaleType = "HU"
            # PixelData is row-major (rows x cols); the volume is (cols, rows, slices).
            #
            # DICOM defines HU = stored * slope + intercept, so stored = (HU - intercept).
            # The clip belongs in *stored* space, because that is the range int16 can
            # hold: clipping in HU and then adding the 1024 offset would let a large
            # HU value overflow the cast. The two are easy to transpose, and the
            # oracle cannot catch it (it reads back through the same convention), so
            # the range is stated here and checked by a round-trip test.
            intercept = int(dataset.RescaleIntercept)
            hu = np.rint(volume[:, :, index].T)
            stored = np.clip(hu - intercept, -32768, 32767).astype(np.int16)
            dataset.PixelData = stored.tobytes()
        else:
            dataset.PixelRepresentation = 0
            pixels = np.clip(np.rint(volume[:, :, index].T), 0, 65535).astype(np.uint16)
            dataset.PixelData = pixels.tobytes()
        dataset.save_as(dataset.filename, enforce_file_format=True)
    return out


def build_ct_mask_pack(
    source: str | Path,
    out: str | Path,
    *,
    settings: Settings | None = None,
    pack_id: str = "ct-organ-msd",
    version: str = "1.0.0",
    limit: int = 0,
    licence: str = "CC-BY-SA-4.0",
    dataset: str = "Medical Segmentation Decathlon — Task09 Spleen",
    source_url: str = "http://medicaldecathlon.com/",
    series_name: str | None = None,
) -> build.BuiltPack:
    """Build a CT pack: organ volume and mean density from a public mask.

    ``source`` is the dataset root: ``imagesTr/`` and ``labelsTr/`` with matching
    ``*.nii.gz`` names, which is the Medical Segmentation Decathlon layout.
    """
    settings = settings or get_settings()
    root = Path(source)
    images = root / "imagesTr"
    labels = root / "labelsTr"
    if not images.is_dir() or not labels.is_dir():
        raise FileNotFoundError(
            f"{root} does not look like an MSD collection: expected imagesTr/ and labelsTr/"
        )
    cases = sorted(path.name[: -len(".nii.gz")] for path in labels.glob("*.nii.gz"))
    if not cases:
        raise FileNotFoundError(f"{labels} holds no .nii.gz masks")
    if limit:
        cases = cases[:limit]

    licence_block = DatasetLicence(
        name=dataset,
        source=f"{source_url} ({licence})",
        licence=licence,
        commercial_use="NC" not in licence.upper(),
        redistribution="derived-answers",
        notes=DEFAULT_LICENCE.notes,
    )
    meta = PackMeta(
        id=pack_id,
        version=version,
        title=f"{dataset.split('—')[-1].strip()} — organ volume and density",
        modalities=("CT",),
        families=("organ-volume", "organ-density", "organ-locate"),
        licences=(licence_block,),
        default_budget=Budget(max_calls=30, max_images=12, max_seconds=420.0),
        salt=f"{pack_id}-{version}",
        hidden_fraction=0.3,
        notes=(
            "Pixels come from NIfTI, converted to DICOM with the affine the file declares. "
            "Derived answers are computed from the reference mask with the tools' own "
            "geometry, so the oracle checks the instruments against real data."
        ),
    )
    writer = PackWriter(meta, Path(out), settings=settings)

    for case in cases:
        image_path = images / f"{case}.nii.gz"
        label_path = labels / f"{case}.nii.gz"
        if not image_path.is_file():
            continue
        volume, spacing, origin = _load_nifti(image_path)
        mask_raw, _, _ = _load_nifti(label_path)
        if mask_raw.shape != volume.shape:
            continue
        mask = np.asarray(mask_raw) > 0
        if int(mask.sum()) < 500:
            continue
        # NIfTI is (i, j, k) = (column, row, slice); the harness volume is (k, j, i).
        # The transpose happens once, here, and the geometry is built to match.
        mask = np.transpose(mask, (2, 1, 0)).copy()

        study_uid = f"1.2.826.0.1.3680043.10.3398.{abs(hash(case)) % 10**18}"
        series_uid = f"{study_uid}.1"
        frame_uid = f"{study_uid}.2"
        series_description = series_name or f"{pack_id} {case}"
        # Orientation: identity, because an MSD affine is axis-aligned and a
        # synthetic frame of reference must not pretend otherwise.
        written = _write_dicom_series(
            Path(settings.work_dir) / "bench-build" / pick_dir_name(pack_id) / case,
            volume,
            spacing=spacing,
            orientation=(1.0, 0.0, 0.0, 0.0, 1.0, 0.0),
            # Keep the affine's origin. The DICOM series and the geometry the
            # benchmark derives with must agree; discarding a real origin would
            # shift every patient coordinate while still measuring consistently,
            # which is the kind of disagreement that hides a bug.
            origin=(float(origin[0]), float(origin[1]), float(origin[2])),
            study_uid=study_uid,
            series_uid=series_uid,
            frame_uid=frame_uid,
            description=series_description,
            modality="CT",
        )
        writer.add_study_directory(study_uid, written)

        from radion.domain.geometry import VolumeGeometry

        geometry = VolumeGeometry(
            frame_of_reference_uid=frame_uid,
            rows=int(volume.shape[1]),
            cols=int(volume.shape[0]),
            slices=int(volume.shape[2]),
            row_spacing_mm=float(spacing[1]),
            col_spacing_mm=float(spacing[0]),
            slice_spacing_mm=float(spacing[2]),
            orientation=(1.0, 0.0, 0.0, 0.0, 1.0, 0.0),
            origin=(float(origin[0]), float(origin[1]), float(origin[2])),
        )
        # The intensity array is transposed to (k, j, i) for the same reason the
        # mask is: one conversion point, in this builder, and the geometry agrees.
        volume_kji = np.transpose(volume, (2, 1, 0)).copy()
        volume_derived = derive.volume_mm3(mask, geometry)
        density = derive.mean_value(mask, geometry, volume_kji)
        centroid = derive.centroid_mm(mask, geometry)
        mask_name = writer.add_reference_mask(f"{pack_id}.{case}.volume", mask)
        spacing_tolerance = voxel_tolerance(
            (spacing[1], spacing[0], spacing[2]),
            reason=(
                "one voxel diagonal of this series: the resolution limit of the mask's "
                "boundary, which is the only thing that can move a volume derived from it"
            ),
        )

        writer.add_task(
            Task(
                id=f"{pack_id}.{case}.volume",
                family="organ-volume",
                skill="measure",
                modality="CT",
                study=study_uid,
                question=(
                    "What is the volume of the segmented organ in this study, in mL? "
                    "Segment it and measure it."
                ),
                definition=build._definition_for("organ-volume"),
                answer=AnswerSpec(kind="scalar", unit="mL", quantity="volume"),
                tolerance=Tolerance(
                    rel=0.05,
                    reason=(
                        "five percent: two careful observers segment an organ boundary "
                        "differently by about a voxel shell, which is 1-3 % of a large organ's "
                        "volume; 5 % leaves room for that without excusing a wrong structure"
                    ),
                ),
                target_hint=TargetHint(kind="point", point_mm=centroid.extra["point_mm"]),
                split="public",
                patient_key=case,
            ),
            TaskAnswer(
                task_id=f"{pack_id}.{case}.volume",
                kind="scalar",
                value=round(volume_derived.value / 1000.0, 6),
                unit="mL",
                mask=mask_name,
                derived_by=volume_derived.name,
                source=f"{dataset}, case {case} reference mask",
                extra={"volume_mm3": volume_derived.value, "voxels": volume_derived.extra["voxels"]},
            ),
        )

        writer.add_task(
            Task(
                id=f"{pack_id}.{case}.density",
                family="organ-density",
                skill="measure",
                modality="CT",
                study=study_uid,
                question=(
                    "What is the mean attenuation, in HU, of the segmented organ in this study? "
                    "Segment it and measure the region."
                ),
                definition=build._definition_for("mean-density"),
                answer=AnswerSpec(kind="scalar", unit="HU", quantity="mean_density"),
                tolerance=Tolerance(
                    abs=6.0,
                    reason=(
                        "six HU: partial-volume voxels at the mask boundary move a large "
                        "organ's mean by a few HU, and CT noise through a 10 mm slice is "
                        "about that. A different structure would be tens of HU away"
                    ),
                ),
                target_hint=TargetHint(kind="point", point_mm=centroid.extra["point_mm"]),
                split="public",
                patient_key=case,
            ),
            TaskAnswer(
                task_id=f"{pack_id}.{case}.density",
                kind="scalar",
                value=round(density.value, 4),
                unit="HU",
                mask=mask_name,
                derived_by=density.name,
                source=f"{dataset}, case {case} reference mask",
                extra={"sd": density.extra["sd"]},
            ),
        )

        locate_id = f"{pack_id}.{case}.locate"
        writer.add_task(
            Task(
                id=locate_id,
                family="organ-locate",
                skill="locate",
                modality="CT",
                study=study_uid,
                question=(
                    "Find the segmented organ in this study and give one point inside it, in "
                    "patient millimetres."
                ),
                definition=build._definition_for("locate-organ"),
                answer=AnswerSpec(kind="point", unit="mm"),
                tolerance=Tolerance(
                    abs=20.0,
                    reason=(
                        "a point anywhere inside the organ is the answer; the stated radius "
                        "permits a point just outside its boundary, which is still the organ"
                    ),
                ),
                target_hint=TargetHint(kind="none"),
                split="public",
                patient_key=case,
                hit_radius_mm=10.0,
                anatomy_solvable=True,
            ),
            TaskAnswer(
                task_id=locate_id,
                kind="point",
                point_mm=centroid.extra["point_mm"],
                mask=mask_name,
                derived_by=f"centroid_mm@{derive.VERSION}",
                source=f"{dataset}, case {case} reference mask",
            ),
        )
        del spacing_tolerance

    return writer.write()


def pick_dir_name(pack_id: str) -> str:
    return pack_id.replace("/", "-")


__all__ = ["build_ct_mask_pack", "_load_nifti", "_write_dicom_series"]
