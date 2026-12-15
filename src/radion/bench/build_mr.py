"""An MR pack: hippocampal volume from a public T1 dataset.

Dataset: **Medical Segmentation Decathlon, Task04 Hippocampus** (CC-BY-SA 4.0).
An MR task family is the third modality B2 asks for, and this dataset is the right
one because:

* it is T1-weighted, anisotropic-free (1 mm isotropic), with two labelled
  structures per case, so a volume and a ratio of the two volumes are both
  well-defined from the mask;
* the licence is clear and permits derived numbers;
* it is small: 5 MB of source for twenty cases.

What this pack is *for*, beyond the third modality: MR has no Hounsfield units, so
the instruments must report raw values and refuse an HU claim. A density task here
would be a bug, and the pack deliberately has none. It also exercises the
multi-label path: two structures in one mask file, measured one at a time.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from radion.config import Settings, get_settings

from . import build, derive
from .build import PackWriter
from .build_ct import _load_nifti, _write_dicom_series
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

MSD_MR_LICENCE = DatasetLicence(
    name="Medical Segmentation Decathlon — Task04 Hippocampus",
    source="http://medicaldecathlon.com/ (CC-BY-SA 4.0)",
    licence="CC-BY-SA-4.0",
    commercial_use=True,
    redistribution="derived-answers",
    retrieved="2026-11-12",
    notes=(
        "T1-weighted hippocampal MR with anterior and posterior labels. Derived volumes "
        "may be published with attribution and share-alike. Images are converted to DICOM "
        "with the affine the file declares; the pack records that the source was NIfTI."
    ),
)

LABELS = {1: "anterior hippocampus", 2: "posterior hippocampus"}


def build_mr_mask_pack(
    source: str | Path,
    out: str | Path,
    *,
    settings: Settings | None = None,
    pack_id: str = "mr-hippocampus-msd",
    version: str = "1.0.0",
    limit: int = 0,
) -> build.BuiltPack:
    """Build the MR pack from an MSD ``imagesTr``/``labelsTr`` collection."""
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

    meta = PackMeta(
        id=pack_id,
        version=version,
        title="MSD hippocampus MR: structure volume and the volume ratio",
        modalities=("MR",),
        families=("structure-volume", "volume-ratio"),
        licences=(MSD_MR_LICENCE,),
        default_budget=Budget(max_calls=30, max_images=12, max_seconds=420.0),
        salt=f"{pack_id}-{version}",
        hidden_fraction=0.3,
        notes=(
            "MR intensities are not Hounsfield units: the density instrument is expected to "
            "report raw values and refuse an HU claim here. The pack has no density task for "
            "that reason."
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
        labels_volume = np.transpose(np.rint(mask_raw), (2, 1, 0)).astype(np.int16)
        present = [int(value) for value in np.unique(labels_volume) if value > 0]
        if not present:
            continue

        study_uid = f"1.2.826.0.1.3680043.10.3400.{abs(hash(case)) % 10**18}"
        series_uid = f"{study_uid}.1"
        frame_uid = f"{study_uid}.2"
        written = _write_dicom_series(
            Path(settings.work_dir) / "bench-build" / pack_id / case,
            volume,
            spacing=spacing,
            orientation=(1.0, 0.0, 0.0, 0.0, 1.0, 0.0),
            origin=(0.0, 0.0, 0.0),
            study_uid=study_uid,
            series_uid=series_uid,
            frame_uid=frame_uid,
            description=f"{pack_id} {case} T1",
            modality="MR",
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
            origin=(0.0, 0.0, 0.0),
        )

        measured: dict[int, tuple[str, float]] = {}
        for label in present:
            structure = np.asarray(labels_volume == label)
            if int(structure.sum()) < 100:
                continue
            name = LABELS.get(label, f"structure {label}")
            derived = derive.volume_mm3(structure, geometry)
            centroid = derive.centroid_mm(structure, geometry)
            mask_name = writer.add_reference_mask(
                f"{pack_id}.{case}.label{label}.volume", structure
            )
            measured[label] = (mask_name, derived.value)
            writer.add_task(
                Task(
                    id=f"{pack_id}.{case}.label{label}.volume",
                    family="structure-volume",
                    skill="measure",
                    modality="MR",
                    study=study_uid,
                    question=(
                        f"What is the volume of the {name} in this MR study, in mm3? "
                        "Segment it and measure it."
                    ),
                    definition=build._definition_for("organ-volume"),
                    answer=AnswerSpec(kind="scalar", unit="mm3", quantity="volume"),
                    tolerance=Tolerance(
                        rel=0.08,
                        reason=(
                            "eight percent: a structure this small (2-4 mL) moves more than a "
                            "large organ for the same one-voxel boundary difference, and two "
                            "observers differ by about a voxel shell on the hippocampal tail"
                        ),
                    ),
                    target_hint=TargetHint(kind="point", point_mm=centroid.extra["point_mm"]),
                    split="public",
                    patient_key=case,
                ),
                TaskAnswer(
                    task_id=f"{pack_id}.{case}.label{label}.volume",
                    kind="scalar",
                    value=round(derived.value, 4),
                    unit="mm3",
                    mask=mask_name,
                    derived_by=derived.name,
                    source=f"{MSD_MR_LICENCE.name}, case {case}, label {label} ({name})",
                    extra={"label": label, "structure": name, "voxels": derived.extra["voxels"]},
                ),
            )

        if 1 in measured and 2 in measured:
            anterior_name, anterior_mm3 = measured[1]
            posterior_name, posterior_mm3 = measured[2]
            ratio_answer = derive.ratio(
                derive.Derived(anterior_mm3, "mm3", "volume_mm3@1", {}),
                derive.Derived(posterior_mm3, "mm3", "volume_mm3@1", {}),
                name="volume_ratio",
            )
            writer.add_task(
                Task(
                    id=f"{pack_id}.{case}.volume-ratio",
                    family="volume-ratio",
                    skill="measure",
                    modality="MR",
                    study=study_uid,
                    question=(
                        "What is the ratio of the anterior hippocampal volume to the posterior "
                        "hippocampal volume in this MR study?"
                    ),
                    definition=build._definition_for("volume-ratio"),
                    answer=AnswerSpec(kind="scalar", unit="ratio", quantity="ratio"),
                    tolerance=Tolerance(
                        rel=0.10,
                        reason=(
                            "ten percent: the ratio inherits the boundary uncertainty of both "
                            "small structures, and the split between anterior and posterior "
                            "hippocampus is the least reproducible of the labels"
                        ),
                    ),
                    target_hint=TargetHint(kind="none"),
                    split="public",
                    patient_key=case,
                ),
                TaskAnswer(
                    task_id=f"{pack_id}.{case}.volume-ratio",
                    kind="scalar",
                    value=round(ratio_answer.value, 6),
                    unit="ratio",
                    mask=anterior_name,
                    derived_by=ratio_answer.name,
                    source=f"{MSD_MR_LICENCE.name}, case {case}, labels 1 and 2",
                    extra={
                        "anterior_mm3": round(anterior_mm3, 4),
                        "posterior_mm3": round(posterior_mm3, 4),
                        "denominator_mask": posterior_name,
                    },
                ),
            )

    return writer.write()


__all__ = ["LABELS", "build_mr_mask_pack"]
