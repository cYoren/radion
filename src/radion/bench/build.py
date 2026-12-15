"""Build task packs from ground truth we can verify.

Three builders, one contract (``docs/BENCH-SPEC.md`` section 1):

* :func:`build_phantom_pack` — the chest-CT phantom. Ground truth is the planted
  geometry, and the reference mask is produced by the *segmentation the tools
  use*, so the oracle baseline is a check of the instruments and not of a model.
* :func:`build_ct_mask_pack` — a public CT segmentation dataset (organ masks).
* :func:`build_radiograph_mask_pack` — a public chest-radiograph set with lung
  and heart contours.

A pack is written to a directory in two places: the public root (questions,
definitions, DICOM) and the private root (answers and reference masks). The
builder never writes an answer into the public root.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from radion.config import Settings, get_settings

from . import traps
from .models import (
    Budget,
    PackMeta,
    Task,
    TaskAnswer,
    Tolerance,
)
from .pack import ANSWERS_FILE, PACK_FILE, TASKS_FILE, private_root, write_pack_digest

DEFINITIONS: dict[str, str] = {
    "max-axial-diameter": """# Maximum axial diameter

Measure the longest in-plane distance across the structure **on the axial slice
where its cross-section is largest**, in millimetres, in patient space.

- Plane: axial (the acquired plane of the series).
- Which slice: the one with the largest in-plane extent of the structure.
- Wall: outer boundary of the mask, as a radiologist would place the caliper on
  the structure's edge at lung window.
- Calipers: a single straight line between the two most distant points of the
  boundary.

This is the definition of "longest diameter" in RECIST 1.1 for a lesion measured
on one axial image, and of the transverse diameter for a vessel.
""",
    "max-axial-diameter-vessel": """# Maximum axial diameter — vessel

Same as the general maximum axial diameter, with one addition: the measurement is
taken **perpendicular to the vessel's course**, so for a structure running in the
axial plane the widest cross-section is measured on a reformat rather than on the
acquired slice.

- Plane: perpendicular to the local centreline.
- Wall: inner wall (intimal surface) for a contrast-enhanced lumen.

A measurement on an oblique vessel axis will systematically overestimate the
diameter, which is why the wall and the plane are stated.
""",
    "equivalent-diameter": """# Equivalent diameter from volume

The diameter of the sphere with the same volume as the segmented structure:

    d = 2 * (3V / 4π)^(1/3)

Volume is the number of voxels inside the mask multiplied by the voxel volume
from the series geometry (PixelSpacing and the slice spacing).

This is the quantity `measure_mask` reports. It is *not* the longest diameter and
the two must not be compared: a sphere gives the same number, an ellipsoid does
not.
""",
    "lesion-volume": """# Lesion volume

Volume of the segmented structure in cubic millimetres: voxel count multiplied by
voxel volume. State which series geometry was used.

For a follow-up comparison the volume is the reproducible quantity; the longest
diameter is not, which is why volume doubling time is defined from volumes.
""",
    "organ-volume": """# Organ volume

Volume of the organ's segmentation mask in millilitres (1 mL = 1000 mm³).

Volume includes every voxel labelled as the organ by the reference segmentation.
The reference segmentation's boundary convention (whether a voxel is included
when it is half organ) is fixed by the dataset, so the answer is reproducible;
a measurement from a different segmentation may differ at the boundary.
""",
    "volume-ratio": """# Volume ratio of two structures

One structure's volume divided by another's, both from the same segmentation on
the same study:

    ratio = V_numerator / V_denominator

Both volumes are voxel count × voxel volume, so the ratio is dimensionless and
independent of the voxel size as long as both structures were drawn on one grid.

The ratio is more forgiving than either volume alone of a systematic boundary
bias that affects both structures equally, and less forgiving of noise, because
the two errors do not cancel.
""",
    "mean-density": """# Mean density of a structure

The arithmetic mean of the voxel values inside the structure's mask, in
Hounsfield units for a calibrated CT.

- Calibration: the series' RescaleSlope and RescaleIntercept, applied as the
  DICOM standard defines them. Without them the answer is in raw values and the
  task is not asked.
- Mask: every voxel labelled as the structure.
- Partial-volume voxels at the boundary pull the mean towards the surrounding
  tissue; this is a property of the definition, not an error.

A region of interest *drawn by hand* is a different measurement and is expected to
differ; the task asks about the structure's mask.
""",
    "cardiothoracic-ratio": """# Cardiothoracic ratio

On a frontal chest radiograph (PA preferred; AP magnifies the heart and is stated
when it is the only view):

    CTR = maximum transverse cardiac diameter / maximum internal thoracic diameter

Both widths are measured on the same image.

- Cardiac width: the widest horizontal extent of the heart shadow, from the right
  atrial border to the left ventricular border.
- Thoracic width: the widest internal horizontal extent of the rib cage at the
  level of the right hemidiaphragm, inside the ribs.
- The value is dimensionless.

A ratio above 0.5 is conventionally called cardiomegaly on a PA film; that
interpretation is not part of the measurement.
""",
    "lung-field-area": """# Lung field projection area

The area of the lung fields, in square millimetres, projected onto the frontal
image: the union of the two lungs' contours.

- Both lungs are included, the mediastinum between them is not.
- The area is a projection: it is not a volume, and it is not comparable between
  a PA and an AP view.

Multiply the number of pixels in the mask by the pixel area from the image
spacing.
""",
    "locate-lesion": """# Locating a lesion

Give one point, in patient millimetres, inside the structure named in the
question. A point inside the reference segmentation is a hit; a point within the
task's stated radius of it also counts, and the radius is recorded in the task.

Being close in two dimensions but on the wrong slice is a miss: the slice is part
of the answer.
""",
    "locate-organ": """# Locating an organ

Give one point, in patient millimetres, inside the named organ. A point inside
the reference segmentation is a hit; a point within the task's stated radius is
also a hit.

For a hollow or lobulated organ, "inside" means inside any labelled voxel, not
merely inside its bounding box.
""",
}


@dataclass(frozen=True)
class BuiltPack:
    """What the builder produced, for the CLI to report."""

    root: Path
    private: Path
    digest: str
    tasks: int
    public: int
    hidden: int

    def summary(self) -> dict:
        return {
            "pack": self.root.name,
            "root": str(self.root),
            "private": str(self.private),
            "digest": self.digest,
            "tasks": self.tasks,
            "public": self.public,
            "hidden": self.hidden,
        }


class PackWriter:
    """Writes one pack, keeping the two roots apart by construction."""

    def __init__(self, meta: PackMeta, root: Path, *, settings: Settings | None = None) -> None:
        self.meta = meta
        self.root = Path(root)
        self.settings = settings or get_settings()
        self.private = private_root(meta.id, self.settings)
        self.tasks: list[Task] = []
        self.answers: list[TaskAnswer] = []
        self.root.mkdir(parents=True, exist_ok=True)
        self.private.mkdir(parents=True, exist_ok=True)
        (self.root / "defs").mkdir(exist_ok=True)
        (self.root / "studies").mkdir(exist_ok=True)
        (self.private / "masks").mkdir(parents=True, exist_ok=True)
        for name, text in DEFINITIONS.items():
            path = self.root / "defs" / f"{name}.md"
            if not path.is_file():
                path.write_text(text, encoding="utf-8")

    # -- content ----------------------------------------------------------
    def add_task(self, task: Task, answer: TaskAnswer) -> None:
        self.tasks.append(task)
        self.answers.append(answer)

    def add_study_directory(self, study: str, source: Path) -> None:
        """Ship the DICOM itself, so the pack is usable with no network."""
        destination = self.root / "studies" / study
        if destination.exists():
            return
        destination.mkdir(parents=True)
        count = 0
        for path in sorted(source.rglob("*.dcm")):
            (destination / path.name).write_bytes(path.read_bytes())
            count += 1
        if not count:
            destination.rmdir()
            raise ValueError(f"{source} held no .dcm files")

    def add_fetch_pointer(
        self, study: str, *, url: str, sha256: str, note: str | None = None
    ) -> None:
        payload = {"url": url, "sha256": sha256}
        if note:
            payload["note"] = note
        (self.root / "studies" / f"{study}.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    def add_reference_mask(self, task_id: str, mask: np.ndarray) -> str:
        """Store a reference mask in the private root; return its file name."""
        if not task_id.replace(".", "").replace("-", "").replace("_", "").isalnum():
            raise ValueError(f"task id {task_id!r} is not safe to use as a file name")
        name = f"{task_id}.npz"
        path = self.private / "masks" / name
        np.savez_compressed(path, array=np.ascontiguousarray(mask.astype(np.uint8)))
        return name

    # -- finishing --------------------------------------------------------
    def write(self) -> BuiltPack:
        self._assign_splits()
        tasks_sorted = sorted(traps.tag(self.tasks), key=lambda t: t.id)
        (self.root / TASKS_FILE).write_text(
            "\n".join(json.dumps(t.model_dump(mode="json"), sort_keys=True) for t in tasks_sorted)
            + "\n",
            encoding="utf-8",
        )
        answers_sorted = sorted(self.answers, key=lambda a: a.task_id)
        (self.private / ANSWERS_FILE).write_text(
            "\n".join(json.dumps(a.model_dump(mode="json"), sort_keys=True) for a in answers_sorted)
            + "\n",
            encoding="utf-8",
        )
        (self.root / PACK_FILE).write_text(
            yaml.safe_dump(self.meta.model_dump(mode="json"), sort_keys=False), encoding="utf-8"
        )
        digest = write_pack_digest(self.root)
        public = sum(1 for t in self.tasks if t.split == "public")
        return BuiltPack(
            root=self.root,
            private=self.private,
            digest=digest,
            tasks=len(self.tasks),
            public=public,
            hidden=len(self.tasks) - public,
        )

    def _assign_splits(self) -> None:
        """Hidden share, assigned by patient from a pack salt.

        By patient, so no patient is on both sides of the split, and from the
        salt, so the assignment is reproducible without storing it.
        """
        import hashlib

        patients = sorted({task.patient_key for task in self.tasks})
        if not patients or self.meta.hidden_fraction <= 0:
            return
        # A split by patient needs at least two patients. With one (the phantom,
        # a single-exam pack) every task would be hidden and nothing could be
        # scored publicly, so the pack is public and says so in its notes.
        if len(patients) < 2:
            for index, task in enumerate(self.tasks):
                self.tasks[index] = task.model_copy(update={"split": "public"})
            return
        hidden_count = max(1, round(len(patients) * self.meta.hidden_fraction))
        scored = sorted(
            patients,
            key=lambda key: hashlib.sha256(f"{self.meta.salt}:{key}".encode()).hexdigest(),
        )
        hidden = set(scored[:hidden_count])
        # Fix the split in place: a task's declared split wins if the builder
        # already set it explicitly (a hidden-only validation set, for example).
        for index, task in enumerate(self.tasks):
            if task.split == "hidden" and task.patient_key not in hidden:
                continue
            split = "hidden" if task.patient_key in hidden else "public"
            self.tasks[index] = task.model_copy(update={"split": split})


# -- tolerance helpers ------------------------------------------------------


def voxel_tolerance(spacing: tuple[float, float, float], *, reason: str) -> Tolerance:
    """One voxel diagonal: the smallest error geometry alone can justify.

    Not tuned to pass an agent: it is the resolution limit of the data, and the
    oracle baseline must come inside it.
    """
    diagonal = float(np.sqrt(sum(value**2 for value in spacing)))
    return Tolerance(abs=round(diagonal, 3), reason=reason)


def _definition_for(name: str) -> str:
    if name not in DEFINITIONS:
        raise KeyError(f"no definition named {name!r}")
    return f"defs/{name}.md"


def _budget(meta: PackMeta) -> Budget:
    return meta.default_budget


__all__ = [
    "BuiltPack",
    "DEFINITIONS",
    "PackWriter",
    "voxel_tolerance",
]
