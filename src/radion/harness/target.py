"""Load a study into the shape the harness tools operate on.

The harness never re-implements ingest: it uses the same loader and the same
validated geometry as the pipeline. A tool call gets one primary series and
nothing else, so a rendered view can always be traced back to a SOP instance.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from radion.dicom.ingest import PhaseSet, StudySource, load_study
from radion.domain.enums import Modality
from radion.domain.geometry import VolumeGeometry
from radion.domain.study import SeriesMeta, StudyContext
from radion.pipeline.orchestrator import build_study_context


class HarnessError(ValueError):
    """A harness request that cannot be satisfied, with a user-visible reason."""


@dataclass(frozen=True)
class HarnessTarget:
    """One study, one loaded series, ready for render/measure."""

    study: StudyContext
    series: SeriesMeta
    geometry: VolumeGeometry
    instances: tuple[str, ...]
    array: np.ndarray  # (k, j, i); HU for CT, raw values for a projection
    projection: bool = False
    warnings: tuple[str, ...] = ()
    #: Set for a 4D series; ``array`` and ``instances`` are then the current ``phase``.
    phases: PhaseSet | None = None
    phase: int = 0

    @property
    def n_phases(self) -> int:
        return self.phases.count if self.phases else 1

    def at_phase(self, phase: int | None) -> HarnessTarget:
        """The same series at another time point. ``None`` and 0 mean the first."""
        if phase is None or phase == self.phase:
            return self
        if self.phases is None:
            raise HarnessError(f"this series is not 4D; phase {phase} does not exist")
        if not 0 <= phase < self.phases.count:
            raise HarnessError(
                f"phase {phase} is out of range: this series has {self.phases.count} phases "
                f"(0..{self.phases.count - 1})"
            )
        return replace(
            self,
            array=self.phases.arrays[phase],
            instances=self.phases.instances[phase],
            phase=phase,
        )

    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(self.array.shape)  # type: ignore[return-value]

    def sop_instance_uid(self, slice_index: int) -> str:
        if not 0 <= slice_index < len(self.instances):
            raise HarnessError(
                f"slice {slice_index} has no SOP instance (series has {len(self.instances)})"
            )
        return self.instances[slice_index]


def load_target(source: StudySource, *, series_uid: str | None = None) -> HarnessTarget:
    """Load a study and pick the primary series (or an explicit one)."""
    bundle = load_study(source)
    if not bundle.volumes:
        raise HarnessError("this study has no loaded series; nothing to render or measure")
    context = build_study_context(bundle)
    chosen = series_uid or context.classification.primary_series_uid
    if chosen is None or chosen not in bundle.volumes:
        raise HarnessError(
            f"series {chosen or '(primary)'} is not loaded; available: "
            + ", ".join(sorted(bundle.volumes))
        )
    volume = bundle.volumes[chosen]
    return HarnessTarget(
        study=context,
        series=volume.series,
        geometry=volume.geometry,
        instances=volume.instances,
        array=volume.array,
        projection=volume.projection,
        warnings=tuple(volume.warnings),
        phases=volume.phases,
    )


def value_unit(target: HarnessTarget) -> str:
    """The unit of a voxel value: Hounsfield on CT, otherwise an uncalibrated signal."""
    if target.projection:
        return "value"
    return "HU" if target.series.modality is Modality.CT else "a.u."
