"""The tool contract.

Adapters are plugins. The core knows only this interface, the manifest and the
draft types below. Adding a model means adding a module that subclasses
``BaseAdapter`` and a manifest - never editing the pipeline.

Adapters *never* mint ids, never write to the database and never build report
text. They receive pixels plus geometry and return assertions plus masks. That
keeps normalisation, provenance and reconciliation in one place.

Two ways to implement a tool:

1. ``analyze(ctx) -> ToolResult`` - for self-contained tools (most of them).
2. override ``prepare`` / ``infer`` / ``normalize`` individually - when a model
   needs a distinct load step, batching, or a non-trivial conversion.

Both are supported by the same template method, so provenance, timing and
error handling are identical either way.
"""

from __future__ import annotations

import abc
import contextlib
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from radion.domain.codes import CodedConcept
from radion.domain.enums import (
    Derivation,
    Laterality,
    ObservationKind,
    Presence,
    Severity,
)
from radion.domain.evidence import Confidence, Measurement
from radion.domain.geometry import VolumeGeometry
from radion.domain.study import SeriesMeta, StudyContext
from radion.tools.manifest import HealthReport, HealthStatus, SupportDecision, ToolManifest

# ---------------------------------------------------------------------------
# Adapter outputs
# ---------------------------------------------------------------------------


class LabelSpec(BaseModel):
    """One segment inside a label volume."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    segment_number: int = Field(ge=1, le=255)
    label: str
    description: str
    category: CodedConcept
    type_concept: CodedConcept
    algorithm_name: str = "radion"


class LabelVolumeDraft:
    """A multi-label mask volume and the meaning of each label.

    One artifact per tool run keeps storage small: 100 anatomical structures are
    one uint8 array, not 100 boolean volumes.
    """

    __slots__ = ("array", "labels", "name")

    def __init__(self, array: np.ndarray, labels: tuple[LabelSpec, ...], name: str = "segmentation"):
        if array.dtype != np.uint8:
            raise TypeError("label volumes must be uint8")
        if array.ndim != 3:
            raise ValueError("label volumes must be 3-D (k, j, i)")
        present = set(np.unique(array).tolist()) - {0}
        declared = {lab.segment_number for lab in labels}
        if not present <= declared:
            raise ValueError(f"mask contains undeclared labels {sorted(present - declared)}")
        self.array = array
        self.labels = labels
        self.name = name


class ObservationDraft(BaseModel):
    """An assertion before the engine attaches ids and provenance.

    Spatial fields are optional and deliberately low-level: a voxel index, a
    patient-space point, a bbox, and/or a segment in the run's label volume.
    """

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    kind: ObservationKind
    derivation: Derivation = Derivation.PREDICTED
    concept: CodedConcept
    presence: Presence = Presence.PRESENT
    anatomy: CodedConcept | None = None
    laterality: Laterality = Laterality.NOT_APPLICABLE
    location_text: str | None = None

    voxel: tuple[int, int, int] | None = None
    point_mm: tuple[float, float, float] | None = None
    bbox_mm: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None
    slice_range: tuple[int, int] | None = None
    segment_number: int | None = None

    measurements: tuple[Measurement, ...] = ()
    confidence: Confidence = Field(default_factory=Confidence.absent)
    severity: Severity | None = None

    text: str | None = None
    attributes: dict[str, Any] = Field(default_factory=dict)
    local_key: str | None = None


class ToolResult(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    observations: list[ObservationDraft] = Field(default_factory=list)
    label_volumes: list[LabelVolumeDraft] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    attributes: dict[str, Any] = Field(default_factory=dict)
    skipped_reason: str | None = None


# ---------------------------------------------------------------------------
# Runtime context
# ---------------------------------------------------------------------------


@dataclass
class ToolContext:
    """What an adapter is allowed to touch during a run."""

    study: StudyContext
    series: SeriesMeta
    volume: np.ndarray  # (k, j, i); float32 HU for CT, native values otherwise
    geometry: VolumeGeometry
    instances: tuple[str, ...]  # SOP Instance UIDs ordered by k
    run_id: str
    params: dict[str, Any] = field(default_factory=dict)
    device: str = "cpu"
    workdir: Path | None = None
    logger: Any = None

    def instance_uids(self, slice_range: tuple[int, int] | None = None) -> tuple[str, ...]:
        if slice_range is None:
            return self.instances
        k0, k1 = slice_range
        k0 = max(0, k0)
        k1 = min(len(self.instances) - 1, k1)
        return self.instances[k0 : k1 + 1]

    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(self.volume.shape)  # type: ignore[return-value]

    @property
    def voxel_volume_mm3(self) -> float:
        return self.geometry.voxel_volume_mm3

    def log(self, message: str, **kw: Any) -> None:
        """Structured-ish logging that can never break a run.

        ``logger`` may be a stdlib logger or structlog; formatting the fields
        into the message keeps both working, and swallowing logging errors
        means a broken log handler cannot fail an analysis.
        """
        if self.logger is None:
            return
        detail = " ".join(f"{key}={value!r}" for key, value in kw.items())
        with contextlib.suppress(Exception):  # logging must never be fatal
            self.logger.info("%s %s", message, detail)


@dataclass
class RunTiming:
    started_at: float
    finished_at: float | None = None

    @property
    def seconds(self) -> float:
        return (self.finished_at or time.monotonic()) - self.started_at


# ---------------------------------------------------------------------------
# Adapter base class
# ---------------------------------------------------------------------------


class AdapterError(RuntimeError):
    """Raised when a tool cannot run. The pipeline records it and carries on."""


class BaseAdapter(abc.ABC):
    """Template-method adapter.

    Subclasses set ``manifest`` and implement either ``analyze`` or the
    ``prepare``/``infer``/``normalize`` triple.
    """

    manifest: ToolManifest
    adapter_version: str = "1.0"

    # -- contract ---------------------------------------------------------
    def healthcheck(self) -> HealthReport:
        return HealthReport(tool_id=self.manifest.id, status=HealthStatus.OK, detail="static check only")

    def supports(self, study: StudyContext) -> SupportDecision:
        """Default capability matching. Override for finer logic."""
        reasons: list[str] = []
        blocking: list[str] = []
        score = 0.0
        series = study.primary_series()

        for cap in self.manifest.capabilities:
            if study.classification.modality not in cap.modalities:
                blocking.append(f"modality {study.classification.modality.value} not supported")
                continue
            if study.classification.body_region not in cap.body_regions:
                blocking.append(f"body region {study.classification.body_region.value} not supported")
                continue
            if cap.requires_volumetric and (series is None or not series.is_volumetric):
                blocking.append("requires a volumetric series")
                continue
            spacing = series.effective_slice_spacing_mm if series else None
            if cap.max_slice_thickness_mm and spacing and spacing > cap.max_slice_thickness_mm:
                blocking.append(
                    f"slice spacing {spacing:.1f}mm exceeds {cap.max_slice_thickness_mm:.1f}mm"
                )
                continue
            if cap.min_slice_count and series and series.num_instances < cap.min_slice_count:
                blocking.append(f"only {series.num_instances} slices")
                continue
            contrast = study.classification.is_contrast_enhanced
            if (
                cap.requires_contrast is not None
                and contrast is not None
                and cap.requires_contrast != contrast
            ):
                blocking.append("contrast requirement not met")
                continue
            score = max(score, 0.85 if cap.produces_geometry else 0.7)
            reasons.append(f"supports {cap.task.value} on {study.classification.modality.value}")

        if blocking:
            return SupportDecision(supported=False, score=0.0, reasons=tuple(reasons), blocking=tuple(blocking))
        return SupportDecision(supported=True, score=score or 0.5, reasons=tuple(reasons) or ("general purpose",))

    def prepare(self, ctx: ToolContext) -> Any:  # noqa: ANN401 - adapter-defined
        return ctx

    def infer(self, prepared: Any, ctx: ToolContext) -> ToolResult:  # noqa: ANN401
        raise NotImplementedError

    def normalize(self, raw: ToolResult, ctx: ToolContext) -> ToolResult:
        """Last chance to clean up adapter output before materialisation."""
        return raw

    def provenance_extras(self, ctx: ToolContext) -> dict[str, Any]:
        """Extra provenance fields (weights digest, runtime versions...)."""
        return {}

    # -- convenience for self-contained tools -----------------------------
    def analyze(self, ctx: ToolContext) -> ToolResult:
        raise NotImplementedError

    # -- template method --------------------------------------------------
    def run(self, ctx: ToolContext) -> ToolResult:
        started = time.monotonic()
        try:
            if type(self).infer is not BaseAdapter.infer:
                prepared = self.prepare(ctx)
                raw = self.infer(prepared, ctx)
            else:
                raw = self.analyze(ctx)
            result = self.normalize(raw, ctx)
            if not isinstance(result, ToolResult):
                raise AdapterError(f"{self.manifest.id} returned {type(result).__name__}, expected ToolResult")
            ctx.log(
                "tool finished",
                observations=len(result.observations),
                masks=len(result.label_volumes),
                seconds=round(time.monotonic() - started, 3),
            )
            return result
        except NotImplementedError as exc:  # pragma: no cover - programming error
            raise AdapterError(
                f"{self.manifest.id} implements neither analyze() nor infer(); "
                "one of them is required by the adapter contract"
            ) from exc
        except AdapterError:
            raise
        except Exception as exc:  # noqa: BLE001 - adapters fail in arbitrary ways
            ctx.log("tool crashed", error=str(exc), traceback=traceback.format_exc(limit=3))
            raise AdapterError(f"{self.manifest.id} failed: {exc}") from exc


def empty_result(reason: str) -> ToolResult:
    """Explicit abstention. Preferred over returning zero observations silently."""
    return ToolResult(observations=[], skipped_reason=reason)
