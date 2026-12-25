"""The evidence model.

Design rules, in order of importance:

1. **Nothing is prose.** A tool may return a sentence, but the sentence is
   attached to a structured observation, never a substitute for one.
2. **Every observation is attributable.** It points at the tool run that made
   it, and that run points at an adapter version, model weights digest,
   preprocessing steps, parameters and the exact source instances.
3. **Confidence is typed.** A calibrated probability and an unnormalised score
   are different objects, and a heuristic is not evidence of prevalence.
4. **Disagreement is data.** Conflicting observations are kept and linked,
   not averaged away during normalisation.
5. **Spatial claims are falsifiable.** A localisation names a frame of
   reference, patient-space coordinates and the instances it came from, so a
   reader can open the image and check.

The graph is: ``ToolRun -> Observation -> GeometryRef -> InstanceRef``, with
``Finding`` objects that *reference* observations rather than replacing them.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from radion.domain.codes import CodedConcept
from radion.domain.enums import (
    ConfidenceKind,
    ConflictKind,
    Derivation,
    EvidenceGrade,
    FindingStatus,
    Laterality,
    ObservationKind,
    Presence,
    ReviewState,
    RunStatus,
    Severity,
    UncertaintyKind,
)
from radion.domain.geometry import GeometryRef
from radion.domain.study import StudyContext


def utcnow() -> datetime:
    return datetime.now(UTC)


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def content_id(prefix: str, *parts: Any) -> str:
    """Deterministic, content-addressed identifier.

    Re-running an identical pipeline on an identical study yields identical
    ids, which is what makes ingestion and analysis idempotent.
    """
    digest = hashlib.blake2b(canonical_json(parts).encode(), digest_size=12).hexdigest()
    return f"{prefix}_{digest}"


# ---------------------------------------------------------------------------
# Quantitative results
# ---------------------------------------------------------------------------


class Quantity(BaseModel):
    """A number with a unit, an uncertainty and a stated derivation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    value: float
    unit: str = Field(min_length=1, description="UCUM code, e.g. 'mm', 'mm3', '[hnsf'U]'")
    uncertainty: float | None = Field(default=None, ge=0)
    uncertainty_kind: UncertaintyKind = UncertaintyKind.UNKNOWN
    method: str | None = Field(
        default=None,
        description="How the number was obtained, e.g. 'voxel_count', 'equivalent_sphere_diameter'",
    )
    method_concept: CodedConcept | None = None

    @model_validator(mode="after")
    def _uncertainty_needs_kind(self) -> Quantity:
        if self.uncertainty is not None and self.uncertainty_kind is UncertaintyKind.UNKNOWN:
            raise ValueError(
                "an uncertainty value must state its kind (sd/ci95/range/iqr); "
                "an unlabelled error bar is worse than none"
            )
        return self


class Measurement(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    concept: CodedConcept
    quantity: Quantity
    region: str | None = None


class Confidence(BaseModel):
    """Typed belief. ``value`` is only a probability when ``kind`` says so."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    value: float | None = None
    kind: ConfidenceKind = ConfidenceKind.NOT_APPLICABLE
    calibration: str | None = Field(
        default=None,
        description="e.g. 'platt(test-set-2024)', 'uncalibrated', 'n/a'",
    )
    interpretation: str | None = Field(
        default=None,
        description="Human-readable caveat, e.g. 'heuristic score, not a probability'",
    )

    @model_validator(mode="after")
    def _probabilities_are_bounded(self) -> Confidence:
        if self.kind is ConfidenceKind.PROBABILITY:
            if self.value is None or not (0.0 <= self.value <= 1.0):
                raise ValueError("probability confidence requires a value in [0, 1]")
            if not self.calibration:
                raise ValueError(
                    "probability confidence must state calibration provenance; "
                    "use ConfidenceKind.SCORE for uncalibrated outputs"
                )
        return self

    @classmethod
    def probability(cls, value: float, calibration: str) -> Confidence:
        return cls(value=value, kind=ConfidenceKind.PROBABILITY, calibration=calibration)

    @classmethod
    def heuristic(cls, value: float | None, note: str) -> Confidence:
        """Heuristic scores always say out loud that they are not probabilities."""
        text = note if "not a probability" in note.lower() else f"{note}; not a probability"
        return cls(value=value, kind=ConfidenceKind.HEURISTIC, interpretation=text)

    @classmethod
    def absent(cls) -> Confidence:
        return cls(kind=ConfidenceKind.NOT_APPLICABLE)


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------


class PreprocessingStep(BaseModel):
    """One explicit transform between stored pixels and model input."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    params: dict[str, Any] = Field(default_factory=dict)
    implementation: str | None = None
    version: str | None = None


class InputRef(BaseModel):
    """Exact pixels consumed, so a run can be reproduced or audited."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    study_uid: str
    series_uid: str
    num_instances: int = Field(ge=0)
    volume_shape: tuple[int, int, int] | None = None
    spacing_mm: tuple[float, float, float] | None = None
    pixel_digest: str | None = Field(
        default=None,
        description="SHA-256 of the normalised int16 volume; enables bit-exact reproduction checks",
    )


class ResourceUsage(BaseModel):
    """Compute actually consumed. The basis of the cost model."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    wall_time_s: float = Field(ge=0)
    cpu_time_s: float | None = Field(default=None, ge=0)
    gpu_time_s: float | None = Field(default=None, ge=0)
    peak_rss_mb: float | None = Field(default=None, ge=0)
    peak_vram_mb: float | None = Field(default=None, ge=0)
    device: str = "cpu"
    model_load_time_s: float | None = Field(default=None, ge=0, description="amortised cold start")
    bytes_read: int | None = Field(default=None, ge=0)

    def estimated_cost_usd(self, gpu_hour_usd: float, cpu_hour_usd: float) -> float:
        gpu_h = (self.gpu_time_s or 0.0) / 3600.0
        cpu_h = ((self.cpu_time_s or self.wall_time_s) or 0.0) / 3600.0
        return round(gpu_h * gpu_hour_usd + cpu_h * cpu_hour_usd, 6)


class Provenance(BaseModel):
    """The answer to 'why did the system produce this finding?'"""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tool_id: str
    tool_version: str
    adapter: str
    adapter_version: str
    platform_version: str
    code_digest: str | None = None

    weights_digest: str | None = None
    weights_source: str | None = None
    weights_license: str | None = None
    code_license: str | None = None
    citation: str | None = None

    parameters: dict[str, Any] = Field(default_factory=dict)
    preprocessing: tuple[PreprocessingStep, ...] = ()
    input: InputRef

    device: str = "cpu"
    environment: dict[str, str] = Field(default_factory=dict)
    started_at: datetime
    finished_at: datetime
    resource: ResourceUsage

    deterministic: bool = True
    seed: int | None = None


# ---------------------------------------------------------------------------
# Observations
# ---------------------------------------------------------------------------


class Observation(BaseModel):
    """One atomic assertion by one tool.

    An observation is deliberately *narrow*: a single concept, a single
    spatial anchor, a single confidence. Multi-concept statements are split by
    the adapter, which keeps fusion and conflict detection honest.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    study_uid: str
    tool_run_id: str
    tool_id: str
    kind: ObservationKind
    derivation: Derivation = Derivation.PREDICTED

    concept: CodedConcept
    presence: Presence = Presence.PRESENT
    anatomy: CodedConcept | None = None
    laterality: Laterality = Laterality.NOT_APPLICABLE
    location_text: str | None = None

    geometry: GeometryRef | None = None
    measurements: tuple[Measurement, ...] = ()
    confidence: Confidence = Field(default_factory=Confidence.absent)
    severity: Severity | None = None

    text: str | None = Field(default=None, description="The tool's own wording, verbatim.")
    attributes: dict[str, Any] = Field(default_factory=dict)
    derived_from: tuple[str, ...] = ()
    local_key: str | None = Field(
        default=None,
        description="Stable key within a tool run (e.g. lesion index) used for id derivation",
    )

    @property
    def has_pixel_evidence(self) -> bool:
        return self.geometry is not None and self.geometry.has_pixel_evidence


def make_observation(
    *,
    study_uid: str,
    tool_run_id: str,
    tool_id: str,
    kind: ObservationKind,
    concept: CodedConcept,
    **kwargs: Any,
) -> Observation:
    """Build an observation with a content-addressed id."""
    local_key = kwargs.get("local_key")
    geometry = kwargs.get("geometry")
    anchor = None
    if geometry is not None:
        anchor = (
            geometry.point.as_tuple() if geometry.point else None,
            geometry.bbox.model_dump() if geometry.bbox else None,
            geometry.mask.artifact_id if geometry.mask else None,
            geometry.voxel.model_dump() if geometry.voxel else None,
        )
    ident = content_id(
        "obs",
        study_uid,
        tool_id,
        concept.urn,
        kind.value,
        kwargs.get("presence", Presence.PRESENT).value,
        kwargs.get("derivation", Derivation.PREDICTED).value,
        kwargs.get("laterality", Laterality.NOT_APPLICABLE).value,
        anchor,
        local_key,
    )
    return Observation(
        id=ident,
        study_uid=study_uid,
        tool_run_id=tool_run_id,
        tool_id=tool_id,
        kind=kind,
        concept=concept,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Tool runs
# ---------------------------------------------------------------------------


class ToolRun(BaseModel):
    """A single invocation of a single tool, selected or not."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    study_uid: str
    tool_id: str
    tool_version: str
    status: RunStatus
    selection_reason: str | None = None
    support_score: float | None = None
    provenance: Provenance | None = None
    observation_ids: tuple[str, ...] = ()
    error: str | None = None
    attempt: int = Field(default=1, ge=1)
    skipped_reason: str | None = None

    @model_validator(mode="after")
    def _terminal_states_have_detail(self) -> ToolRun:
        if self.status is RunStatus.FAILED and not self.error:
            raise ValueError("a failed run must record an error")
        if self.status is RunStatus.SKIPPED and not (self.skipped_reason or self.selection_reason):
            raise ValueError("a skipped run must record why")
        return self


class PipelineMetrics(BaseModel):
    """Per-study cost and latency telemetry."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    total_wall_time_s: float = 0.0
    ingest_time_s: float = 0.0
    routing_time_s: float = 0.0
    inference_time_s: float = 0.0
    fusion_time_s: float = 0.0
    report_time_s: float = 0.0
    gpu_seconds: float = 0.0
    peak_vram_mb: float = 0.0
    estimated_cost_usd: float = 0.0
    models_loaded: tuple[str, ...] = ()
    tools_selected: tuple[str, ...] = ()
    tools_skipped: tuple[str, ...] = ()
    evidence_artifacts_bytes: int = 0


# ---------------------------------------------------------------------------
# Reconciliation
# ---------------------------------------------------------------------------


class Conflict(BaseModel):
    """Recorded disagreement between observations about the same finding."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    finding_id: str
    kind: ConflictKind
    observation_ids: tuple[str, ...]
    description: str
    magnitude: float | None = Field(
        default=None,
        description="Normalised 0..1 where meaningful (e.g. relative size difference)",
    )


class Finding(BaseModel):
    """A reconciled statement supported by one or more observations.

    The finding is a *view*. Everything it says can be traced to observations,
    and everything they say can be traced to pixels.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    study_uid: str
    concept: CodedConcept
    anatomy: CodedConcept | None = None
    laterality: Laterality = Laterality.NOT_APPLICABLE
    presence: Presence = Presence.PRESENT
    status: FindingStatus

    observation_ids: tuple[str, ...]
    primary_observation_id: str | None = None
    consensus_confidence: Confidence = Field(default_factory=Confidence.absent)
    consolidation_method: str | None = None

    measurements: tuple[Measurement, ...] = ()
    severity: Severity | None = None
    conflicts: tuple[str, ...] = ()

    grade: EvidenceGrade = EvidenceGrade.D
    grade_rationale: str = ""
    summary: str = ""

    @property
    def is_localised(self) -> bool:
        return self.primary_observation_id is not None



class ReportItem(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str
    finding_ids: tuple[str, ...] = ()
    severity: Severity | None = None


class ReportSection(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    title: str
    items: tuple[ReportItem, ...] = ()


class ReportEngine(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: str = Field(description="'rules' or 'llm'")
    name: str
    version: str
    model_digest: str | None = None
    external_transmission: bool = Field(
        default=False,
        description="True only if PHI/evidence left the machine to produce this text",
    )


class StructuredReport(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    study_uid: str
    generated_at: datetime
    engine: ReportEngine
    title: str = "Preliminary structured report"
    sections: tuple[ReportSection, ...] = ()
    impression: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    findings_count: dict[str, int] = Field(default_factory=dict)
    review_state: ReviewState = ReviewState.UNREVIEWED
    disclaimer: str = (
        "Preliminary machine-generated research output. Not a diagnosis. "
        "Requires review by a qualified radiologist."
    )


class EvidenceBundle(BaseModel):
    """Everything produced for one study by one pipeline execution."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    study: StudyContext
    bundle_id: str
    pipeline_version: str
    created_at: datetime
    runs: tuple[ToolRun, ...] = ()
    observations: tuple[Observation, ...] = ()
    conflicts: tuple[Conflict, ...] = ()
    findings: tuple[Finding, ...] = ()
    report: StructuredReport | None = None
    metrics: PipelineMetrics = Field(default_factory=PipelineMetrics)
    artifacts: dict[str, str] = Field(
        default_factory=dict,
        description="artifact_id -> relative path; masks and derived volumes",
    )

    @model_validator(mode="before")
    @classmethod
    def _read_older_bundles(cls, data: Any) -> Any:
        # Stored evidence is immutable; older bundles can carry the retired field.
        if isinstance(data, dict) and "triage" in data:
            data = dict(data)
            del data["triage"]
        return data

    @property
    def evidence_digest(self) -> str:
        """The version of this result: what was observed, concluded and run.

        Timestamps, timings and the report text are left out, so re-running an
        unchanged computation gives the same digest; a changed finding,
        observation, conflict or tool outcome gives a new one. A sign-off binds
        to this digest, so a replaced result is never released under a review
        of the old one.
        """
        payload = {
            "bundle_id": self.bundle_id,
            "observations": [o.model_dump(mode="json") for o in self.observations],
            "findings": [f.model_dump(mode="json") for f in self.findings],
            "conflicts": [c.model_dump(mode="json") for c in self.conflicts],
            "runs": [
                {"id": r.id, "tool": r.tool_id, "version": r.tool_version, "status": r.status.value}
                for r in self.runs
            ],
        }
        return "sha256:" + hashlib.sha256(canonical_json(payload).encode()).hexdigest()

    def observation(self, obs_id: str) -> Observation:
        for o in self.observations:
            if o.id == obs_id:
                return o
        raise KeyError(obs_id)

    def run(self, run_id: str) -> ToolRun:
        for r in self.runs:
            if r.id == run_id:
                return r
        raise KeyError(run_id)

    def finding(self, finding_id: str) -> Finding:
        for f in self.findings:
            if f.id == finding_id:
                return f
        raise KeyError(finding_id)

    def trace(self, finding_id: str) -> list[dict[str, Any]]:
        """Explain a finding: observations -> runs -> instances -> pixels."""
        finding = self.finding(finding_id)
        out: list[dict[str, Any]] = []
        for obs_id in finding.observation_ids:
            obs = self.observation(obs_id)
            run = self.run(obs.tool_run_id)
            out.append(
                {
                    "observation_id": obs.id,
                    "concept": obs.concept.urn,
                    "presence": obs.presence.value,
                    "confidence": obs.confidence.model_dump(mode="json"),
                    "measurements": [m.model_dump(mode="json") for m in obs.measurements],
                    "tool": {
                        "id": run.tool_id,
                        "version": run.tool_version,
                        "adapter": run.provenance.adapter if run.provenance else None,
                        "weights_digest": run.provenance.weights_digest if run.provenance else None,
                        "license": run.provenance.code_license if run.provenance else None,
                        "parameters": run.provenance.parameters if run.provenance else {},
                    },
                    "instances": [i.model_dump(mode="json") for i in (obs.geometry.instances if obs.geometry else ())],
                    "mask": obs.geometry.mask.model_dump(mode="json") if obs.geometry and obs.geometry.mask else None,
                }
            )
        return out
