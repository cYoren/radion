"""The grounding contract: an agent may assert only what the harness can point at.

`propose` turns a candidate finding into an ``ObservationDraft`` or raises
``GroundingError``. The rules are deliberately blunt:

* a finding needs a patient-space geometry (with source instances), an existing
  observation, a rendered view, or a measurement made on a view;
* an unknown reference is an error, not a warning;
* an agent's judgement is ``predicted`` with a non-probabilistic confidence. It
  can never be a calibrated probability, because no calibration exists.

The point is not to stop an agent from saying something wrong. It is to make
"where did that come from?" answerable for everything it says.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from radion.domain.codes import CodedConcept
from radion.domain.enums import Derivation, ObservationKind, Presence
from radion.domain.evidence import Confidence
from radion.domain.geometry import GeometryRef, VolumeGeometry
from radion.storage.artifacts import ArtifactError, ArtifactStore
from radion.tools.base import ObservationDraft

from .measure import AnyMeasurement, MaskMeasurement, measure_mask


class GroundingError(ValueError):
    """A proposal with no traceable evidence, or with a reference that is not real."""


class Proposal(BaseModel):
    """A candidate finding supplied by an agent."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    concept: CodedConcept
    presence: Presence = Presence.PRESENT
    geometry: GeometryRef | None = None
    evidence_refs: tuple[str, ...] = ()
    view_refs: tuple[str, ...] = ()
    measurements: tuple[AnyMeasurement, ...] = ()
    text: str | None = None
    attributes: dict = Field(default_factory=dict)


def latest_evidence(store, study_uid: str) -> dict | None:
    """The evidence JSON of a study's latest run, or None when it has not run."""
    run = store.latest_run(study_uid)
    return dict(run["evidence"]) if run and run.get("evidence") else None


def _known_ids(evidence: dict) -> set[str]:
    ids: set[str] = set()
    for collection in ("observations", "findings", "runs"):
        for item in evidence.get(collection, ()) or ():
            if isinstance(item, dict) and item.get("id"):
                ids.add(str(item["id"]))
    return ids


def propose(
    evidence: dict,
    proposal: Proposal,
    *,
    known_views: Iterable[str] = (),
) -> ObservationDraft:
    """Validate a proposal against the evidence and return a draft, or raise."""
    views = set(known_views)
    known = _known_ids(evidence) | views
    unknown = [ref for ref in proposal.evidence_refs if ref not in known]
    unknown += [ref for ref in proposal.view_refs if ref not in views]
    if unknown:
        raise GroundingError(
            "unknown reference(s): "
            + ", ".join(unknown)
            + ". Cite an observation id, a finding id, or a view id that the harness "
            "produced for this study."
        )

    geometry = proposal.geometry
    has_geometry = bool(geometry and geometry.has_pixel_evidence)
    has_evidence = bool(proposal.evidence_refs)
    has_view = bool(proposal.view_refs)
    has_measured_view = any(item.view_id for item in proposal.measurements)

    if not (has_geometry or has_evidence or has_view or has_measured_view):
        raise GroundingError(
            "a finding needs a GeometryRef with source instances, an evidence_ref, "
            "a view_ref, or a measurement made on a view; none was supplied. "
            "Render a view or measure first, then propose again."
        )

    grounded_by = [
        name
        for name, present in (
            ("geometry", has_geometry),
            ("evidence_ref", has_evidence),
            ("view_ref", has_view),
            ("measurement_on_view", has_measured_view),
        )
        if present
    ]
    kind = ObservationKind.FINDING if has_geometry else ObservationKind.CLASSIFICATION
    draft = ObservationDraft(
        kind=kind,
        derivation=Derivation.PREDICTED,
        concept=proposal.concept,
        presence=proposal.presence,
        confidence=Confidence.heuristic(
            None, "agent judgement from harness views and measurements"
        ),
        text=proposal.text
        or (
            f"Agent-proposed {getattr(proposal.concept, 'display', 'finding').lower()} "
            f"grounded in {', '.join(grounded_by)}."
        ),
        voxel=(geometry.voxel.i, geometry.voxel.j, geometry.voxel.k)  # type: ignore[union-attr]
        if geometry and geometry.voxel
        else None,
        point_mm=geometry.point.as_tuple() if geometry and geometry.point else None,
        bbox_mm=(geometry.bbox.min, geometry.bbox.max) if geometry and geometry.bbox else None,
        local_key=f"agent:{getattr(proposal.concept, 'code', 'finding')}",
        attributes={
            **proposal.attributes,
            "agent_proposed": True,
            "grounding": {
                "geometry": has_geometry,
                "evidence_refs": list(proposal.evidence_refs),
                "view_refs": list(proposal.view_refs),
                "grounded_by": grounded_by,
            },
            "measurements": [item.model_dump(mode="json") for item in proposal.measurements],
            "not_a_probability": True,
        },
    )
    return draft


def observation_mask(
    evidence: dict,
    observation_id: str,
    artifacts: ArtifactStore,
) -> tuple[np.ndarray, dict]:
    """The label volume and mask reference an observation cites."""
    observation = next(
        (o for o in evidence.get("observations", ()) or () if o.get("id") == observation_id),
        None,
    )
    if observation is None:
        raise GroundingError(f"unknown observation {observation_id!r}")
    ref = (observation.get("geometry") or {}).get("mask")
    if not ref:
        raise GroundingError(f"observation {observation_id} has no mask")
    try:
        return artifacts.load_array(ref["artifact_id"]), dict(ref)
    except (ArtifactError, OSError) as exc:
        raise GroundingError(f"cannot load mask {ref['artifact_id']}: {exc}") from exc


def mask_measurement(
    evidence: dict,
    observation_id: str,
    geometry: VolumeGeometry,
    artifacts: ArtifactStore,
    *,
    view_id: str | None = None,
) -> MaskMeasurement:
    """Measure the mask an existing observation already cites."""
    labels, ref = observation_mask(evidence, observation_id, artifacts)
    return measure_mask(
        labels,
        geometry,
        segment_number=ref.get("segment_number"),
        artifact_id=ref["artifact_id"],
        view_id=view_id,
    )
