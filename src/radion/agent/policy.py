"""Scripted orchestrator: the baseline an agent has to beat.

No model. For every nodule finding the pipeline already produced, it does what a
careful agent would: go to the lesion, render a crop with context, measure the
segmentation, and propose a finding that cites the crop and the measurement.

This is deliberately deterministic. It is the regression fixture, the demo that
works with no LLM installed, and the bar an agent must clear.
"""

from __future__ import annotations

import time
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from radion.domain.codes import CodedConcept
from radion.domain.enums import Presence
from radion.harness.evidence import (
    GroundingError,
    Proposal,
    mask_measurement,
    observation_mask,
    propose,
)
from radion.harness.measure import MaskMeasurement
from radion.harness.render import ViewDescriptor, ViewRequest, render
from radion.harness.report import DraftReport, ReportLine, draft_report
from radion.harness.target import HarnessError, HarnessTarget
from radion.storage.artifacts import ArtifactStore

# SNOMED CT "Nodule of lung". The fused finding uses this concept for both
# detectors' candidates.
NODULE_CODES = frozenset({"786838002"})


class AgentClaim(BaseModel):
    """One statement the scripted agent makes, with what it looked at."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    finding_id: str
    observation_id: str
    concept: CodedConcept
    presence: Presence
    text: str
    measurement: MaskMeasurement
    view: ViewDescriptor
    grounded_by: tuple[str, ...] = ()
    not_a_probability: bool = True


class AgentReport(BaseModel):
    """The output of one harness run. Not a diagnosis; a grounded draft."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    policy: str = "scripted"
    study_uid: str
    impression: tuple[str, ...] = ()
    claims: tuple[AgentClaim, ...] = ()
    views: tuple[ViewDescriptor, ...] = ()
    report: DraftReport | None = None
    budget: dict = Field(default_factory=dict)
    warnings: tuple[str, ...] = ()


def _crop_size_mm(diameter_mm: float) -> tuple[float, float]:
    # Three lesion diameters of context, bounded so the crop stays readable.
    side = min(120.0, max(60.0, diameter_mm * 3.0))
    return (side, side)


def _is_nodule(finding: dict) -> bool:
    concept = finding.get("concept") or {}
    return str(concept.get("code")) in NODULE_CODES and finding.get("presence") == "present"


def run_scripted(
    target: HarnessTarget,
    evidence: dict,
    *,
    artifacts: ArtifactStore,
    views_dir: Path,
    max_claims: int = 6,
) -> AgentReport:
    """Measure each nodule finding, render it, and propose a grounded claim."""
    started = time.monotonic()
    observations = {o["id"]: o for o in evidence.get("observations", ()) or () if "id" in o}
    findings = [f for f in evidence.get("findings", ()) or () if _is_nodule(f)]

    claims: list[AgentClaim] = []
    views: list[ViewDescriptor] = []
    lines: list[ReportLine] = []
    warnings: list[str] = []
    calls = 0
    seen_centers: list[tuple[float, float, float]] = []

    if not findings:
        warnings.append("no present nodule finding in the evidence; nothing to measure")

    for finding in findings:
        if len(claims) >= max_claims:
            warnings.append(f"stopped at the budget of {max_claims} claims")
            break

        observation_id = finding.get("primary_observation_id") or next(
            iter(finding.get("observation_ids") or ()), None
        )
        observation = observations.get(observation_id) if observation_id else None
        if observation is None:
            warnings.append(f"{finding.get('id')}: primary observation is not in the bundle")
            continue
        mask_ref = (observation.get("geometry") or {}).get("mask")
        if not mask_ref:
            warnings.append(f"{observation_id}: no mask, so no measurement")
            continue

        try:
            labels, mask_ref = observation_mask(evidence, observation_id, artifacts)
            measured = mask_measurement(
                evidence, observation_id, target.geometry, artifacts
            )
        except (GroundingError, HarnessError, KeyError) as exc:
            warnings.append(f"{observation_id}: cannot measure the mask ({exc})")
            continue
        calls += 1
        segment = mask_ref.get("segment_number")
        lesion_mask = labels == segment if segment is not None else labels.astype(bool)

        # Deduplicate by centre: two findings on the same lesion are one claim.
        if any(
            sum((a - b) ** 2 for a, b in zip(measured.centroid_mm, other, strict=True)) < 25.0
            for other in seen_centers
        ):
            continue
        seen_centers.append(measured.centroid_mm)

        slice_index = min(target.array.shape[0] - 1, max(0, int(round(measured.centroid_voxel[0]))))
        try:
            view = render(
                target,
                ViewRequest(
                    slice_index=slice_index,
                    center_mm=measured.centroid_mm,
                    size_mm=_crop_size_mm(measured.equivalent_diameter_mm),
                    window="lung",
                ),
                views_dir,
                overlay_mask=lesion_mask,
                overlay_artifact_id=mask_ref["artifact_id"],
                overlay_label=str(mask_ref.get("label") or ""),
            )
        except HarnessError as exc:
            warnings.append(f"{observation_id}: cannot render a crop ({exc})")
            continue
        calls += 1
        measured = measured.model_copy(update={"view_id": view.view_id})

        concept = CodedConcept.model_validate(finding["concept"])
        try:
            draft = propose(
                evidence,
                Proposal(
                    concept=concept,
                    presence=Presence.PRESENT,
                    evidence_refs=(finding["id"], observation_id),
                    view_refs=(view.view_id,),
                    measurements=(measured,),
                ),
                known_views={view.view_id},
            )
        except GroundingError as exc:
            warnings.append(f"{observation_id}: proposal rejected ({exc})")
            continue
        calls += 1

        claims.append(
            AgentClaim(
                finding_id=finding["id"],
                observation_id=observation_id,
                concept=concept,
                presence=Presence.PRESENT,
                text=draft.text or "",
                measurement=measured,
                view=view,
                grounded_by=tuple(draft.attributes["grounding"]["grounded_by"]),
            )
        )
        views.append(view)
        lines.append(
            ReportLine(
                text=(
                    f"{concept.display}: {measured.equivalent_diameter_mm:.1f} mm equivalent "
                    f"diameter on slice {view.slice_index}."
                ),
                evidence_refs=(finding["id"], observation_id),
                view_refs=(view.view_id,),
                measurements=(measured,),
            )
        )

    draft = (
        draft_report(evidence, lines, known_views={view.view_id for view in views})
        if lines
        else None
    )
    return AgentReport(
        study_uid=target.study.study_uid,
        impression=draft.impression if draft else (),
        claims=tuple(claims),
        views=tuple(views),
        report=draft,
        budget={
            "tool_calls": calls,
            "claims": len(claims),
            "wall_time_s": round(time.monotonic() - started, 3),
            "max_claims": max_claims,
        },
        warnings=tuple(warnings),
    )
