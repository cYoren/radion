"""Evidence grading.

A finding is only as good as what supports it. The grade is computed from facts
about the evidence, not from an opinion about the disease. The central
distinction is **measured vs predicted**:

* a *measured* quantity (a volume from voxel counts, a diameter from a
  segmentation) is a fact about the image - its quality depends on geometry and
  provenance, not on a model's calibration;
* a *predicted* assertion is a hypothesis, and needs either calibration or
  independent corroboration before it can be called strong evidence.

Grades:

* **A** - two or more independent tools agree, with pixel-level geometry,
  calibrated probability and complete provenance.
* **B** - a measured or corroborated finding with pixel-level geometry and
  complete provenance (two agreeing tools also reach B without calibration).
* **C** - a single prediction or rule-based judgement, or no localisation, or
  incomplete provenance, or unresolved conflict.
* **D** - nothing checkable: no observations, or evidence that cannot be traced.
"""

from __future__ import annotations

from radion.domain.enums import (
    ConfidenceKind,
    Derivation,
    EvidenceGrade,
    FindingStatus,
    Presence,
)
from radion.domain.evidence import Conflict, Finding, Observation, ToolRun


def grade_finding(
    finding: Finding,
    observations: list[Observation],
    runs_by_id: dict[str, ToolRun],
    conflicts: list[Conflict],
) -> tuple[EvidenceGrade, str]:
    if not observations:
        return EvidenceGrade.D, "no observations support this finding"

    reasons: list[str] = []
    localised = [o for o in observations if o.has_pixel_evidence]
    measured = [o for o in localised if o.derivation is Derivation.MEASURED]
    agreeing_tools = {o.tool_id for o in observations if o.presence is finding.presence}
    calibrated = finding.consensus_confidence.kind is ConfidenceKind.PROBABILITY
    incomplete = _incomplete_provenance(observations, runs_by_id)

    if not localised:
        base = EvidenceGrade.C
        reasons.append("no pixel-level localisation (study/series level only)")
    elif len(agreeing_tools) >= 2 and calibrated:
        base = EvidenceGrade.A
        reasons.append(f"{len(agreeing_tools)} independent tools agree with calibrated confidence")
    elif len(agreeing_tools) >= 2 or measured:
        base = EvidenceGrade.B
        if measured:
            reasons.append(f"deterministic measurement with pixel-level geometry ({measured[0].tool_id})")
        else:
            reasons.append(f"{len(agreeing_tools)} independent tools agree (uncalibrated)")
    elif calibrated:
        base = EvidenceGrade.B
        reasons.append("calibrated probability with pixel-level geometry")
    else:
        base = EvidenceGrade.C
        reasons.append("single tool, uncalibrated confidence")

    grade = base

    if any(o.derivation is Derivation.RULE_BASED for o in observations) and grade in (
        EvidenceGrade.A,
        EvidenceGrade.B,
    ):
        grade = EvidenceGrade.C
        reasons.append("includes a rule-based judgement (threshold applied to measurements)")

    if conflicts or finding.status is FindingStatus.CONFLICTING:
        if grade in (EvidenceGrade.A, EvidenceGrade.B):
            grade = EvidenceGrade.C
        reasons.append(f"{len(conflicts)} unresolved conflict(s); agreement is required for grade A/B")

    if incomplete:
        if grade in (EvidenceGrade.A, EvidenceGrade.B):
            grade = EvidenceGrade.C
        reasons.append("incomplete provenance: " + "; ".join(incomplete))

    if finding.presence is Presence.INDETERMINATE and grade in (EvidenceGrade.A, EvidenceGrade.B):
        grade = EvidenceGrade.C
        reasons.append("presence is indeterminate")

    return grade, "; ".join(reasons)


def _incomplete_provenance(observations: list[Observation], runs_by_id: dict[str, ToolRun]) -> list[str]:
    problems: list[str] = []
    for obs in observations:
        run = runs_by_id.get(obs.tool_run_id)
        if run is None:
            problems.append(f"missing run record for observation {obs.id}")
            continue
        prov = run.provenance
        if prov is None:
            problems.append(f"{run.tool_id}: no provenance block")
            continue
        if not prov.tool_version:
            problems.append(f"{run.tool_id}: no tool version")
        if prov.weights_source and not prov.weights_digest:
            problems.append(f"{run.tool_id}: weights used but no digest recorded")
        if not prov.input.series_uid:
            problems.append(f"{run.tool_id}: input series not recorded")
        if obs.geometry is not None and obs.geometry.has_pixel_evidence and not obs.geometry.instances:
            problems.append(f"{run.tool_id}: geometry without source instances")

    seen: set[str] = set()
    unique: list[str] = []
    for problem in problems:
        if problem not in seen:
            seen.add(problem)
            unique.append(problem)
    return unique
