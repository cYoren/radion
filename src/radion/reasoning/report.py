"""Structured report generation.

Three separations that matter:

1. **Structure is deterministic.** Sections, findings, measurements, evidence
   grades and traceability links come from the evidence graph via rules. An LLM
   never decides which findings exist or what a measurement is.
2. **Narrative is optional and constrained.** If an LLM is configured, it may
   write a short impression from a de-identified JSON summary. Its output is
   rejected if it introduces a number that is not in the payload (a cheap,
   effective guard against invented measurements).
3. **Language is calibrated.** Findings are described as observations with an
   evidence grade, never as diagnoses. The disclaimer is part of the data model,
   not a UI string someone can forget to render.
"""

from __future__ import annotations

from radion.domain.enums import EvidenceGrade, FindingStatus, Laterality, ObservationKind, Presence
from radion.domain.evidence import (
    EvidenceBundle,
    Finding,
    ReportEngine,
    ReportItem,
    ReportSection,
    StructuredReport,
    content_id,
    utcnow,
)
from radion.reasoning.narrative import (
    NarrativeConfig,
    NarrativeResult,
    generate_narrative,
)

RULES_VERSION = "1.0.0"


def build_report(
    bundle: EvidenceBundle,
    *,
    narrative_config: NarrativeConfig | None = None,
    tool_warnings: dict[str, list[str]] | None = None,
) -> StructuredReport:
    findings = list(bundle.findings)
    tool_warnings = tool_warnings or {}

    sections: list[ReportSection] = [
        _technique_section(bundle),
        _findings_section(findings),
        _measurements_section(bundle, findings),
        _limitations_section(bundle, findings, tool_warnings),
    ]
    sections = [s for s in sections if s.items]

    narrative: NarrativeResult | None = None
    if narrative_config is not None and narrative_config.enabled:
        narrative = generate_narrative(
            _narrative_payload(bundle, findings),
            narrative_config,
        )

    impression = _impression(findings, bundle)
    if narrative is not None and narrative.accepted:
        impression = [*impression, f"AI narrative ({narrative.model}): {narrative.text}"]

    present_count = sum(1 for f in findings if f.presence is Presence.PRESENT)
    report_id = content_id(
        "rpt",
        bundle.bundle_id,
        RULES_VERSION,
        [f.id for f in findings],
        narrative.text if narrative else None,
    )

    return StructuredReport(
        id=report_id,
        study_uid=bundle.study.study_uid,
        generated_at=utcnow(),
        engine=_engine(narrative),
        sections=tuple(sections),
        impression=tuple(impression),
        limitations=tuple(
            item.text for section in sections if section.title == "Limitations" for item in section.items
        ),
        findings_count={
            "total": len(findings),
            "present": present_count,
            "absent": sum(1 for f in findings if f.presence is Presence.ABSENT),
            "conflicting": sum(1 for f in findings if f.status is FindingStatus.CONFLICTING),
            "grade_a": sum(1 for f in findings if f.grade is EvidenceGrade.A),
            "grade_b": sum(1 for f in findings if f.grade is EvidenceGrade.B),
            "grade_c": sum(1 for f in findings if f.grade is EvidenceGrade.C),
            "grade_d": sum(1 for f in findings if f.grade is EvidenceGrade.D),
            "narrative": int(bool(narrative and narrative.accepted)),
        },
    )


def _engine(narrative: NarrativeResult | None) -> ReportEngine:
    """Say what produced the text, and whether evidence left the machine for it.

    A narrative request sends the evidence to the provider whether or not the
    answer is then accepted, so a remote attempt is a transmission even when
    the text was rejected and the report reads as rules-only.
    """
    transmitted = bool(narrative and narrative.transmitted_offsite)
    if narrative is not None and narrative.accepted:
        return ReportEngine(
            kind="rules+llm",
            name=f"radion.rules+{narrative.provider}:{narrative.model}",
            version=RULES_VERSION,
            external_transmission=transmitted,
        )
    return ReportEngine(
        kind="rules",
        name="radion.rules",
        version=RULES_VERSION,
        external_transmission=transmitted,
    )


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------


def _technique_section(bundle: EvidenceBundle) -> ReportSection:
    classification = bundle.study.classification
    items: list[ReportItem] = []

    primary = bundle.study.primary_series()
    parts = [f"{classification.modality.value} {classification.body_region.value}"]
    if primary:
        parts.append(f"series {primary.series_number or '?'} ({primary.description or 'unnumbered'})")
        spacing = primary.effective_slice_spacing_mm
        if spacing:
            parts.append(f"slice thickness {spacing:.2f} mm")
        parts.append(f"{primary.num_instances} images")
    if classification.is_contrast_enhanced is not None:
        parts.append("with contrast" if classification.is_contrast_enhanced else "without contrast")
    items.append(ReportItem(text="; ".join(parts), finding_ids=()))

    tools = sorted({run.tool_id for run in bundle.runs if run.status.value == "succeeded"})
    if tools:
        items.append(ReportItem(text="Tools executed: " + ", ".join(tools)))
    skipped = [run for run in bundle.runs if run.status.value in ("skipped", "failed", "timeout")]
    if skipped:
        items.append(
            ReportItem(
                text="Not executed: "
                + "; ".join(f"{r.tool_id} ({r.skipped_reason or r.error or r.status.value})" for r in skipped)
            )
        )
    abstained = [run for run in bundle.runs if run.status.value == "abstained"]
    if abstained:
        items.append(
            ReportItem(
                text="Ran but declined to assert: "
                + "; ".join(f"{r.tool_id} ({r.skipped_reason or 'abstained'})" for r in abstained)
            )
        )
    return ReportSection(title="Technique", items=tuple(items))


def _findings_section(findings: list[Finding]) -> ReportSection:
    items: list[ReportItem] = []
    ordered = sorted(
        findings,
        key=lambda f: (
            f.presence is not Presence.PRESENT,
            f.status is FindingStatus.CONFLICTING,
            _grade_rank(f.grade),
            f.concept.display,
        ),
    )
    for finding in ordered:
        text = finding.summary
        if finding.status is FindingStatus.SINGLE_SOURCE:
            text += " [single tool: not corroborated]"
        items.append(ReportItem(text=text, finding_ids=(finding.id,), severity=finding.severity))
    if not items:
        items.append(ReportItem(text="No findings were produced by the executed tools."))
    return ReportSection(title="Findings", items=tuple(items))


def _measurements_section(bundle: EvidenceBundle, findings: list[Finding]) -> ReportSection:
    items: list[ReportItem] = []
    for finding in sorted(findings, key=lambda f: f.concept.display):
        if not finding.measurements or finding.presence is not Presence.PRESENT:
            continue
        parts = []
        for measurement in finding.measurements:
            quantity = measurement.quantity
            text = f"{quantity.value:g} {quantity.unit}"
            if quantity.uncertainty is not None:
                text += f" +/- {quantity.uncertainty:g} ({quantity.uncertainty_kind.value})"
            parts.append(f"{measurement.concept.display}: {text}")
        items.append(
            ReportItem(
                text=f"{finding.concept.display} ({finding.laterality.value}): " + "; ".join(parts),
                finding_ids=(finding.id,),
            )
        )

    # Standalone quantities (histogram statistics and the like) are not
    # findings, but they are measurements a reader may want. They keep their
    # observation-level traceability.
    referenced = {obs_id for finding in findings for obs_id in finding.observation_ids}
    for observation in bundle.observations:
        if observation.kind is not ObservationKind.MEASUREMENT or observation.id in referenced:
            continue
        for measurement in observation.measurements:
            quantity = measurement.quantity
            text = (
                f"{measurement.concept.display}: {quantity.value:g} {quantity.unit}"
                f" ({observation.tool_id}, method: {quantity.method or 'unspecified'})"
            )
            items.append(ReportItem(text=text))
    return ReportSection(title="Quantitative results", items=tuple(items))


def _limitations_section(
    bundle: EvidenceBundle,
    findings: list[Finding],
    tool_warnings: dict[str, list[str]],
) -> ReportSection:
    items: list[ReportItem] = []

    quality = [
        obs
        for obs in bundle.observations
        if obs.kind is ObservationKind.QUALITY and obs.presence is Presence.ABSENT
    ]
    for obs in quality:
        items.append(ReportItem(text=obs.text or "Technical limitation recorded", finding_ids=()))

    if not any(run.status.value == "succeeded" for run in bundle.runs):
        items.append(
            ReportItem(
                text=(
                    "No analysis tool produced a result for this study, so the absence of "
                    "findings here says nothing about the images."
                ),
                finding_ids=(),
            )
        )

    for tool_id, warnings in sorted(tool_warnings.items()):
        for warning in warnings:
            items.append(ReportItem(text=f"{tool_id}: {warning}", finding_ids=()))

    conflicting = [f for f in findings if f.status is FindingStatus.CONFLICTING]
    if conflicting:
        items.append(
            ReportItem(
                text=(
                    f"{len(conflicting)} finding(s) show disagreement between tools and are marked "
                    "conflicting; individual observations are preserved in the evidence graph."
                ),
                finding_ids=tuple(f.id for f in conflicting),
            )
        )

    weak = [f for f in findings if f.grade in (EvidenceGrade.C, EvidenceGrade.D) and f.presence is Presence.PRESENT]
    if weak:
        items.append(
            ReportItem(
                text=(
                    f"{len(weak)} finding(s) have evidence grade C or D (limited localisation, "
                    "uncalibrated confidence, or a single tool)."
                ),
                finding_ids=tuple(f.id for f in weak),
            )
        )

    items.append(
        ReportItem(
            text=(
                "This is a preliminary research output generated from structured model evidence. "
                "It is not a diagnosis and must be reviewed by a qualified radiologist. "
                "Detection tools in this configuration are not clinically validated."
            )
        )
    )
    return ReportSection(title="Limitations", items=tuple(items))


CLINICAL_OBSERVATION_KINDS = (
    ObservationKind.FINDING,
    ObservationKind.SEGMENTATION,
    ObservationKind.CLASSIFICATION,
)


def _impression(findings: list[Finding], bundle: EvidenceBundle) -> list[str]:
    lines: list[str] = []

    # The most important distinction in the whole report: "no findings" is not
    # the same as "no tool was applicable". An unsupported modality must never
    # read as a normal study.
    clinical = [o for o in bundle.observations if o.kind in CLINICAL_OBSERVATION_KINDS]
    if not clinical:
        modality = bundle.study.classification.modality.value
        ran = ", ".join(bundle.metrics.tools_selected) or "none"
        lines.append(
            f"No clinical analysis tool was applicable to this study (modality {modality}). "
            f"Tools executed: {ran}. Nothing was measured or assessed for abnormality, so the "
            "absence of findings is NOT evidence of a normal study."
        )
        return lines
    actionable = [
        f
        for f in findings
        if f.presence is Presence.PRESENT and f.grade in (EvidenceGrade.A, EvidenceGrade.B)
    ]
    if actionable:
        lines.append("Evidence-supported observations: " + "; ".join(_compact(f) for f in actionable))
    elif any(f.presence is Presence.PRESENT for f in findings):
        lines.append(
            "No observation reached evidence grade A/B; the findings below are unconfirmed "
            "candidates requiring visual review."
        )
    else:
        lines.append(
            "The executed tools did not report any finding as present. "
            "This does not establish that the study is normal."
        )

    conflicting = [f for f in findings if f.status is FindingStatus.CONFLICTING]
    if conflicting:
        lines.append(
            "Tools disagreed on: "
            + "; ".join(f.concept.display for f in conflicting)
            + ". Disagreement is reported rather than resolved."
        )
    return lines


def _compact(finding: Finding) -> str:
    text = finding.concept.display
    if finding.laterality in (Laterality.LEFT, Laterality.RIGHT):
        text += f" ({finding.laterality.value})"
    for measurement in finding.measurements:
        if measurement.concept.urn == "SCT:81827009":  # Diameter
            return f"{text} {measurement.quantity.value:g} {measurement.quantity.unit}"
    if finding.measurements:
        first = finding.measurements[0].quantity
        return f"{text} {first.value:g} {first.unit}"
    return text


def _grade_rank(grade: EvidenceGrade) -> int:
    return {"A": 0, "B": 1, "C": 2, "D": 3}[grade.value]


# ---------------------------------------------------------------------------
# Narrative payload (de-identified, minimal)
# ---------------------------------------------------------------------------


def _narrative_payload(bundle: EvidenceBundle, findings: list[Finding]) -> dict:
    """What an LLM is allowed to see.

    No patient identifiers, no study UID, no pixel data, no SOP instances. Only
    the concepts, relationships and numbers needed to write two sentences.
    """
    classification = bundle.study.classification
    return {
        "modality": classification.modality.value,
        "body_region": classification.body_region.value,
        "findings": [
            {
                "concept": finding.concept.display,
                "anatomy": finding.anatomy.display if finding.anatomy else None,
                "laterality": finding.laterality.value,
                "presence": finding.presence.value,
                "status": finding.status.value,
                "evidence_grade": finding.grade.value,
                "severity": finding.severity.value if finding.severity else None,
                "measurements": [
                    {
                        "concept": m.concept.display,
                        "value": m.quantity.value,
                        "unit": m.quantity.unit,
                    }
                    for m in finding.measurements
                ],
                "conflicting": finding.status is FindingStatus.CONFLICTING,
            }
            for finding in findings
        ],
    }

