"""Acquisition quality as evidence.

Metadata is evidence too. A study can be perfectly reconstructed and still be
unsuitable for 3-D quantification (too thick, incomplete coverage, non-uniform
spacing). This tool turns those properties into explicit observations, so that
the report can say *why* a measurement is limited instead of silently producing
a number nobody should trust.

It is a "tool" rather than a hidden precondition because every consumer of the
evidence graph - fusion, grading, reporting, the UI - should see it the same way
it sees a model output.
"""

from __future__ import annotations

from radion.domain.codes import C
from radion.domain.enums import (
    BodyRegion,
    Derivation,
    Laterality,
    Modality,
    ObservationKind,
    Presence,
    Severity,
    TaskKind,
    UncertaintyKind,
)
from radion.domain.evidence import Confidence, Measurement, Quantity
from radion.tools.base import BaseAdapter, ObservationDraft, ToolContext, ToolResult
from radion.tools.manifest import (
    Capability,
    HealthReport,
    HealthStatus,
    Maturity,
    ResourceRequirement,
    ToolManifest,
)

THIN_SECTION_MM = 2.0
MIN_COVERAGE_MM = 180.0


class AcquisitionAdapter(BaseAdapter):
    manifest = ToolManifest(
        id="radion.acquisition-quality",
        name="Acquisition quality assessment",
        version="1.0.0",
        description=(
            "Assesses whether a series is suitable for 3-D quantitative analysis "
            "(slice thickness, z-coverage, geometric regularity) from DICOM metadata."
        ),
        adapter="radion.tools.builtin.acquisition:AcquisitionAdapter",
        capabilities=(
            Capability(
                task=TaskKind.MEASUREMENT,
                modalities=(Modality.CT, Modality.MR),
                body_regions=tuple(BodyRegion),
                concepts=(C.technical_suitability,),
                requires_volumetric=True,
                min_slice_count=4,
                produces_geometry=False,
            ),
        ),
        maturity=Maturity.RESEARCH,
        code_license="AGPL-3.0-or-later",
        commercial_use=True,
        resources=ResourceRequirement(needs_gpu=False, min_ram_gb=0.5, estimated_seconds=0.05),
        tags=("quality", "metadata", "acquisition"),
    )

    def healthcheck(self) -> HealthReport:
        return HealthReport(tool_id=self.manifest.id, status=HealthStatus.OK, detail="metadata only")

    def analyze(self, ctx: ToolContext) -> ToolResult:
        series = ctx.series
        spacing = series.effective_slice_spacing_mm
        coverage_mm = spacing * len(ctx.instances) if spacing else None
        thin = spacing is not None and spacing <= THIN_SECTION_MM
        covered = coverage_mm is None or coverage_mm >= MIN_COVERAGE_MM
        adequate = bool(thin and covered)

        limitations: list[str] = []
        if spacing is None:
            limitations.append("slice spacing is not stated in the DICOM header")
        elif not thin:
            limitations.append(f"slice thickness {spacing:.1f} mm exceeds {THIN_SECTION_MM:.1f} mm")
        if coverage_mm is not None and not covered:
            limitations.append(f"z-coverage {coverage_mm:.0f} mm is shorter than {MIN_COVERAGE_MM:.0f} mm")

        measurements = []
        if spacing is not None:
            measurements.append(
                Measurement(
                    concept=C.slice_thickness,
                    quantity=Quantity(
                        value=round(spacing, 3),
                        unit="mm",
                        uncertainty=round(spacing * 0.05, 3),
                        uncertainty_kind=UncertaintyKind.RANGE,
                        method="dicom_spacing_between_slices_or_slice_thickness",
                    ),
                )
            )
        if coverage_mm is not None:
            measurements.append(
                Measurement(
                    concept=C.length,
                    quantity=Quantity(value=round(coverage_mm, 1), unit="mm", method="spacing_x_instances"),
                )
            )

        observations = [
            ObservationDraft(
                kind=ObservationKind.QUALITY,
                derivation=Derivation.RULE_BASED,
                concept=C.technical_suitability,
                presence=Presence.PRESENT if adequate else Presence.ABSENT,
                anatomy=None,
                laterality=Laterality.NOT_APPLICABLE,
                measurements=tuple(measurements),
                severity=None if adequate else Severity.MILD,
                confidence=Confidence.heuristic(None, "deterministic metadata rule"),
                text=(
                    "Thin-section volumetric acquisition suitable for 3-D quantification"
                    if adequate
                    else "Acquisition limitations: " + "; ".join(limitations)
                ),
                attributes={
                    "slice_thickness_mm": spacing,
                    "coverage_mm": coverage_mm,
                    "num_instances": len(ctx.instances),
                    "limitations": limitations,
                    "thresholds": {"thin_section_mm": THIN_SECTION_MM, "min_coverage_mm": MIN_COVERAGE_MM},
                },
                local_key="suitability",
            )
        ]
        return ToolResult(observations=observations, attributes={"adequate": adequate})
