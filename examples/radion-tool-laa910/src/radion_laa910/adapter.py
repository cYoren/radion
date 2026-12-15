"""A complete third-party radion tool, in one file.

What it demonstrates:

* the whole integration surface is a manifest + one adapter method,
* the tool is discovered through an entry point, so the core repository is
  untouched,
* it arrives with its own clinical rationale, its own confidence semantics and
  its own declared limitations,
* because it grades emphysema on a *different* threshold (LAA-910 rather than
  LAA-950), it will disagree with the built-in density tool on borderline cases -
  and the platform reports that disagreement instead of hiding it.

That last point is the reason to write an example tool at all: a plugin that
only ever agrees proves nothing about the reconciliation machinery.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from radion.domain.codes import C
from radion.domain.enums import (
    BodyRegion,
    Derivation,
    Modality,
    ObservationKind,
    Presence,
    Severity,
    TaskKind,
    UncertaintyKind,
)
from radion.domain.evidence import Confidence, Measurement, Quantity
from radion.tools.base import (
    BaseAdapter,
    ObservationDraft,
    ToolContext,
    ToolResult,
    empty_result,
)
from radion.tools.builtin._lung import segment_lungs
from radion.tools.manifest import (
    Capability,
    HealthReport,
    HealthStatus,
    Maturity,
    ResourceRequirement,
    ToolManifest,
)

# The clinical rationale for a second threshold: LAA-910 is more sensitive to
# mild disease and is used in several COPD cohorts, while LAA-950 is the more
# specific conventional index. Different indices, different answers.
BANDS: tuple[tuple[float, Severity], ...] = (
    (10.0, Severity.NONE),
    (20.0, Severity.MILD),
    (35.0, Severity.MODERATE),
    (float("inf"), Severity.SEVERE),
)


def grade_laa910(percent: float) -> Severity:
    for threshold, severity in BANDS:
        if percent < threshold:
            return severity
    return Severity.SEVERE  # pragma: no cover - unreachable


class Laa910Adapter(BaseAdapter):
    manifest = ToolManifest(
        id="example.laa910-emphysema",
        name="Emphysema severity on LAA-910 (example third-party tool)",
        version="1.0.0",
        description=(
            "Quantifies low-attenuation area below -910 HU and grades severity on "
            "published COPD-cohort bands. Deliberately uses a different index from the "
            "built-in density tool so that threshold-driven disagreement is visible."
        ),
        adapter="radion_laa910.adapter:Laa910Adapter",
        capabilities=(
            Capability(
                task=TaskKind.MEASUREMENT,
                modalities=(Modality.CT,),
                body_regions=(BodyRegion.CHEST,),
                concepts=(C.pulmonary_emphysema,),
                requires_volumetric=True,
                min_slice_count=10,
                produces_mask=False,
                produces_measurements=True,
                produces_geometry=True,
            ),
        ),
        maturity=Maturity.EXPERIMENTAL,
        citation="LAA-910 severity bands; example code, not a validated classifier",
        code_license="Apache-2.0",
        commercial_use=True,
        resources=ResourceRequirement(needs_gpu=False, min_ram_gb=2.0, estimated_seconds=3.0),
        tags=("emphysema", "density", "co2", "example"),
    )

    def healthcheck(self) -> HealthReport:
        return HealthReport(
            tool_id=self.manifest.id,
            status=HealthStatus.OK,
            detail="CPU-only example tool; depends on radion's own lung segmentation",
        )

    def analyze(self, ctx: ToolContext) -> ToolResult:
        if ctx.series.modality is not Modality.CT:
            return empty_result(f"modality {ctx.series.modality.value} not supported")

        mask = segment_lungs(ctx.volume, ctx.voxel_volume_mm3)
        lung = mask.combined
        if not lung.any():
            return ToolResult(observations=[], warnings=["lung mask is empty"], skipped_reason="no lung")

        values = ctx.volume[lung]
        laa910 = float(np.mean(values < -910.0) * 100.0)
        laa950 = float(np.mean(values < -950.0) * 100.0)
        severity = grade_laa910(laa910)

        # Centroid of the low-attenuation region gives the finding a location, so
        # it lands in the same cluster as the built-in tool's finding only when
        # the two agree about *where*, not merely *what*.
        low = (ctx.volume < -910.0) & lung
        point = None
        if low.any():
            centre = ndimage.center_of_mass(low)
            point = tuple(int(round(value)) for value in centre)

        observations = [
            ObservationDraft(
                kind=ObservationKind.FINDING,
                derivation=Derivation.RULE_BASED,
                concept=C.pulmonary_emphysema,
                anatomy=C.lung_parenchyma,
                presence=Presence.PRESENT if severity is not Severity.NONE else Presence.ABSENT,
                severity=severity,
                voxel=point,
                measurements=(
                    Measurement(
                        concept=C.laa_910,
                        quantity=Quantity(
                            value=round(laa910, 2),
                            unit="%",
                            uncertainty=round(abs(laa910) * 0.05, 2),
                            uncertainty_kind=UncertaintyKind.RANGE,
                            method="fraction_of_lung_voxels_below_-910HU",
                            method_concept=C.threshold_attenuation,
                        ),
                    ),
                ),
                confidence=Confidence.heuristic(
                    None,
                    "deterministic threshold statistic; severity bands are literature-inspired, "
                    "not validated in this codebase",
                ),
                text=f"Emphysema severity '{severity.value}' by LAA-910 ({laa910:.1f}%)",
                attributes={
                    "index": "LAA-910",
                    "laa_910_percent": round(laa910, 2),
                    "laa_950_percent": round(laa950, 2),
                    "bands": [{"below_percent": b, "grade": s.value} for b, s in BANDS if b != float("inf")],
                    "known_limitations": [
                        "threshold index, not a visual emphysema score",
                        "differs from LAA-950 grading by design; disagreement with the built-in "
                        "tool on borderline cases is expected and is reported, not resolved",
                    ],
                },
                local_key="emphysema_laa910",
            )
        ]

        return ToolResult(
            observations=observations,
            attributes={"laa_910_percent": round(laa910, 2), "laa_950_percent": round(laa950, 2)},
        )
