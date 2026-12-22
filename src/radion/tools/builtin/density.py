"""Lung density / emphysema quantification.

Why this exists: emphysema quantification is one of the few genuinely useful
chest CT measurements that has *no* turnkey open-source deep model. The
literature standard is a HU threshold inside a lung mask (LAA-950, LAA-910,
15th percentile), evaluated for decades. We implement the measurement and are
explicit that the *severity bucket* is ours, not a validated classifier.

Evidence produced:

* one segmentation (left/right lung) - mask, so it can be exported as DICOM SEG
  and shown in the viewer,
* per-lung volume and attenuation statistics - measurements with units,
* one finding (pulmonary emphysema) whose presence and severity are derived
  from the numbers, at heuristic confidence.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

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
from radion.tools.base import (
    BaseAdapter,
    LabelSpec,
    LabelVolumeDraft,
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

# Severity bands for LAA-950 percentage. These follow the commonly cited
# literature cut-points but are NOT prospectively validated here.
EMPHYSEMA_BANDS: tuple[tuple[float, Severity], ...] = (
    (5.0, Severity.NONE),
    (15.0, Severity.MILD),
    (30.0, Severity.MODERATE),
    (float("inf"), Severity.SEVERE),
)


def grade_emphysema(laa_percent: float) -> Severity:
    for threshold, severity in EMPHYSEMA_BANDS:
        if laa_percent < threshold:
            return severity
    return Severity.SEVERE  # pragma: no cover


class LungDensityAdapter(BaseAdapter):
    manifest = ToolManifest(
        id="radion.lung-density",
        name="Lung density and emphysema quantification",
        version="1.0.0",
        description=(
            "Threshold-based emphysema quantification (LAA-950, LAA-910, 15th percentile HU) "
            "inside a morphologically derived lung mask, with per-lung volumes."
        ),
        adapter="radion.tools.builtin.density:LungDensityAdapter",
        capabilities=(
            Capability(
                task=TaskKind.MEASUREMENT,
                modalities=(Modality.CT,),
                body_regions=(BodyRegion.CHEST,),
                concepts=(C.pulmonary_emphysema, C.lung, C.lung_parenchyma),
                requires_volumetric=True,
                min_slice_count=10,
                produces_mask=True,
                produces_measurements=True,
                produces_geometry=True,
            ),
        ),
        maturity=Maturity.RESEARCH,
        citation="LAA-950 threshold technique; see docs/integration/density.md",
        code_license="AGPL-3.0-or-later",
        commercial_use=True,
        resources=ResourceRequirement(
            needs_gpu=False,
            min_ram_gb=2.0,
            estimated_seconds=4.0,
        ),
        tags=("emphysema", "density", "quantification", "chest", "copd"),
    )

    # -- capability refinement -------------------------------------------
    def supports(self, study):  # noqa: ANN001, ANN201
        decision = super().supports(study)
        if not decision.supported:
            return decision
        series = study.primary_series()
        if series is None:
            return decision.model_copy(update={"supported": False, "blocking": ("no primary series",)})
        return decision.model_copy(
            update={
                "score": 0.8,
                "reasons": (*decision.reasons, "threshold method is independent of any learned model"),
            }
        )

    def healthcheck(self) -> HealthReport:
        return HealthReport(tool_id=self.manifest.id, status=HealthStatus.OK, detail="CPU-only, no weights required")

    # -- analysis ---------------------------------------------------------
    def analyze(self, ctx: ToolContext) -> ToolResult:
        if ctx.series.modality is not Modality.CT:
            return empty_result(f"modality {ctx.series.modality.value} not supported by density quantification")
        volume = ctx.volume
        n_slices = volume.shape[0]
        if n_slices < 10:
            return empty_result(f"volume has only {n_slices} slices")

        voxel_mm3 = ctx.voxel_volume_mm3
        mask = segment_lungs(volume, voxel_mm3, ctx.geometry)
        warnings = list(mask.warnings)

        left_ml = mask.voxels_left * voxel_mm3 / 1000.0
        right_ml = mask.voxels_right * voxel_mm3 / 1000.0
        total_ml = left_ml + right_ml
        if total_ml < 500.0:
            return ToolResult(
                observations=[],
                warnings=[*warnings, f"derived lung volume {total_ml:.0f} mL is implausibly small; abstaining"],
                skipped_reason="lung mask failed a plausibility check",
            )

        combined = mask.combined
        lung_hu = volume[combined]
        laa950 = float(np.mean(lung_hu < -950.0) * 100.0)
        laa910 = float(np.mean(lung_hu < -910.0) * 100.0)
        mean_hu = float(np.mean(lung_hu))
        p15 = float(np.percentile(lung_hu, 15))

        labels = (
            LabelSpec(
                segment_number=1,
                label="left_lung",
                description="Left lung",
                category=C.seg_cat_anatomical_structure,
                type_concept=C.left_lung,
                algorithm_name="radion.lung-density",
            ),
            LabelSpec(
                segment_number=2,
                label="right_lung",
                description="Right lung",
                category=C.seg_cat_anatomical_structure,
                type_concept=C.right_lung,
                algorithm_name="radion.lung-density",
            ),
        )
        label_array = np.zeros(volume.shape, dtype=np.uint8)
        label_array[mask.left] = 1
        label_array[mask.right] = 2

        observations: list[ObservationDraft] = []

        for segment, side, anatomic, ml in (
            (1, Laterality.LEFT, C.left_lung, left_ml),
            (2, Laterality.RIGHT, C.right_lung, right_ml),
        ):
            centroid = _centroid_voxel(mask.left if segment == 1 else mask.right)
            observations.append(
                ObservationDraft(
                    kind=ObservationKind.SEGMENTATION,
                    derivation=Derivation.MEASURED,
                    concept=anatomic,
                    laterality=side,
                    anatomy=anatomic,
                    segment_number=segment,
                    voxel=centroid,
                    slice_range=_k_range(mask.left if segment == 1 else mask.right),
                    measurements=(
                        Measurement(
                            concept=C.volume,
                            quantity=Quantity(
                                value=round(ml, 2),
                                unit="mL",
                                uncertainty=round(ml * 0.02, 2),
                                uncertainty_kind=UncertaintyKind.RANGE,
                                method="voxel_count",
                                method_concept=C.voxel_volume_method,
                            ),
                            region=anatomic.display,
                        ),
                    ),
                    confidence=Confidence.heuristic(None, "geometric measurement, no classifier involved"),
                    text=f"{anatomic.display}: {ml:.1f} mL",
                    attributes={"segmentation_method": "hu_threshold_morphology"},
                    local_key=f"segment:{segment}",
                )
            )

        observations.append(
            ObservationDraft(
                kind=ObservationKind.MEASUREMENT,
                derivation=Derivation.MEASURED,
                concept=C.laa_950,
                anatomy=C.lung_parenchyma,
                measurements=(
                    Measurement(
                        concept=C.laa_950,
                        quantity=Quantity(
                            value=round(laa950, 2),
                            unit="%",
                            uncertainty=round(abs(laa950) * 0.05, 2),
                            uncertainty_kind=UncertaintyKind.RANGE,
                            method="fraction_of_lung_voxels_below_-950HU",
                            method_concept=C.threshold_attenuation,
                        ),
                    ),
                ),
                confidence=Confidence.heuristic(None, "deterministic threshold statistic"),
                text=f"Low-attenuation area below -950 HU: {laa950:.1f}% of lung volume",
                attributes={
                    "laa_910_percent": round(laa910, 2),
                    "mean_lung_hu": round(mean_hu, 1),
                    "hu_15th_percentile": round(p15, 1),
                    "voxels": int(combined.sum()),
                },
                local_key="laa950",
            )
        )

        severity = grade_emphysema(laa950)
        present = severity is not Severity.NONE
        observations.append(
            ObservationDraft(
                kind=ObservationKind.FINDING,
                derivation=Derivation.RULE_BASED,
                concept=C.pulmonary_emphysema,
                anatomy=C.lung_parenchyma,
                presence=Presence.PRESENT if present else Presence.ABSENT,
                severity=severity,                measurements=(
                    Measurement(
                        concept=C.laa_950,
                        quantity=Quantity(value=round(laa950, 2), unit="%", method="threshold_statistic"),
                    ),
                ),
                confidence=Confidence.heuristic(
                    None,
                    "severity bands are literature-inspired cut-points applied to a deterministic "
                    "threshold statistic; not a validated diagnostic classifier",
                ),
                text=(
                    f"Emphysema severity '{severity.value}' by LAA-950 ({laa950:.1f}%); "
                    "visual emphysema assessment and clinical correlation required"
                ),
                attributes={
                    "severity_bands": [
                        {"below_percent": 5, "grade": "none"},
                        {"below_percent": 15, "grade": "mild"},
                        {"below_percent": 30, "grade": "moderate"},
                        {"above_percent": 30, "grade": "severe"},
                    ],
                    "laa_950_percent": round(laa950, 2),
                    "laa_910_percent": round(laa910, 2),
                },
                local_key="emphysema",
            )
        )

        return ToolResult(
            observations=observations,
            label_volumes=[LabelVolumeDraft(label_array, labels, name="lungs")],
            warnings=warnings,
            attributes={
                "total_lung_volume_ml": round(total_ml, 1),
                "laa_950_percent": round(laa950, 2),
                "laa_910_percent": round(laa910, 2),
                "mean_lung_hu": round(mean_hu, 1),
                "hu_15th_percentile": round(p15, 1),
            },
        )


def _centroid_voxel(mask: np.ndarray) -> tuple[int, int, int] | None:
    if not mask.any():
        return None
    centre = ndimage.center_of_mass(mask)
    return (int(round(centre[0])), int(round(centre[1])), int(round(centre[2])))


def _k_range(mask: np.ndarray) -> tuple[int, int] | None:
    ks = np.nonzero(mask.any(axis=(1, 2)))[0]
    if ks.size == 0:
        return None
    return (int(ks.min()), int(ks.max()))

