"""Nodule candidate detection and morphometry.

This is a *candidate generator*, not a nodule classifier. It is deliberately
classical and explainable:

1. Aerated lung is segmented from HU.
2. Soft-tissue-density voxels inside the body are grouped into connected
   components with full 3-D connectivity. Because vessels and the mediastinum
   form one large connected structure, they fall outside the size window and are
   excluded. That is the whole vessel-suppression strategy, and it is why the
   algorithm reports very few false positives on isolated nodules but *fails by
   design* on juxta-vascular and juxta-pleural nodules.
3. Survivors must be compact (sphericity), plausibly sized (4-30 mm) and of
   soft-tissue density. Each becomes a measurement set and a SEG segment.

Confidence is a **heuristic score**, not a probability. There is no validated
detector here, and claiming otherwise would be the single most damaging thing
this project could do. The evidence grade for these findings is correspondingly
low, and the report says so.

When a validated detector (e.g. a MONAI lung-nodule bundle) is added as
another adapter, its observations land next to these and fusion reports
agreement or disagreement. That is the point of the architecture.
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
from radion.tools.builtin._lung import body_mask, segment_lungs
from radion.tools.manifest import (
    Capability,
    HealthReport,
    HealthStatus,
    Maturity,
    ResourceRequirement,
    ToolManifest,
)

# Detection parameters. Exposed as manifest defaults so a site can tune them
# without editing code, and so a report can state exactly what was used.
DEFAULTS = {
    "dense_hu": -350.0,
    "min_diameter_mm": 4.0,
    "max_diameter_mm": 30.0,
    "min_sphericity": 0.35,
    "min_lung_fraction": 0.5,
    "max_candidates": 25,
}


def _sphere_volume_mm3(diameter_mm: float) -> float:
    return float(np.pi / 6.0 * diameter_mm**3)


class NoduleCandidateAdapter(BaseAdapter):
    manifest = ToolManifest(
        id="radion.nodule-candidates",
        name="Nodule candidate detection (classical)",
        version="1.0.0",
        description=(
            "Connectivity- and shape-based soft-tissue candidate detection inside aerated lung, "
            "with per-candidate morphometry (volume, equivalent diameter, sphericity, density). "
            "Candidate generator only - not a validated nodule classifier."
        ),
        adapter="radion.tools.builtin.nodules:NoduleCandidateAdapter",
        capabilities=(
            Capability(
                task=TaskKind.DETECTION,
                modalities=(Modality.CT,),
                body_regions=(BodyRegion.CHEST,),
                # A capability concept is something the tool asserts about the
                # patient. "Candidate" is a qualifier on that assertion (carried
                # in the observation attributes), not a separate clinical entity.
                concepts=(C.pulmonary_nodule,),
                requires_volumetric=True,
                min_slice_count=10,
                produces_mask=True,
                produces_measurements=True,
                produces_geometry=True,
            ),
        ),
        maturity=Maturity.EXPERIMENTAL,
        citation="Classical morphology; see docs/integration/nodules.md for limits",
        code_license="AGPL-3.0-or-later",
        commercial_use=True,
        resources=ResourceRequirement(needs_gpu=False, min_ram_gb=3.0, estimated_seconds=6.0),
        parameters=dict(DEFAULTS),
        tags=("nodule", "detection", "chest", "lung", "candidate"),
    )

    def healthcheck(self) -> HealthReport:
        return HealthReport(tool_id=self.manifest.id, status=HealthStatus.OK, detail="CPU-only, no weights required")

    # -- analysis ---------------------------------------------------------
    def analyze(self, ctx: ToolContext) -> ToolResult:
        if ctx.series.modality is not Modality.CT:
            return empty_result(f"modality {ctx.series.modality.value} not supported")
        params = {**DEFAULTS, **self.manifest.parameters, **ctx.params}
        volume = ctx.volume
        if volume.shape[0] < 10:
            return empty_result(f"volume has only {volume.shape[0]} slices")

        voxel_mm3 = ctx.voxel_volume_mm3
        spacing_mm = (
            ctx.geometry.slice_spacing_mm,
            ctx.geometry.row_spacing_mm,
            ctx.geometry.col_spacing_mm,
        )
        lungs = segment_lungs(volume, voxel_mm3, ctx.geometry)
        lung = lungs.combined
        if lung.sum() == 0:
            return ToolResult(observations=[], warnings=list(lungs.warnings), skipped_reason="lung mask is empty")

        body = body_mask(volume)
        dense = (volume > float(params["dense_hu"])) & body

        # The lung mask is an HU threshold, so it excludes the very lesion we are
        # looking for (and the vessels). Hole-filling recovers the anatomic lung
        # volume: lung parenchyma plus everything enclosed by it. A component
        # mostly inside that volume is intrapulmonary; the mediastinum and chest
        # wall are not, because their complement is connected to the outside.
        lung_reference = ndimage.binary_fill_holes(lung)

        # Restrict work to the lung bounding box (plus one voxel) to keep memory
        # flat on large studies.
        bbox = ndimage.find_objects(lung.astype(np.uint8))[0]
        k0, k1 = max(bbox[0].start - 1, 0), min(bbox[0].stop + 1, volume.shape[0])
        j0, j1 = max(bbox[1].start - 1, 0), min(bbox[1].stop + 1, volume.shape[1])
        i0, i1 = max(bbox[2].start - 1, 0), min(bbox[2].stop + 1, volume.shape[2])
        sub_dense = dense[k0:k1, j0:j1, i0:i1]
        sub_lung = lung_reference[k0:k1, j0:j1, i0:i1]
        # Keep the matching intensity sub-volume: indices from ``find_objects``
        # are relative to this crop, not to the full volume.
        sub_volume = volume[k0:k1, j0:j1, i0:i1]

        structure = np.ones((3, 3, 3), dtype=bool)
        labelled, count = ndimage.label(sub_dense, structure=structure)
        if count == 0:
            return ToolResult(observations=[], warnings=[*lungs.warnings, "no soft-tissue components found"])

        min_voxels = _sphere_volume_mm3(float(params["min_diameter_mm"])) / voxel_mm3
        max_voxels = _sphere_volume_mm3(float(params["max_diameter_mm"])) / voxel_mm3
        min_sphericity = float(params["min_sphericity"])
        max_candidates = int(params["max_candidates"])

        objects = ndimage.find_objects(labelled)
        candidates = []
        for label_index, slices in enumerate(objects, start=1):
            if slices is None:
                continue
            component = labelled[slices] == label_index
            n_voxels = int(component.sum())
            if not (min_voxels <= n_voxels <= max_voxels):
                continue
            # Must be mostly inside aerated lung, not mediastinum/chest wall.
            lung_fraction = float((sub_lung[slices] & component).sum()) / n_voxels
            if lung_fraction < float(params["min_lung_fraction"]):
                continue
            volume_mm3 = n_voxels * voxel_mm3
            sphericity = _sphericity(component, volume_mm3, spacing_mm)
            if sphericity < min_sphericity:
                continue
            region = sub_volume[slices][component]
            mean_hu = float(region.mean())
            if not (-600.0 <= mean_hu <= 400.0):
                continue
            candidates.append(
                {
                    "component": component,
                    "slices": slices,
                    "n_voxels": n_voxels,
                    "volume_mm3": volume_mm3,
                    "sphericity": sphericity,
                    "mean_hu": mean_hu,
                    "lung_fraction": lung_fraction,
                }
            )

        # Prefer the largest, most spherical candidates when capped.
        candidates.sort(key=lambda c: (-c["volume_mm3"], -c["sphericity"]))
        candidates = candidates[:max_candidates]
        if not candidates:
            return ToolResult(
                observations=[],
                warnings=[*lungs.warnings, "no isolated soft-tissue lesions matched the morphology criteria"],
                attributes={"screened_components": count},
            )

        # Build one label volume for all candidates.
        label_array = np.zeros(volume.shape, dtype=np.uint8)
        label_specs: list[LabelSpec] = []
        observations: list[ObservationDraft] = []

        body_center_x = _body_center_x(body, ctx)
        for index, cand in enumerate(candidates, start=1):
            component = cand["component"]
            slices = cand["slices"]
            k_off, j_off, i_off = slices[0].start, slices[1].start, slices[2].start
            global_slices = np.s_[k0 + k_off : k0 + slices[0].stop, j0 + j_off : j0 + slices[1].stop, i0 + i_off : i0 + slices[2].stop]
            sub = label_array[global_slices]
            sub[component] = index

            coords = np.argwhere(component)
            centroid_local = coords.mean(axis=0)
            k = int(round(k0 + k_off + centroid_local[0]))
            j = int(round(j0 + j_off + centroid_local[1]))
            i = int(round(i0 + i_off + centroid_local[2]))
            point_mm = ctx.geometry.voxel_to_patient(i, j, k)

            # Laterality in patient space: +x is the patient's left (DICOM LPS).
            laterality = Laterality.LEFT if point_mm.x >= body_center_x else Laterality.RIGHT

            volume_mm3 = cand["volume_mm3"]
            equivalent_diameter = float((6.0 * volume_mm3 / np.pi) ** (1.0 / 3.0))
            max_axial = _max_axial_diameter(component, ctx.geometry.col_spacing_mm, ctx.geometry.row_spacing_mm)
            longest_axis = _pca_longest_axis(component, (ctx.geometry.slice_spacing_mm, ctx.geometry.row_spacing_mm, ctx.geometry.col_spacing_mm))
            surface_mm2 = _surface_area(component, spacing_mm)

            score = _heuristic_score(
                volume_mm3=volume_mm3,
                sphericity=cand["sphericity"],
                mean_hu=cand["mean_hu"],
                params=params,
            )

            label_specs.append(
                LabelSpec(
                    segment_number=index,
                    label=f"nodule_candidate_{index}",
                    description=f"Nodule candidate {index} ({equivalent_diameter:.1f} mm equivalent diameter)",
                    category=C.seg_cat_morphologically_abnormal,
                    type_concept=C.pulmonary_nodule,
                    algorithm_name="radion.nodule-candidates",
                )
            )

            observations.append(
                ObservationDraft(
                    kind=ObservationKind.SEGMENTATION,
                    derivation=Derivation.PREDICTED,
                    concept=C.pulmonary_nodule,
                    anatomy=C.lung,
                    laterality=laterality,
                    segment_number=index,
                    voxel=(k, j, i),
                    # slice_range is derived from the mask during
                    # materialisation; computing it here duplicated an offset
                    # and produced a 33-slice span for a 12-slice lesion.
                    measurements=(
                        Measurement(
                            concept=C.volume,
                            quantity=Quantity(
                                value=round(volume_mm3, 1),
                                unit="mm3",
                                uncertainty=round(volume_mm3 * 0.1, 1),
                                uncertainty_kind=UncertaintyKind.RANGE,
                                method="voxel_count",
                                method_concept=C.voxel_volume_method,
                            ),
                        ),
                        Measurement(
                            concept=C.diameter,
                            quantity=Quantity(
                                value=round(equivalent_diameter, 2),
                                unit="mm",
                                uncertainty=round(max(ctx.geometry.col_spacing_mm, ctx.geometry.slice_spacing_mm) / 2, 2),
                                uncertainty_kind=UncertaintyKind.RANGE,
                                method="equivalent_sphere_diameter",
                            ),
                        ),
                        Measurement(
                            concept=C.sphericity,
                            quantity=Quantity(value=round(cand["sphericity"], 3), unit="1", method="surface_to_volume"),
                        ),
                        Measurement(
                            concept=C.max_attenuation,
                            quantity=Quantity(
                                value=round(cand["mean_hu"], 1),
                                unit="[hnsf'U]",
                                method="mean_hu_of_component",
                            ),
                        ),
                    ),
                    confidence=Confidence.heuristic(
                        score,
                        "morphology-based candidate score; not a calibrated probability of malignancy",
                    ),
                    text=(
                        f"Candidate {index}: {equivalent_diameter:.1f} mm, {volume_mm3:.0f} mm3, "
                        f"mean {cand['mean_hu']:.0f} HU, sphericity {cand['sphericity']:.2f}, {laterality.value} lung"
                    ),
                    attributes={
                        "detector": "connectivity_morphometry_v1",
                        "equivalent_diameter_mm": round(equivalent_diameter, 2),
                        "max_axial_diameter_mm": round(max_axial, 2),
                        "longest_axis_mm": round(longest_axis, 2),
                        "surface_area_mm2": round(surface_mm2, 1),
                        "sphericity": round(cand["sphericity"], 3),
                        "mean_hu": round(cand["mean_hu"], 1),
                        "lung_fraction": round(cand["lung_fraction"], 3),
                        "voxels": cand["n_voxels"],
                        "parameters": {k: params[k] for k in DEFAULTS},
                        "known_limitations": [
                            "juxta-pleural nodules are excluded by the lung-fraction filter",
                            "juxta-vascular nodules are merged into the vascular component and missed",
                            "ground-glass nodules below the density threshold are not detected",
                            "no malignancy assessment is made",
                        ],
                    },
                    local_key=f"candidate:{index}",
                )
            )

        return ToolResult(
            observations=observations,
            label_volumes=[LabelVolumeDraft(label_array, tuple(label_specs), name="nodule_candidates")],
            warnings=list(lungs.warnings),
            attributes={
                "candidates": len(observations),
                "screened_components": count,
                "parameters": {k: params[k] for k in DEFAULTS},
            },
        )


# ---------------------------------------------------------------------------
# Morphometry
# ---------------------------------------------------------------------------


def _sphericity(component: np.ndarray, volume_mm3: float, spacing_mm: tuple[float, float, float]) -> float:
    area = _surface_area(component, spacing_mm)
    if area <= 0:
        return 0.0
    return float((np.pi ** (1.0 / 3.0)) * (6.0 * volume_mm3) ** (2.0 / 3.0) / area)


def _surface_area(component: np.ndarray, spacing_mm: tuple[float, float, float]) -> float:
    """Exposed-face area, using the true anisotropic voxel face areas."""
    dk, dj, di = spacing_mm
    padded = np.pad(component, 1, mode="constant", constant_values=False)
    inner = padded[1:-1, 1:-1, 1:-1]
    faces_k = int(np.sum(inner & ~padded[:-2, 1:-1, 1:-1])) + int(np.sum(inner & ~padded[2:, 1:-1, 1:-1]))
    faces_j = int(np.sum(inner & ~padded[1:-1, :-2, 1:-1])) + int(np.sum(inner & ~padded[1:-1, 2:, 1:-1]))
    faces_i = int(np.sum(inner & ~padded[1:-1, 1:-1, :-2])) + int(np.sum(inner & ~padded[1:-1, 1:-1, 2:]))
    return float(faces_k * (dj * di) + faces_j * (dk * di) + faces_i * (dk * dj))


def _max_axial_diameter(component: np.ndarray, col_mm: float, row_mm: float) -> float:
    best = 0.0
    for slice_index in range(component.shape[0]):
        area_voxels = float(component[slice_index].sum())
        if area_voxels <= 0:
            continue
        pixel_area = col_mm * row_mm
        diameter = 2.0 * float(np.sqrt(area_voxels * pixel_area / np.pi))
        best = max(best, diameter)
    return best


def _pca_longest_axis(component: np.ndarray, spacing: tuple[float, float, float]) -> float:
    coords = np.argwhere(component).astype(np.float64)
    if coords.shape[0] < 4:
        return 0.0
    coords *= np.array(spacing)
    centred = coords - coords.mean(axis=0)
    covariance = np.cov(centred, rowvar=False)
    eigenvalues = np.linalg.eigvalsh(covariance)
    largest = float(max(eigenvalues[-1], 0.0))
    # For a uniform solid sphere of radius r, variance along an axis is r^2/5.
    return float(2.0 * np.sqrt(5.0 * largest))


def _heuristic_score(*, volume_mm3: float, sphericity: float, mean_hu: float, params: dict) -> float:
    """Bounded heuristic score. Never presented as a probability."""
    diameter = (6.0 * volume_mm3 / np.pi) ** (1.0 / 3.0)
    lo, hi = float(params["min_diameter_mm"]), float(params["max_diameter_mm"])
    size_component = 1.0 if lo <= diameter <= hi else 0.0
    density_component = 1.0 if -500.0 <= mean_hu <= 200.0 else 0.5
    score = 0.25 + 0.35 * min(max(sphericity, 0.0), 1.0) + 0.25 * size_component + 0.15 * density_component
    return round(min(max(score, 0.0), 0.95), 3)


def _body_center_x(body: np.ndarray, ctx: ToolContext) -> float:
    """Patient-space x of the body midline, used for laterality."""
    centre = ndimage.center_of_mass(body)
    k = int(round(centre[0])) if centre else body.shape[0] // 2
    j = int(round(centre[1])) if centre else body.shape[1] // 2
    i = int(round(centre[2])) if centre else body.shape[2] // 2
    return ctx.geometry.voxel_to_patient(i, j, k).x
