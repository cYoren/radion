"""Second, independent nodule candidate detector: multi-scale LoG blobs.

Why a second classical detector instead of a deep model? Three reasons:

1. **It disagrees.** A connectivity-based detector (``radion.nodule-candidates``)
   and a blob detector make different errors: LoG finds spherical vessel
   crossings and juxta-vascular nodules the connectivity filter drops, and misses
   lesions whose density is not blob-like. Running both exercises the platform's
   core claim - that disagreement is *represented*, not averaged away - using two
   methods that are genuinely independent rather than one model under two names.
2. **It is auditable.** Every candidate traces to a scale, a peak response and a
   threshold, all recorded in the observation.
3. **It costs nothing to deploy.** No weights, no GPU, runs on any CPU.

It remains a candidate generator with heuristic confidence. Having two heuristic
detectors agree is stronger than one, and the grading says exactly that - it does
not turn agreement into a probability.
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
from radion.tools.builtin._morphometry import (
    body_center_x,
    centroid,
    equivalent_diameter,
    max_axial_diameter,
    pca_longest_axis,
    spacing_tuple,
    sphericity,
    surface_area,
)
from radion.tools.manifest import (
    Capability,
    HealthReport,
    HealthStatus,
    Maturity,
    ResourceRequirement,
    ToolManifest,
)

DEFAULTS = {
    "scales_mm": "1.5,2.5,4.0",
    "downsample": 2,          # in-plane factor for the detection stage
    "peak_threshold": 60.0,   # LoG response (HU units) after scale normalisation
    "min_separation_mm": 8.0,
    "grow_hu": -350.0,
    "min_diameter_mm": 5.0,
    "max_diameter_mm": 30.0,
    # Deliberately stricter than the connectivity detector: a blob with low
    # compactness inside lung is usually a vessel cross-section. This trades
    # sensitivity to irregular lesions for a lower false-positive rate, and it is
    # the main reason the two detectors disagree - which is the point.
    "min_sphericity": 0.60,
    "max_candidates": 12,
}


class NoduleBlobAdapter(BaseAdapter):
    manifest = ToolManifest(
        id="radion.nodule-blob",
        name="Nodule candidate detection (multi-scale LoG)",
        version="1.0.0",
        description=(
            "Scale-space Laplacian-of-Gaussian blob detection inside aerated lung, followed by "
            "threshold-based region growing and morphometry. Independent of the connectivity "
            "detector, so agreement between the two is meaningful evidence."
        ),
        adapter="radion.tools.builtin.blob_nodules:NoduleBlobAdapter",
        capabilities=(
            Capability(
                task=TaskKind.DETECTION,
                modalities=(Modality.CT,),
                body_regions=(BodyRegion.CHEST,),
                concepts=(C.pulmonary_nodule,),
                requires_volumetric=True,
                min_slice_count=10,
                produces_mask=True,
                produces_measurements=True,
                produces_geometry=True,
            ),
        ),
        maturity=Maturity.EXPERIMENTAL,
        citation="Multi-scale LoG (Lindberg 1998 scale-space); see docs/integration/nodules.md",
        code_license="AGPL-3.0-or-later",
        commercial_use=True,
        resources=ResourceRequirement(needs_gpu=False, min_ram_gb=3.0, estimated_seconds=8.0),
        parameters=dict(DEFAULTS),
        tags=("nodule", "detection", "chest", "lung", "candidate", "blob"),
    )

    def healthcheck(self) -> HealthReport:
        return HealthReport(
            tool_id=self.manifest.id, status=HealthStatus.OK, detail="CPU-only, no weights required"
        )

    def analyze(self, ctx: ToolContext) -> ToolResult:
        if ctx.series.modality is not Modality.CT:
            return empty_result(f"modality {ctx.series.modality.value} not supported")
        params = {**DEFAULTS, **self.manifest.parameters, **ctx.params}
        volume = ctx.volume
        if volume.shape[0] < 10:
            return empty_result(f"volume has only {volume.shape[0]} slices")

        spacing = spacing_tuple(ctx.geometry)
        voxel_mm3 = ctx.voxel_volume_mm3
        lungs = segment_lungs(volume, voxel_mm3, ctx.geometry)
        lung_region = ndimage.binary_fill_holes(lungs.combined)
        if not lung_region.any():
            return ToolResult(
                observations=[], warnings=list(lungs.warnings), skipped_reason="lung mask is empty"
            )

        body = body_mask(volume)
        scales = [float(value) for value in str(params["scales_mm"]).split(",") if value.strip()]
        factor = max(int(params["downsample"]), 1)

        peaks = self._detect_peaks(volume, lung_region, spacing, scales, factor, params)
        if not peaks:
            return ToolResult(
                observations=[],
                warnings=[*lungs.warnings, "no blob peaks survived thresholding"],
                attributes={"peaks": 0},
            )

        candidates = self._grow_candidates(
            volume, lung_region, peaks, spacing, params, voxel_mm3
        )
        if not candidates:
            return ToolResult(
                observations=[],
                warnings=[*lungs.warnings, "peaks found but none could be delineated"],
                attributes={"peaks": len(peaks)},
            )

        label_array = np.zeros(volume.shape, dtype=np.uint8)
        labels: list[LabelSpec] = []
        observations: list[ObservationDraft] = []
        center_x = body_center_x(body, ctx.geometry)

        candidates.sort(key=lambda c: -c["volume_mm3"])
        for index, cand in enumerate(candidates[: int(params["max_candidates"])], start=1):
            k, j, i = cand["centroid"]
            label_array[cand["slices"]][cand["component"]] = index
            point = ctx.geometry.voxel_to_patient(i, j, k)
            laterality = Laterality.LEFT if point.x >= center_x else Laterality.RIGHT
            diameter = equivalent_diameter(cand["volume_mm3"])

            labels.append(
                LabelSpec(
                    segment_number=index,
                    label=f"blob_nodule_{index}",
                    description=f"Nodule candidate {index} (LoG, {diameter:.1f} mm)",
                    category=C.seg_cat_morphologically_abnormal,
                    type_concept=C.pulmonary_nodule,
                    algorithm_name="radion.nodule-blob",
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
                    measurements=(
                        Measurement(
                            concept=C.volume,
                            quantity=Quantity(
                                value=round(cand["volume_mm3"], 1),
                                unit="mm3",
                                uncertainty=round(cand["volume_mm3"] * 0.12, 1),
                                uncertainty_kind=UncertaintyKind.RANGE,
                                method="voxel_count_after_log_seeded_growth",
                                method_concept=C.voxel_volume_method,
                            ),
                        ),
                        Measurement(
                            concept=C.diameter,
                            quantity=Quantity(
                                value=round(diameter, 2),
                                unit="mm",
                                uncertainty=round(max(spacing) / 2, 2),
                                uncertainty_kind=UncertaintyKind.RANGE,
                                method="equivalent_sphere_diameter",
                            ),
                        ),
                        Measurement(
                            concept=C.sphericity,
                            quantity=Quantity(
                                value=round(cand["sphericity"], 3), unit="1", method="surface_to_volume"
                            ),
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
                        cand["score"],
                        "scale-space blob response; not a calibrated probability of malignancy",
                    ),
                    text=(
                        f"LoG candidate {index}: {diameter:.1f} mm, {cand['volume_mm3']:.0f} mm3, "
                        f"mean {cand['mean_hu']:.0f} HU, scale {cand['scale_mm']:.1f} mm, "
                        f"{laterality.value} lung"
                    ),
                    attributes={
                        "detector": "log_scale_space_v1",
                        "equivalent_diameter_mm": round(diameter, 2),
                        "max_axial_diameter_mm": round(
                            max_axial_diameter(cand["component"], spacing[2], spacing[1]), 2
                        ),
                        "longest_axis_mm": round(pca_longest_axis(cand["component"], spacing), 2),
                        "surface_area_mm2": round(surface_area(cand["component"], spacing), 1),
                        "sphericity": round(cand["sphericity"], 3),
                        "mean_hu": round(cand["mean_hu"], 1),
                        "peak_response": round(cand["peak"], 2),
                        "scale_mm": cand["scale_mm"],
                        "voxels": cand["n_voxels"],
                        "parameters": {
                            "scales_mm": scales,
                            "peak_threshold": params["peak_threshold"],
                            "grow_hu": params["grow_hu"],
                        },
                        "known_limitations": [
                            "vessel crossings can present as round blobs and are a known false-positive source",
                            "compactness threshold (0.60) reduces sensitivity to spiculated or irregular lesions",
                            "juxta-pleural nodules are attenuated by the lung-mask restriction",
                            "no malignancy assessment is made",
                            "heuristic confidence only",
                        ],
                    },
                    local_key=f"blob:{index}",
                )
            )

        return ToolResult(
            observations=observations,
            label_volumes=[LabelVolumeDraft(label_array, tuple(labels), name="blob_candidates")],
            warnings=list(lungs.warnings),
            attributes={
                "candidates": len(observations),
                "peaks": len(peaks),
                "parameters": {
                    "scales_mm": scales,
                    "peak_threshold": params["peak_threshold"],
                },
            },
        )

    # -- detection --------------------------------------------------------
    def _detect_peaks(
        self,
        volume: np.ndarray,
        lung_region: np.ndarray,
        spacing: tuple[float, float, float],
        scales: list[float],
        factor: int,
        params: dict,
    ) -> list[tuple[int, int, int, float, float]]:
        """Return (k, j, i, response, scale_mm) peaks in full-resolution indices."""
        dk, dj, di = spacing
        # In-plane downsample for speed; z is kept because slices are thicker.
        small = volume[:, ::factor, ::factor].astype(np.float32)
        small = np.clip(small, -1000.0, 300.0)
        mask_small = lung_region[:, ::factor, ::factor]

        best_response = np.full(small.shape, -np.inf, dtype=np.float32)
        best_scale = np.zeros(small.shape, dtype=np.float32)

        for scale_mm in scales:
            sigma = (
                max(scale_mm / dk, 0.8),
                max(scale_mm / (dj * factor), 0.8),
                max(scale_mm / (di * factor), 0.8),
            )
            # Negative LoG: bright compact objects on a dark background peak positive.
            response = -ndimage.gaussian_laplace(small, sigma=sigma) * (scale_mm**2)
            response = np.where(mask_small, response, 0.0)
            better = response > best_response
            best_response = np.where(better, response, best_response)
            best_scale = np.where(better, scale_mm, best_scale)

        threshold = float(params["peak_threshold"])
        min_distance_vox = max(int(round(float(params["min_separation_mm"]) / (di * factor))), 1)
        footprint = np.ones((3, max(min_distance_vox, 1), max(min_distance_vox, 1)), dtype=bool)
        local_max = best_response == ndimage.maximum_filter(best_response, footprint=footprint)
        peaks_mask = local_max & (best_response > threshold)

        # Keep the strongest peaks, separated in z as well.
        ks, js, is_ = np.nonzero(peaks_mask)
        found: list[tuple[int, int, int, float, float]] = []
        order = np.argsort(best_response[ks, js, is_])[::-1][: int(params["max_candidates"]) * 3]
        for position in order:
            k, j, i = int(ks[position]), int(js[position]), int(is_[position])
            full = (k, j * factor, i * factor)
            if any(
                (full[0] - other[0]) ** 2 + (full[1] - other[1]) ** 2 + (full[2] - other[2]) ** 2
                < (float(params["min_separation_mm"]) / min(spacing)) ** 2
                for other in (entry[:3] for entry in found)
            ):
                continue
            found.append((full[0], full[1], full[2], float(best_response[k, j, i]), float(best_scale[k, j, i])))
            if len(found) >= int(params["max_candidates"]) * 3:
                break
        return found

    def _grow_candidates(
        self,
        volume: np.ndarray,
        lung_region: np.ndarray,
        peaks: list[tuple[int, int, int, float, float]],
        spacing: tuple[float, float, float],
        params: dict,
        voxel_mm3: float,
    ) -> list[dict]:
        candidates: list[dict] = []
        grow_hu = float(params["grow_hu"])
        min_volume = float(np.pi / 6.0 * float(params["min_diameter_mm"]) ** 3)
        max_volume = float(np.pi / 6.0 * float(params["max_diameter_mm"]) ** 3)
        used: list[tuple[int, int, int]] = []

        for k, j, i, peak, scale_mm in peaks:
            # Region-grow in a local window so a vessel connection cannot pull in
            # the whole mediastinum.
            radius_vox = max(int(round(2.0 * scale_mm / min(spacing))), 4)
            k0, k1 = max(k - radius_vox, 0), min(k + radius_vox + 1, volume.shape[0])
            j0, j1 = max(j - radius_vox, 0), min(j + radius_vox + 1, volume.shape[1])
            i0, i1 = max(i - radius_vox, 0), min(i + radius_vox + 1, volume.shape[2])
            window = volume[k0:k1, j0:j1, i0:i1]
            # Growth is confined to lung. Without this, a seed near the pleura
            # grows into chest wall (HU 42) and produces a plausible-looking
            # "nodule" that is actually the body.
            lung_window = lung_region[k0:k1, j0:j1, i0:i1]
            local_peak = (k - k0, j - j0, i - i0)

            if window[local_peak] <= grow_hu:
                # Peak sits in aerated lung: grow towards the brightest part of the blob.
                search = np.argwhere(window > grow_hu)
                if search.size == 0:
                    continue
                distances = ((search - np.array(local_peak)) ** 2).sum(axis=1)
                local_peak = tuple(int(v) for v in search[int(np.argmin(distances))])

            dense = (window > grow_hu) & lung_window
            labelled, _ = ndimage.label(dense, structure=np.ones((3, 3, 3), dtype=bool))
            component_label = labelled[local_peak]
            if component_label == 0:
                continue
            component = labelled == component_label
            n_voxels = int(component.sum())
            volume_mm3 = n_voxels * voxel_mm3
            if not (min_volume <= volume_mm3 <= max_volume):
                continue

            centre = centroid(component, (k0, j0, i0))
            if any(
                (centre[0] - other[0]) ** 2 + (centre[1] - other[1]) ** 2 + (centre[2] - other[2]) ** 2
                < 9
                for other in used
            ):
                continue

            shape = sphericity(component, volume_mm3, spacing)
            mean_hu = float(window[component].mean())
            if shape < float(params["min_sphericity"]) or not (-600.0 <= mean_hu <= 400.0):
                continue

            used.append(centre)
            candidates.append(
                {
                    "component": component,
                    "slices": np.s_[k0:k1, j0:j1, i0:i1],
                    "centroid": centre,
                    "k0": k0,
                    "k1": k1 - 1,
                    "n_voxels": n_voxels,
                    "volume_mm3": volume_mm3,
                    "sphericity": shape,
                    "mean_hu": mean_hu,
                    "peak": peak,
                    "scale_mm": scale_mm,
                    "score": _heuristic_score(peak, shape),
                }
            )
        return candidates


def _heuristic_score(peak: float, shape: float) -> float:
    """Bounded, documented, and explicitly not a probability."""
    strength = min(peak / 300.0, 1.0)
    return round(min(0.20 + 0.45 * strength + 0.30 * min(max(shape, 0.0), 1.0), 0.95), 3)
