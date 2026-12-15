"""Study / series classification.

The router needs to know what it is looking at. This module answers that with
*explainable* rules: every decision carries the reason it was made, and the
result is stored with the study so a user can see why a given tool ran (or did
not). Metadata keywords are tried first; a cheap intensity heuristic over the
volume breaks ties when descriptions are uninformative, which is common in
real-world archives.
"""

from __future__ import annotations

import numpy as np

from radion.dicom.ingest import StudyBundle
from radion.domain.enums import BodyRegion, Modality
from radion.domain.study import SeriesMeta, SeriesRole, StudyClassification

REGION_KEYWORDS: dict[BodyRegion, tuple[str, ...]] = {
    BodyRegion.CHEST: ("chest", "thorax", "thoracic", "lung", "pulmonary", "hrct", "rib"),
    BodyRegion.CARDIAC: ("cardiac", "coronary", "heart", "myocard", "aortic valve"),
    BodyRegion.HEAD: ("head", "brain", "cranial", "intracranial", "skull", "stroke"),
    BodyRegion.NECK: ("neck", "cervical soft tissue", "thyroid", "larynx"),
    BodyRegion.ABDOMEN: ("abdomen", "abdominal", "liver", "renal", "kidney", "pancrea", "biliary"),
    BodyRegion.PELVIS: ("pelvis", "pelvic", "prostate", "bladder", "rectal"),
    BodyRegion.SPINE: ("spine", "spinal", "lumbar", "thoracic spine", "c-spine", "myelogram"),
    BodyRegion.BREAST: ("breast", "mammo", "tomosynthesis"),
    BodyRegion.MSK: ("shoulder", "knee", "hip", "wrist", "ankle", "femur", "tibia", "elbow", "hand", "foot"),
}

DICOM_BODY_PART: dict[str, BodyRegion] = {
    "CHEST": BodyRegion.CHEST,
    "THORAX": BodyRegion.CHEST,
    "ABDOMEN": BodyRegion.ABDOMEN,
    "HEAD": BodyRegion.HEAD,
    "BRAIN": BodyRegion.HEAD,
    "PELVIS": BodyRegion.PELVIS,
    "NECK": BodyRegion.NECK,
    "SPINE": BodyRegion.SPINE,
    "BREAST": BodyRegion.BREAST,
    "EXTREMITY": BodyRegion.MSK,
    "SHOULDER": BodyRegion.MSK,
    "KNEE": BodyRegion.MSK,
    "HEART": BodyRegion.CARDIAC,
}

CONTRAST_HINTS = ("+c", "with contrast", "contrast enhanced", "post contrast", "arterial phase", "venous phase", "portal venous")


def classify(bundle: StudyBundle) -> StudyClassification:
    reasons: list[str] = []
    source_series = [s for s in bundle.series if s.modality not in (Modality.SEG, Modality.SR)]
    if not source_series:
        return StudyClassification(
            modality=Modality.OT,
            body_region=BodyRegion.UNKNOWN,
            region_confidence=0.0,
            reasons=("no source series",),
        )

    modality = _dominant_modality(source_series)
    reasons.append(f"modality {modality.value} from {sum(1 for s in source_series if s.modality is modality)} series")

    region, confidence, region_reason = _classify_region(source_series, bundle)
    reasons.append(region_reason)

    contrast = _classify_contrast(source_series)
    if contrast is not None:
        reasons.append(f"contrast {'present' if contrast else 'absent'} ({'tag or description'})")

    primary = _choose_primary(source_series, bundle)
    if primary:
        reasons.append(
            f"primary series {primary.series_number or '?'} "
            f"({primary.description or 'no description'}, {primary.num_instances} images, "
            f"{primary.effective_slice_spacing_mm or 0:.2f}mm)"
        )

    return StudyClassification(
        modality=modality,
        body_region=region,
        region_confidence=confidence,
        is_contrast_enhanced=contrast,
        is_volumetric=primary.is_volumetric if primary else False,
        is_projection=primary.is_projection if primary else False,
        primary_series_uid=primary.series_uid if primary else None,
        reasons=tuple(reasons),
    )


def _dominant_modality(series: list[SeriesMeta]) -> Modality:
    weight: dict[Modality, int] = {}
    for s in series:
        weight[s.modality] = weight.get(s.modality, 0) + max(s.num_instances, 1)
    return max(weight.items(), key=lambda kv: kv[1])[0]


def _classify_region(series: list[SeriesMeta], bundle: StudyBundle) -> tuple[BodyRegion, float, str]:
    text_parts = [bundle.study_description or ""]
    for s in series:
        for attr in (s.description, s.protocol_name):
            if attr:
                text_parts.append(attr)
        if s.body_part:
            mapped = DICOM_BODY_PART.get(s.body_part.upper())
            if mapped:
                # An explicit BodyPartExamined is strong evidence.
                if mapped is BodyRegion.CHEST and _looks_like_lung(bundle):
                    return mapped, 0.95, "BodyPartExamined=chest confirmed by lung-density content"
                return mapped, 0.9, f"BodyPartExamined={s.body_part}"

    text = " ".join(text_parts).lower()
    hits: dict[BodyRegion, int] = {}
    for region, keywords in REGION_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw in text)
        if score:
            hits[region] = score
    if hits:
        region = max(hits.items(), key=lambda kv: kv[1])[0]
        return region, min(0.5 + 0.1 * hits[region], 0.85), f"series/study description matches '{region.value}'"

    # Metadata did not help. Use the pixels for CT.
    if any(s.modality is Modality.CT for s in series) and _looks_like_lung(bundle):
        return BodyRegion.CHEST, 0.7, "no textual hint; CT content shows aerated lung (density heuristic)"
    if any(s.modality is Modality.CT for s in series) and _looks_like_head(bundle):
        return BodyRegion.HEAD, 0.6, "no textual hint; CT content shows a skull-like high-density ring"
    return BodyRegion.UNKNOWN, 0.2, "no metadata or content evidence for a body region"


def _looks_like_lung(bundle: StudyBundle) -> bool:
    volume = next((v for v in bundle.volumes.values() if v.series.modality is Modality.CT), None)
    if volume is None:
        return False
    # Sample every 8th slice: cheap and adequate for a region decision.
    sample = volume.array[::8]
    if sample.size == 0:
        return False
    aerated = float(np.mean(sample < -500.0))
    return aerated > 0.08


def _looks_like_head(bundle: StudyBundle) -> bool:
    volume = next((v for v in bundle.volumes.values() if v.series.modality is Modality.CT), None)
    if volume is None:
        return False
    middle = volume.array[volume.array.shape[0] // 2]
    bone = float(np.mean(middle > 300.0))
    air_outside = float(np.mean(middle < -800.0))
    return 0.02 < bone < 0.25 and air_outside < 0.05


def _classify_contrast(series: list[SeriesMeta]) -> bool | None:
    votes: list[bool] = []
    for s in series:
        if s.contrast_agent:
            votes.append(True)
        text = f"{s.description or ''} {s.protocol_name or ''}".lower()
        if any(hint in text for hint in CONTRAST_HINTS):
            votes.append(True)
        elif text and s.modality is Modality.CT:
            votes.append(False)
    if not votes:
        return None
    return sum(votes) >= len(votes) / 2


def _choose_primary(series: list[SeriesMeta], bundle: StudyBundle) -> SeriesMeta | None:
    candidates = [s for s in series if s.series_uid in bundle.volumes]
    if not candidates:
        candidates = series

    def score(s: SeriesMeta) -> tuple:
        role_rank = {
            SeriesRole.PRIMARY_VOLUME: 0,
            SeriesRole.PRIMARY_PROJECTION: 0,
            SeriesRole.REFORMAT: 1,
            SeriesRole.PERFUSION: 2,
            SeriesRole.MIP: 3,
            SeriesRole.MINIP: 3,
            SeriesRole.OTHER: 4,
            SeriesRole.LOCALIZER: 9,
        }.get(s.role, 5)
        spacing = s.effective_slice_spacing_mm or 99.0
        return (role_rank, s.plane != "axial", spacing, -s.num_instances)

    return sorted(candidates, key=score)[0] if candidates else None
