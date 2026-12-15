"""Run the platform against a labelled cohort and emit a report.

Today the only labelled cohort is the synthetic phantom (exact ground truth).
The runner is written so a real cohort can be plugged in: it needs a per-study
list of reference lesions and, optionally, reference masks.

Usage:

    python -m radion.evaluation --variants nodules,emphysema --seeds 20261025,7

Exit code is 1 if any engineering assertion fails (e.g. a planted 8 mm nodule was
not detected), which makes it usable as a regression gate.
"""

from __future__ import annotations

import argparse
import json
import statistics
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from radion.config import Settings
from radion.dicom.ingest import DirectorySource
from radion.evaluation.metrics import (
    Lesion,
    detection_summary,
    disagreement_rate,
    latency_summary,
    match_lesions,
)
from radion.pipeline.orchestrator import analyse


@dataclass
class StudyEvaluation:
    study_uid: str
    variant: str
    seed: int
    detection: dict
    detection_ge_6mm: dict
    segmentation_dice: float | None
    findings: dict
    metrics: dict
    passes: bool
    notes: list[str]


def _reference_lesions(truth) -> list[Lesion]:  # noqa: ANN001
    return [
        Lesion(
            id=f"truth-{nodule.id}",
            x=nodule.center_mm[0],
            y=nodule.center_mm[1],
            z=nodule.center_mm[2],
            diameter_mm=2.0 * nodule.radius_mm,
        )
        for nodule in truth.nodules
    ]


def _predicted_lesions(bundle) -> list[Lesion]:  # noqa: ANN001
    out: list[Lesion] = []
    for finding in bundle.findings:
        if finding.concept.code != "786838002" or finding.presence.value != "present":
            continue
        if finding.primary_observation_id is None:
            continue
        observation = bundle.observation(finding.primary_observation_id)
        if observation.geometry is None or observation.geometry.point is None:
            continue
        diameter = next(
            (m.quantity.value for m in finding.measurements if m.concept.code == "81827009"),
            None,
        )
        confidence = finding.consensus_confidence.value
        out.append(
            Lesion(
                id=finding.id,
                x=observation.geometry.point.x,
                y=observation.geometry.point.y,
                z=observation.geometry.point.z,
                diameter_mm=diameter,
                score=confidence,
            )
        )
    return out


def _lesion_dice(bundle, finding_id: str, truth: Lesion, artifacts) -> float | None:  # noqa: ANN001
    """Dice between a predicted segment and an idealised reference sphere.

    Exact (not approximate) over the whole volume: the reference is rasterised
    inside its bounding box, and predicted voxels outside that box still count in
    the union via ``pred.sum()``.
    """
    primary = bundle.study.primary_series()
    if primary is None or truth.diameter_mm is None:
        return None

    geometry = _geometry_for(bundle)
    if geometry is None:
        return None

    observation = next(
        (
            bundle.observation(obs_id)
            for obs_id in bundle.finding(finding_id).observation_ids
            if bundle.observation(obs_id).geometry
            and bundle.observation(obs_id).geometry.mask is not None
        ),
        None,
    )
    if observation is None:
        return None

    mask_ref = observation.geometry.mask
    try:
        label_volume = artifacts.load_array(mask_ref.artifact_id)
    except Exception:  # noqa: BLE001 - artifacts may have been pruned
        return None
    predicted = label_volume == mask_ref.segment_number
    if not predicted.any():
        return None

    from radion.domain.geometry import PatientPoint

    # patient_to_voxel returns (i, j, k); masks are indexed (k, j, i). Reorder
    # here, once, rather than letting it be inferred from the shape later.
    i, j, k = geometry.patient_to_voxel(PatientPoint(x=truth.x, y=truth.y, z=truth.z))
    centre = (k, j, i)
    radius_mm = truth.diameter_mm / 2.0
    spacing = (geometry.slice_spacing_mm, geometry.row_spacing_mm, geometry.col_spacing_mm)

    lo = [max(0, int(np.floor(centre[axis] - radius_mm / spacing[axis])) - 1) for axis in range(3)]
    hi = [
        min(predicted.shape[axis], int(np.ceil(centre[axis] + radius_mm / spacing[axis])) + 2)
        for axis in range(3)
    ]
    if any(hi[axis] <= lo[axis] for axis in range(3)):
        return None

    k, j, i = np.ogrid[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    distance_mm = np.sqrt(
        ((k - centre[0]) * spacing[0]) ** 2
        + ((j - centre[1]) * spacing[1]) ** 2
        + ((i - centre[2]) * spacing[2]) ** 2
    )
    reference = distance_mm <= radius_mm
    box = (slice(lo[0], hi[0]), slice(lo[1], hi[1]), slice(lo[2], hi[2]))
    predicted_local = predicted[box]

    intersection = float(np.logical_and(predicted_local, reference).sum())
    truth_total = float(reference.sum())
    predicted_total = float(predicted.sum())
    if truth_total + predicted_total == 0:
        return None
    return round(2.0 * intersection / (truth_total + predicted_total), 4)


def _geometry_for(bundle):  # noqa: ANN001, ANN202
    """Rebuild volume geometry from the study metadata stored in the bundle."""
    primary = bundle.study.primary_series()
    if primary is None or primary.pixel_spacing_mm is None:
        return None
    spacing = primary.effective_slice_spacing_mm
    orientation = primary.image_orientation_patient
    origin = primary.image_position_patient
    if spacing is None or orientation is None or origin is None:
        return None
    from radion.domain.geometry import VolumeGeometry

    return VolumeGeometry(
        frame_of_reference_uid=primary.frame_of_reference_uid or "unknown",
        rows=primary.rows or 1,
        cols=primary.cols or 1,
        slices=max(primary.num_instances, 1),
        row_spacing_mm=primary.pixel_spacing_mm[0],
        col_spacing_mm=primary.pixel_spacing_mm[1],
        slice_spacing_mm=spacing,
        orientation=tuple(orientation),  # type: ignore[arg-type]
        origin=tuple(origin),  # type: ignore[arg-type]
    )


def evaluate_study(
    variant: str, seed: int, workdir: Path, settings: Settings, artifacts=None  # noqa: ANN001
) -> StudyEvaluation:
    from radion.synthetic.phantom import build_volume, write_dicom

    directory = workdir / f"{variant}-{seed}"
    if not directory.exists():
        volume, truth = build_volume(variant, seed)
        write_dicom(directory, volume, truth)
    else:
        _, truth = build_volume(variant, seed)

    started = time.monotonic()
    result = analyse(DirectorySource(directory), settings, artifacts=artifacts)
    wall = time.monotonic() - started
    bundle = result.bundle

    references = _reference_lesions(truth)
    predictions = _predicted_lesions(bundle)
    match = match_lesions(references, predictions)
    summary = detection_summary([match], n_studies=1)

    # Size-stratified reporting. A 4 mm lesion sits below one detector's declared
    # minimum diameter (5 mm) and at the edge of the other's, where partial-volume
    # effects dominate. Reporting one aggregate number would hide that.
    eligible = [lesion for lesion in references if (lesion.diameter_mm or 0) >= 6.0]
    match_eligible = match_lesions(eligible, predictions)
    summary_eligible = detection_summary([match_eligible], n_studies=1)

    # Dice is measured only where a predicted mask exists, against an idealised
    # reference sphere. It quantifies delineation of a known lesion, not
    # segmentation quality on real anatomy.
    dice_scores: list[float] = []
    for pair in match.matches:
        score = _lesion_dice(bundle, pair.prediction.id, pair.truth, artifacts)
        if score is not None:
            dice_scores.append(score)
    segmentation_dice = round(float(np.mean(dice_scores)), 4) if dice_scores else None

    notes: list[str] = []
    # Engineering gates, not clinical ones. Detection is gated on lesions >= 6 mm,
    # which both detectors are declared to cover; smaller lesions are reported but
    # not required, because their detectability is dominated by partial volume.
    if variant in ("nodules", "emphysema") and eligible:
        missed_eligible = summary_eligible["false_negatives"]
        if missed_eligible:
            notes.append(f"missed {missed_eligible} planted nodule(s) >= 6 mm")
        if summary_eligible["diameter_mae_mm"] is not None and summary_eligible["diameter_mae_mm"] > 2.0:
            notes.append(
                f"diameter MAE {summary_eligible['diameter_mae_mm']} mm exceeds 2 mm tolerance"
            )
    if summary["false_positives_per_study"] and summary["false_positives_per_study"] > 2:
        notes.append(f"{summary['false_positives_per_study']} false positives per study (gate: 2)")

    emphysema = next((f for f in bundle.findings if f.concept.code == "87433001"), None)
    if emphysema is not None:
        expected_grade = truth.expected_emphysema
        observed = emphysema.severity.value if emphysema.severity else "unknown"
        if expected_grade == "none" and emphysema.presence.value != "absent":
            notes.append(f"expected no emphysema, got presence={emphysema.presence.value}")
        if expected_grade == "severe" and observed != "severe":
            notes.append(f"expected severe emphysema, got {observed}")

    findings_summary = disagreement_rate([f.model_dump(mode="json") for f in bundle.findings])
    metrics = {**bundle.metrics.model_dump(mode="json"), "measured_wall_s": round(wall, 2)}

    return StudyEvaluation(
        study_uid=bundle.study.study_uid,
        variant=variant,
        seed=seed,
        detection=summary,
        detection_ge_6mm=summary_eligible,
        segmentation_dice=segmentation_dice,
        findings=findings_summary,
        metrics=metrics,
        passes=not notes,
        notes=notes,
    )


def run(variants: list[str], seeds: list[int], settings: Settings | None = None) -> dict:
    evaluations: list[StudyEvaluation] = []
    with tempfile.TemporaryDirectory(prefix="radion-eval-") as tmp:
        workdir = Path(tmp)
        settings = settings or Settings(
            artifacts_dir=workdir / "artifacts",
            work_dir=workdir / "work",
            ingest_dir=workdir,
        )
        from radion.storage.artifacts import ArtifactStore

        artifacts = ArtifactStore(settings.artifacts_dir)
        for variant in variants:
            for seed in seeds:
                evaluations.append(evaluate_study(variant, seed, workdir, settings, artifacts))

    detections = []
    for evaluation in evaluations:
        detections.append(
            {
                "study": evaluation.study_uid,
                "variant": evaluation.variant,
                "seed": evaluation.seed,
                "detection_all": evaluation.detection,
                "detection_ge_6mm": evaluation.detection_ge_6mm,
                "segmentation_dice": evaluation.segmentation_dice,
                "findings": evaluation.findings,
                "latency": latency_summary([evaluation.metrics]),
                "passes": evaluation.passes,
                "notes": evaluation.notes,
            }
        )

    total_tp = sum(e.detection["true_positives"] for e in evaluations)
    total_fn = sum(e.detection["false_negatives"] for e in evaluations)
    total_fp = sum(e.detection["false_positives"] for e in evaluations)
    diameters = [
        abs(value)
        for e in evaluations
        for value in [e.detection.get("diameter_mae_mm")]
        if value is not None
    ]

    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "kind": "engineering_validation",
        "cohort": {
            "name": "synthetic phantom",
            "variants": variants,
            "seeds": seeds,
            "note": (
                "Synthetic anatomy with idealised spherical lesions. Demonstrates that the pipeline "
                "detects and measures what is planted; says nothing about clinical performance."
            ),
        },
        "aggregate": {
            "studies": len(evaluations),
            "sensitivity": round(total_tp / (total_tp + total_fn), 4) if (total_tp + total_fn) else None,
            "false_positives_per_study": round(total_fp / len(evaluations), 3) if evaluations else None,
            "mean_diameter_mae_mm": round(statistics.fmean(diameters), 3) if diameters else None,
            "latency": latency_summary([e.metrics for e in evaluations]),
        },
        "studies": detections,
        "passed": all(e.passes for e in evaluations),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate radion on a labelled cohort")
    parser.add_argument("--variants", default="nodules", help="comma separated")
    parser.add_argument("--seeds", default="20261025", help="comma separated")
    parser.add_argument("--out", default="eval-report.json")
    args = parser.parse_args(argv)

    report = run(
        [v.strip() for v in args.variants.split(",") if v.strip()],
        [int(s) for s in args.seeds.split(",") if s.strip()],
    )
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    aggregate = report["aggregate"]
    print(json.dumps(aggregate, indent=2))
    for study in report["studies"]:
        if not study["passes"]:
            print(f"FAIL {study['variant']}/{study['seed']}: {study['notes']}")
    print(f"report written to {args.out}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
