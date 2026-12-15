"""Evaluation metrics.

Pure functions, no I/O, no framework. They exist so that claims about model
behaviour can be computed reproducibly from stored evidence rather than asserted
in a README.

**These metrics measure engineering behaviour.** They say nothing about clinical
validity unless the cohort, the reference standard and the reading protocol are
clinically appropriate. `EVALUATION.md` is explicit about that distinction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Lesion:
    """A lesion as either a prediction or a reference, in patient space."""

    id: str
    x: float
    y: float
    z: float
    diameter_mm: float | None = None
    score: float | None = None

    @property
    def point(self) -> tuple[float, float, float]:
        return (self.x, self.y, self.z)

    def distance_to(self, other: Lesion) -> float:
        return math.dist(self.point, other.point)


@dataclass
class MatchedPair:
    truth: Lesion
    prediction: Lesion
    distance_mm: float
    diameter_error_mm: float | None


@dataclass
class DetectionResult:
    matches: list[MatchedPair] = field(default_factory=list)
    missed: list[Lesion] = field(default_factory=list)
    false_positives: list[Lesion] = field(default_factory=list)

    @property
    def true_positives(self) -> int:
        return len(self.matches)


def match_lesions(
    truth: list[Lesion],
    predictions: list[Lesion],
    *,
    max_distance_mm: float = 10.0,
    distance_scales_with_size: bool = True,
) -> DetectionResult:
    """Greedy nearest-neighbour matching, one prediction per reference lesion.

    The matching radius grows with lesion size by default (half the reference
    diameter, minimum 5 mm), because a 20 mm lesion's centroid can legitimately
    move further than a 4 mm lesion's. This rule must be stated in any published
    result; detection sensitivity is meaningless without it.
    """
    result = DetectionResult()
    remaining = list(predictions)
    for reference in truth:
        radius = max_distance_mm
        if distance_scales_with_size and reference.diameter_mm:
            radius = max(5.0, 0.5 * reference.diameter_mm + 2.0)
        if not remaining:
            result.missed.append(reference)
            continue
        distances = [reference.distance_to(candidate) for candidate in remaining]
        best = int(np.argmin(distances))
        if distances[best] <= radius:
            prediction = remaining.pop(best)
            diameter_error = None
            if reference.diameter_mm and prediction.diameter_mm:
                diameter_error = prediction.diameter_mm - reference.diameter_mm
            result.matches.append(
                MatchedPair(
                    truth=reference,
                    prediction=prediction,
                    distance_mm=distances[best],
                    diameter_error_mm=diameter_error,
                )
            )
        else:
            result.missed.append(reference)
    result.false_positives = remaining
    return result


def detection_summary(results: list[DetectionResult], n_studies: int) -> dict:
    tp = sum(r.true_positives for r in results)
    fn = sum(len(r.missed) for r in results)
    fp = sum(len(r.false_positives) for r in results)
    sensitivity = tp / (tp + fn) if (tp + fn) else None
    precision = tp / (tp + fp) if (tp + fp) else None
    f1 = (
        2 * precision * sensitivity / (precision + sensitivity)
        if precision and sensitivity
        else None
    )
    errors = [m.diameter_error_mm for r in results for m in r.matches if m.diameter_error_mm is not None]
    distances = [m.distance_mm for r in results for m in r.matches]
    return {
        "studies": n_studies,
        "true_positives": tp,
        "false_negatives": fn,
        "false_positives": fp,
        "sensitivity": round(sensitivity, 4) if sensitivity is not None else None,
        "precision": round(precision, 4) if precision is not None else None,
        "f1": round(f1, 4) if f1 is not None else None,
        "false_positives_per_study": round(fp / n_studies, 3) if n_studies else None,
        "diameter_bias_mm": round(float(np.mean(errors)), 3) if errors else None,
        "diameter_mae_mm": round(float(np.mean(np.abs(errors))), 3) if errors else None,
        "localisation_median_mm": round(float(np.median(distances)), 3) if distances else None,
    }


# ---------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------


def dice(prediction: np.ndarray, reference: np.ndarray) -> float:
    prediction = prediction.astype(bool)
    reference = reference.astype(bool)
    denominator = prediction.sum() + reference.sum()
    if denominator == 0:
        return 1.0  # both empty: agreement, not a division error
    return float(2.0 * np.logical_and(prediction, reference).sum() / denominator)


def jaccard(prediction: np.ndarray, reference: np.ndarray) -> float:
    prediction = prediction.astype(bool)
    reference = reference.astype(bool)
    union = np.logical_or(prediction, reference).sum()
    return float(1.0 if union == 0 else np.logical_and(prediction, reference).sum() / union)


def boundary_distance_mm(prediction: np.ndarray, reference: np.ndarray, spacing_mm: tuple[float, float, float]) -> float | None:
    """Mean symmetric surface distance, using voxel-face distance as the boundary."""
    from scipy import ndimage

    pred_surface = prediction.astype(bool) & ~ndimage.binary_erosion(prediction.astype(bool))
    ref_surface = reference.astype(bool) & ~ndimage.binary_erosion(reference.astype(bool))
    if not pred_surface.any() or not ref_surface.any():
        return None
    # Distance transform with anisotropic sampling.
    dt_ref = ndimage.distance_transform_edt(~ref_surface, sampling=spacing_mm)
    dt_pred = ndimage.distance_transform_edt(~pred_surface, sampling=spacing_mm)
    return float((dt_ref[pred_surface].mean() + dt_pred[ref_surface].mean()) / 2.0)


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------


def auroc(scores: list[float], labels: list[bool]) -> float | None:
    """Rank-based AUROC with tie handling (Mann-Whitney U)."""
    positives = [s for s, y in zip(scores, labels, strict=True) if y]
    negatives = [s for s, y in zip(scores, labels, strict=True) if not y]
    if not positives or not negatives:
        return None
    wins = 0.0
    for p in positives:
        for n in negatives:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return round(wins / (len(positives) * len(negatives)), 4)


def binary_classification(scores: list[float], labels: list[bool], threshold: float) -> dict:
    """Sensitivity/specificity and the confusion counts at one operating point.

    The threshold is part of the result: a sensitivity quoted without its
    operating point is not reproducible.
    """
    if len(scores) != len(labels):
        raise ValueError("scores and labels must be the same length")
    tp = fp = tn = fn = 0
    for score, label in zip(scores, labels, strict=True):
        predicted = score >= threshold
        if label and predicted:
            tp += 1
        elif label:
            fn += 1
        elif predicted:
            fp += 1
        else:
            tn += 1

    def ratio(numerator: int, denominator: int) -> float | None:
        return round(numerator / denominator, 4) if denominator else None

    return {
        "threshold": round(float(threshold), 6),
        "n": len(labels),
        "positives": tp + fn,
        "negatives": tn + fp,
        "true_positives": tp,
        "false_positives": fp,
        "true_negatives": tn,
        "false_negatives": fn,
        "sensitivity": ratio(tp, tp + fn),
        "specificity": ratio(tn, tn + fp),
        "ppv": ratio(tp, tp + fp),
        "npv": ratio(tn, tn + fn),
        "prevalence": ratio(tp + fn, len(labels)),
    }


def average_precision(scores: list[float], labels: list[bool]) -> float | None:
    """Area under the precision-recall curve (step interpolation)."""
    if not any(labels):
        return None
    order = np.argsort(scores)[::-1]
    y = np.asarray(labels, dtype=float)[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    precision = tp / np.maximum(tp + fp, 1e-9)
    recall = tp / tp[-1]
    # Include the (0,1) start point so the curve is anchored.
    precision = np.concatenate(([1.0], precision))
    recall = np.concatenate(([0.0], recall))
    return round(float(np.sum(np.diff(recall) * precision[1:])), 4)


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------


def calibration_bins(
    probabilities: list[float],
    outcomes: list[bool],
    bins: int = 10,
) -> list[dict]:
    if len(probabilities) != len(outcomes):
        raise ValueError("probabilities and outcomes must be the same length")
    edges = np.linspace(0.0, 1.0, bins + 1)
    out: list[dict] = []
    for index in range(bins):
        low, high = edges[index], edges[index + 1]
        members = [
            (p, y)
            for p, y in zip(probabilities, outcomes, strict=True)
            if (low <= p < high) or (index == bins - 1 and p == 1.0)
        ]
        if not members:
            continue
        mean_p = float(np.mean([p for p, _ in members]))
        observed = float(np.mean([1.0 if y else 0.0 for _, y in members]))
        out.append(
            {
                "bin_low": round(float(low), 2),
                "bin_high": round(float(high), 2),
                "n": len(members),
                "mean_predicted": round(mean_p, 4),
                "observed_rate": round(observed, 4),
            }
        )
    return out


def expected_calibration_error(probabilities: list[float], outcomes: list[bool], bins: int = 10) -> float | None:
    groups = calibration_bins(probabilities, outcomes, bins)
    total = sum(group["n"] for group in groups)
    if not total:
        return None
    ece = sum(
        group["n"] / total * abs(group["mean_predicted"] - group["observed_rate"])
        for group in groups
    )
    return round(float(ece), 4)


# ---------------------------------------------------------------------------
# Evidence-graph behaviour (not model accuracy)
# ---------------------------------------------------------------------------


def disagreement_rate(findings: list[dict]) -> dict:
    """How often the platform had to report a conflict, and how it graded things.

    This measures the *system*, not the disease: a tool that is confidently wrong
    and a tool that is cautiously right both affect this number.
    """
    total = len(findings)
    if not total:
        return {"findings": 0}
    grades: dict[str, int] = {}
    statuses: dict[str, int] = {}
    for finding in findings:
        grades[finding.get("grade", "?")] = grades.get(finding.get("grade", "?"), 0) + 1
        statuses[finding.get("status", "?")] = statuses.get(finding.get("status", "?"), 0) + 1
    return {
        "findings": total,
        "grades": grades,
        "statuses": statuses,
        "conflicting_fraction": round(statuses.get("conflicting", 0) / total, 4),
        "single_source_fraction": round(statuses.get("single_source", 0) / total, 4),
    }


def latency_summary(metrics: list[dict]) -> dict:
    if not metrics:
        return {}
    wall = [m.get("total_wall_time_s", 0.0) for m in metrics]
    gpu = [m.get("gpu_seconds", 0.0) for m in metrics]
    cost = [m.get("estimated_cost_usd", 0.0) for m in metrics]
    return {
        "studies": len(metrics),
        "wall_p50_s": round(float(np.median(wall)), 2),
        "wall_p95_s": round(float(np.percentile(wall, 95)), 2),
        "gpu_seconds_per_study": round(float(np.mean(gpu)), 3),
        "cost_per_study_usd": round(float(np.mean(cost)), 6),
    }


# ---------------------------------------------------------------------------
# Patient-level resampling
# ---------------------------------------------------------------------------


def patient_bootstrap(
    rows: list[dict],
    *,
    metric: str,
    patient_key: str = "patient_key",
    value_key: str = "value",
    iterations: int = 1000,
    alpha: float = 0.05,
    seed: int = 20261112,
) -> list[float] | None:
    """95 % interval for a mean, resampling **patients**, not observations.

    Observations from one patient are not independent, so resampling them
    directly would understate the interval.

    Aggregation detail: each bootstrap replicate resamples patients with
    replacement and takes the mean of every observation belonging to the picked
    patients, so a patient with four tasks does not outvote one with a single
    task by accident of which replicate it landed in — it does so in the data,
    which is the honest weighting.
    """
    values = [
        (str(row.get(patient_key)), float(row[value_key]))
        for row in rows
        if row.get(value_key) is not None and row.get(patient_key) is not None
    ]
    if len(values) < 2:
        return None

    by_patient: dict[str, list[float]] = {}
    for key, value in values:
        by_patient.setdefault(key, []).append(value)
    keys = sorted(by_patient)
    if len(keys) < 2:
        return None

    rng = np.random.default_rng(seed)
    means: list[float] = []
    for _ in range(iterations):
        picked = rng.choice(len(keys), size=len(keys), replace=True)
        sample: list[float] = []
        for index in picked:
            sample.extend(by_patient[keys[int(index)]])
        if sample:
            means.append(float(np.mean(sample)))
    if not means:
        return None
    return [
        round(float(np.percentile(means, 100 * alpha / 2)), 4),
        round(float(np.percentile(means, 100 * (1 - alpha / 2))), 4),
    ]


def bootstrap_proportion(
    hits: list[bool],
    patient_keys: list[str],
    *,
    iterations: int = 1000,
    alpha: float = 0.05,
    seed: int = 20261112,
) -> list[float] | None:
    """95 % interval for a hit rate, resampling patients."""
    if len(hits) != len(patient_keys):
        raise ValueError("hits and patient_keys must be the same length")
    rows = [
        {"patient_key": key, "value": 1.0 if hit else 0.0}
        for hit, key in zip(hits, patient_keys, strict=True)
    ]
    return patient_bootstrap(rows, metric="hit_rate", iterations=iterations, alpha=alpha, seed=seed)
