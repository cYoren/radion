"""Metric implementations: correctness of the measurement apparatus itself."""

from __future__ import annotations

import numpy as np
import pytest

from radion.evaluation.metrics import (
    Lesion,
    auroc,
    average_precision,
    binary_classification,
    calibration_bins,
    detection_summary,
    dice,
    disagreement_rate,
    expected_calibration_error,
    jaccard,
    latency_summary,
    match_lesions,
)


def lesion(id_: str, x: float, y: float = 0.0, z: float = 0.0, diameter: float | None = None) -> Lesion:
    return Lesion(id=id_, x=x, y=y, z=z, diameter_mm=diameter)


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------


def test_exact_match_is_found():
    truth = [lesion("t1", 0.0, diameter=10.0)]
    predictions = [lesion("p1", 1.0, diameter=10.0)]
    result = match_lesions(truth, predictions)
    assert result.true_positives == 1
    assert result.false_positives == []
    assert result.missed == []
    assert result.matches[0].distance_mm == pytest.approx(1.0)


def test_distant_prediction_does_not_match():
    truth = [lesion("t1", 0.0, diameter=6.0)]
    predictions = [lesion("p1", 40.0)]
    result = match_lesions(truth, predictions)
    assert result.true_positives == 0
    assert len(result.missed) == 1
    assert len(result.false_positives) == 1


def test_one_prediction_cannot_match_two_references():
    truth = [lesion("t1", 0.0), lesion("t2", 1.0)]
    predictions = [lesion("p1", 0.5)]
    result = match_lesions(truth, predictions)
    assert result.true_positives == 1
    assert len(result.missed) == 1


def test_matching_radius_scales_with_lesion_size():
    # A 40 mm lesion's centroid may legitimately move further than a 4 mm one.
    small_truth = [lesion("t", 0.0, diameter=4.0)]
    large_truth = [lesion("t", 0.0, diameter=40.0)]
    prediction = [lesion("p", 12.0, diameter=40.0)]
    assert match_lesions(small_truth, prediction).true_positives == 0
    assert match_lesions(large_truth, prediction).true_positives == 1


def test_detection_summary_computes_derived_metrics():
    truth = [lesion("t1", 0.0, diameter=10.0), lesion("t2", 50.0, diameter=10.0)]
    predictions = [lesion("p1", 1.0, diameter=9.0), lesion("fp", 200.0, diameter=8.0)]
    result = match_lesions(truth, predictions)
    summary = detection_summary([result], n_studies=1)
    assert summary["true_positives"] == 1
    assert summary["false_negatives"] == 1
    assert summary["false_positives"] == 1
    assert summary["sensitivity"] == 0.5
    assert summary["precision"] == 0.5
    assert summary["f1"] == 0.5
    assert summary["false_positives_per_study"] == 1.0
    assert summary["diameter_bias_mm"] == pytest.approx(-1.0)


def test_detection_summary_handles_zero_events():
    summary = detection_summary([match_lesions([], [])], n_studies=2)
    assert summary["sensitivity"] is None
    assert summary["precision"] is None


# ---------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------


def test_dice_of_identical_masks_is_one():
    mask = np.zeros((4, 4, 4), dtype=bool)
    mask[1:3, 1:3, 1:3] = True
    assert dice(mask, mask) == 1.0


def test_dice_of_disjoint_masks_is_zero():
    a = np.zeros((4, 4, 4), dtype=bool)
    b = np.zeros((4, 4, 4), dtype=bool)
    a[0, 0, 0] = True
    b[3, 3, 3] = True
    assert dice(a, b) == 0.0


def test_dice_of_two_empty_masks_is_one():
    empty = np.zeros((2, 2, 2), dtype=bool)
    assert dice(empty, empty) == 1.0


def test_jaccard_is_stricter_than_dice():
    a = np.zeros((3, 3, 3), dtype=bool)
    b = np.zeros((3, 3, 3), dtype=bool)
    a[0, 0, 0] = True
    a[1, 1, 1] = True
    b[0, 0, 0] = True
    assert dice(a, b) > jaccard(a, b)


# ---------------------------------------------------------------------------
# Classification metrics
# ---------------------------------------------------------------------------


def test_auroc_perfect_and_inverted():
    assert auroc([0.9, 0.8, 0.2, 0.1], [True, True, False, False]) == 1.0
    assert auroc([0.9, 0.8, 0.2, 0.1], [False, False, True, True]) == 0.0


def test_auroc_handles_ties():
    assert auroc([0.5, 0.5], [True, False]) == 0.5


def test_auroc_requires_both_classes():
    assert auroc([0.9, 0.8], [True, True]) is None


def test_average_precision_ranks_perfectly():
    assert average_precision([0.9, 0.7, 0.2, 0.1], [True, True, False, False]) == 1.0


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------


def test_calibration_bins_recover_a_known_rate():
    probabilities = [0.9] * 10 + [0.1] * 10
    outcomes = [True] * 9 + [False] + [False] * 9 + [True]
    bins = calibration_bins(probabilities, outcomes, bins=10)
    top = next(b for b in bins if b["bin_low"] == 0.9)
    assert top["mean_predicted"] == pytest.approx(0.9)
    assert top["observed_rate"] == pytest.approx(0.9)


def test_ece_is_zero_for_perfectly_calibrated_predictions():
    # Predictions of 1.0 that are all correct, and 0.0 that are all wrong.
    probabilities = [1.0] * 5 + [0.0] * 5
    outcomes = [True] * 5 + [False] * 5
    assert expected_calibration_error(probabilities, outcomes) == pytest.approx(0.0)


def test_ece_is_large_for_overconfident_predictions():
    probabilities = [0.95] * 10
    outcomes = [False] * 10
    assert expected_calibration_error(probabilities, outcomes) > 0.9


# ---------------------------------------------------------------------------
# System-level summaries
# ---------------------------------------------------------------------------


def test_disagreement_rate_counts_statuses():
    findings = [
        {"grade": "B", "status": "supported"},
        {"grade": "C", "status": "conflicting"},
        {"grade": "C", "status": "single_source"},
        {"grade": "C", "status": "single_source"},
    ]
    summary = disagreement_rate(findings)
    assert summary["findings"] == 4
    assert summary["grades"] == {"B": 1, "C": 3}
    assert summary["conflicting_fraction"] == 0.25
    assert summary["single_source_fraction"] == 0.5


def test_latency_summary_uses_medians_and_p95():
    metrics = [{"total_wall_time_s": v, "gpu_seconds": 0.0, "estimated_cost_usd": 0.0001}
               for v in (10.0, 20.0, 30.0, 40.0, 100.0)]
    summary = latency_summary(metrics)
    assert summary["wall_p50_s"] == 30.0
    assert summary["wall_p95_s"] == 88.0
    assert summary["studies"] == 5


def test_binary_classification_counts_the_threshold_inclusively():
    # Scores equal to the threshold are positive ("flagged at or above"); the
    # operating point travels with the numbers so a quoted sensitivity is
    # reproducible.
    summary = binary_classification(
        scores=[0.9, 0.5, 0.5, 0.1, 0.7],
        labels=[True, True, False, False, True],
        threshold=0.5,
    )
    assert summary["threshold"] == 0.5
    assert summary["n"] == 5
    assert summary["true_positives"] == 3  # 0.9, 0.5 (true), 0.7
    assert summary["false_positives"] == 1  # 0.5 (false)
    assert summary["true_negatives"] == 1
    assert summary["false_negatives"] == 0
    assert summary["sensitivity"] == 1.0
    assert summary["specificity"] == 0.5
    assert summary["ppv"] == 0.75
    assert summary["npv"] == 1.0
    assert summary["prevalence"] == 0.6


def test_binary_classification_returns_none_rather_than_dividing_by_zero():
    summary = binary_classification(scores=[0.1, 0.2], labels=[False, False], threshold=0.5)
    assert summary["sensitivity"] is None
    assert summary["specificity"] == 1.0
    assert summary["ppv"] is None
    assert summary["npv"] == 1.0
