"""Tests for detection IoU matching and confidence calibration metrics."""

from __future__ import annotations

import numpy as np
import pytest

from roadsense.evaluation import (
    compute_calibration_metrics,
    compute_iou_matrix,
    match_predictions_to_gt,
)


def test_compute_iou_matrix_exact_partial_disjoint() -> None:
    a = np.array([[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]])
    b = np.array([[0.0, 0.0, 10.0, 10.0], [5.0, 0.0, 15.0, 10.0]])
    iou = compute_iou_matrix(a, b)
    assert iou.shape == (2, 2)
    assert np.isclose(iou[0, 0], 1.0)
    assert np.isclose(iou[0, 1], 50.0 / 150.0)
    assert np.isclose(iou[1, 0], 0.0)

    empty_iou = compute_iou_matrix(np.empty((0, 4)), b)
    assert empty_iou.shape == (0, 2)


def test_match_predictions_to_gt_enforces_one_to_one_and_class() -> None:
    gt_boxes = np.array([[10.0, 10.0, 50.0, 50.0]])
    gt_cls = np.array([2])  # car

    # Duplicate high/low conf cars + wrong-class box overlapping the same GT
    pred_boxes = np.array(
        [
            [10.0, 10.0, 50.0, 50.0],
            [11.0, 10.0, 50.0, 50.0],
            [10.0, 10.0, 50.0, 50.0],
        ]
    )
    pred_cls = np.array([2, 2, 0])
    pred_scores = np.array([0.70, 0.90, 0.95])

    confs, correct = match_predictions_to_gt(
        pred_boxes=pred_boxes,
        pred_classes=pred_cls,
        pred_scores=pred_scores,
        gt_boxes=gt_boxes,
        gt_classes=gt_cls,
        iou_threshold=0.50,
    )
    # Ordered by descending score: 0.95 (wrong class -> 0), 0.90 (TP -> 1), 0.70 (dup -> 0)
    assert np.allclose(confs, [0.95, 0.90, 0.70])
    assert np.array_equal(correct, [0.0, 1.0, 0.0])


def test_compute_calibration_metrics_perfect_vs_overconfident() -> None:
    perfect = compute_calibration_metrics(
        confidences=np.array([1.0, 1.0, 0.0]),
        is_correct=np.array([1.0, 1.0, 0.0]),
        num_ground_truth=2,
        n_bins=10,
    )
    assert perfect.ece == 0.0
    assert perfect.brier_score == 0.0
    assert perfect.true_positives == 2
    assert perfect.false_positives == 1

    overconf = compute_calibration_metrics(
        confidences=np.array([0.95, 0.92, 0.88, 0.90]),
        is_correct=np.array([0.0, 0.0, 0.0, 1.0]),
        num_ground_truth=4,
        n_bins=10,
    )
    assert overconf.ece > 0.6
    assert overconf.overconfidence_gap > 0.6

    empty = compute_calibration_metrics(
        confidences=np.empty(0),
        is_correct=np.empty(0),
        num_ground_truth=3,
    )
    assert empty.num_predictions == 0
    assert empty.ece == 0.0

    with pytest.raises(ValueError, match="n_bins"):
        compute_calibration_metrics(np.array([0.5]), np.array([1.0]), 1, n_bins=0)
