"""Detection matching and confidence calibration metrics (ECE, MCE, Brier)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class CalibrationResult:
    """Summary of empirical detection confidence calibration."""

    num_predictions: int
    num_ground_truth: int
    true_positives: int
    false_positives: int
    empirical_precision: float
    empirical_recall: float
    avg_confidence: float
    ece: float
    mce: float
    brier_score: float
    overconfidence_gap: float
    bins: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_predictions": self.num_predictions,
            "num_ground_truth": self.num_ground_truth,
            "true_positives": self.true_positives,
            "false_positives": self.false_positives,
            "empirical_precision": self.empirical_precision,
            "empirical_recall": self.empirical_recall,
            "avg_confidence": self.avg_confidence,
            "ece": self.ece,
            "mce": self.mce,
            "brier_score": self.brier_score,
            "overconfidence_gap": self.overconfidence_gap,
            "bins": self.bins,
        }


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between two (N, 4) and (M, 4) xyxy box arrays."""
    a = np.asarray(boxes_a, dtype=np.float64)
    b = np.asarray(boxes_b, dtype=np.float64)
    if a.size == 0 or b.size == 0:
        return np.zeros((a.shape[0] if a.ndim == 2 else 0, b.shape[0] if b.ndim == 2 else 0))

    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])

    inter_w = np.maximum(0.0, x2 - x1)
    inter_h = np.maximum(0.0, y2 - y1)
    inter_area = inter_w * inter_h

    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter_area

    return np.where(union > 0.0, inter_area / union, 0.0)


def match_predictions_to_gt(
    pred_boxes: np.ndarray,
    pred_classes: np.ndarray,
    pred_scores: np.ndarray,
    gt_boxes: np.ndarray,
    gt_classes: np.ndarray,
    iou_threshold: float = 0.50,
) -> tuple[np.ndarray, np.ndarray]:
    """Greedily match predictions to same-class ground truth by descending confidence.

    Returns (confidences, is_correct) arrays aligned in descending confidence order.
    """
    scores = np.asarray(pred_scores, dtype=np.float64).ravel()
    if scores.size == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    p_boxes = np.asarray(pred_boxes, dtype=np.float64).reshape(-1, 4)
    p_cls = np.asarray(pred_classes, dtype=np.int64).ravel()
    g_boxes = np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 4)
    g_cls = np.asarray(gt_classes, dtype=np.int64).ravel()

    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = np.clip(scores[order], 0.0, 1.0)
    is_correct = np.zeros(len(order), dtype=np.float64)

    if g_boxes.shape[0] == 0:
        return sorted_scores, is_correct

    iou_matrix = compute_iou_matrix(p_boxes[order], g_boxes)
    matched_gt: set[int] = set()

    for idx, orig_idx in enumerate(order):
        cls_id = p_cls[orig_idx]
        best_gt = -1
        best_iou = iou_threshold
        for gt_idx in range(g_boxes.shape[0]):
            if gt_idx in matched_gt or g_cls[gt_idx] != cls_id:
                continue
            iou = iou_matrix[idx, gt_idx]
            if iou >= best_iou:
                best_iou = iou
                best_gt = gt_idx
        if best_gt >= 0:
            matched_gt.add(best_gt)
            is_correct[idx] = 1.0

    return sorted_scores, is_correct


def compute_calibration_metrics(
    confidences: np.ndarray,
    is_correct: np.ndarray,
    num_ground_truth: int,
    n_bins: int = 10,
) -> CalibrationResult:
    """Compute ECE, MCE, Brier score, and reliability bins from matched predictions."""
    if n_bins <= 0:
        raise ValueError(f"n_bins must be positive, got {n_bins!r}")

    confs = np.clip(np.asarray(confidences, dtype=np.float64).ravel(), 0.0, 1.0)
    correct = np.asarray(is_correct, dtype=np.float64).ravel()
    if confs.shape != correct.shape:
        raise ValueError("confidences and is_correct must have the same shape.")

    n_preds = int(confs.size)
    tp = int(correct.sum()) if n_preds > 0 else 0
    fp = n_preds - tp
    precision = float(tp / n_preds) if n_preds > 0 else 0.0
    recall = float(tp / num_ground_truth) if num_ground_truth > 0 else 0.0
    avg_conf = float(confs.mean()) if n_preds > 0 else 0.0
    brier = float(np.mean((confs - correct) ** 2)) if n_preds > 0 else 0.0

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    bins_out: list[dict[str, Any]] = []

    for b_idx in range(n_bins):
        low = float(edges[b_idx])
        high = float(edges[b_idx + 1])
        if b_idx == 0:
            mask = (confs >= low) & (confs <= high)
        else:
            mask = (confs > low) & (confs <= high)

        count = int(mask.sum())
        if count > 0:
            bin_conf = float(confs[mask].mean())
            bin_acc = float(correct[mask].mean())
            gap = abs(bin_acc - bin_conf)
            ece += (count / n_preds) * gap
            mce = max(mce, gap)
        else:
            bin_conf = 0.0
            bin_acc = 0.0
            gap = 0.0

        bins_out.append(
            {
                "bin_lower": round(low, 4),
                "bin_upper": round(high, 4),
                "count": count,
                "avg_confidence": round(bin_conf, 6),
                "accuracy": round(bin_acc, 6),
                "gap": round(gap, 6),
            }
        )

    return CalibrationResult(
        num_predictions=n_preds,
        num_ground_truth=int(num_ground_truth),
        true_positives=tp,
        false_positives=fp,
        empirical_precision=round(precision, 6),
        empirical_recall=round(recall, 6),
        avg_confidence=round(avg_conf, 6),
        ece=round(float(ece), 6),
        mce=round(float(mce), 6),
        brier_score=round(brier, 6),
        overconfidence_gap=round(avg_conf - precision, 6),
        bins=bins_out,
    )
