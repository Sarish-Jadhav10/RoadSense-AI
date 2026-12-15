"""Post-hoc temperature scaling calibration and calibrated frame uncertainty."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar

from roadsense.evaluation.calibration import compute_calibration_metrics

_PROB_EPS = 1e-6


def _probs_to_logits(probs: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(probs, dtype=np.float64), _PROB_EPS, 1.0 - _PROB_EPS)
    return np.log(clipped / (1.0 - clipped))


def _logits_to_probs(logits: np.ndarray) -> np.ndarray:
    z = np.clip(np.asarray(logits, dtype=np.float64), -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-z))


def _binary_nll(probs: np.ndarray, targets: np.ndarray) -> float:
    p = np.clip(probs, _PROB_EPS, 1.0 - _PROB_EPS)
    y = np.asarray(targets, dtype=np.float64)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def compute_frame_uncertainty(
    calibrated_confidences: np.ndarray | list[float],
    empty_frame_score: float = 0.65,
) -> float:
    """Summarize calibrated box confidences into a [0, 1] frame uncertainty score.

    Uses normalized binary Shannon entropy averaged across detections; empty frames
    receive a conservative non-zero score because missed objects under shift
    often produce zero detections above the confidence threshold.
    """
    confs = np.asarray(calibrated_confidences, dtype=np.float64).ravel()
    if confs.size == 0:
        return float(np.clip(empty_frame_score, 0.0, 1.0))

    p = np.clip(confs, _PROB_EPS, 1.0 - _PROB_EPS)
    entropy = -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))
    # Combine normalized entropy with mean (1 - p) so low-confidence boxes rank high.
    score = 0.5 * float(np.mean(entropy)) + 0.5 * float(np.mean(1.0 - p))
    return float(np.clip(score, 0.0, 1.0))


def compute_informative_frame_uncertainty(
    calibrated_confidences: np.ndarray | list[float],
    empty_frame_score: float = 0.15,
    richness_ref_boxes: int = 8,
    top_k: int = 5,
) -> float:
    """Density-weighted detection uncertainty favoring ambiguous, object-rich scenes.

    Prevents empty or 1-box noisy frames from dominating uncertainty-only selection.
    """
    confs = np.asarray(calibrated_confidences, dtype=np.float64).ravel()
    if confs.size == 0:
        return float(np.clip(empty_frame_score, 0.0, 1.0))

    p = np.clip(confs, _PROB_EPS, 1.0 - _PROB_EPS)
    entropy = -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))
    per_box = 0.5 * entropy + 0.5 * (1.0 - p)

    # Focus on the most uncertain detections rather than diluting busy scenes with easy cars.
    k = min(max(1, int(top_k)), per_box.size)
    top_unc = float(np.mean(np.sort(per_box)[-k:]))

    ref = max(1, int(richness_ref_boxes))
    richness = min(1.0, float(np.log1p(confs.size) / np.log1p(ref)))
    return float(np.clip(top_unc * richness, 0.0, 1.0))


@dataclass
class TemperatureScaler:
    """Scalar temperature calibration fitted on validation detection outcomes."""

    temperature: float = 1.0
    nll_before: float | None = None
    nll_after: float | None = None
    ece_before: float | None = None
    ece_after: float | None = None

    def fit(
        self,
        confidences: np.ndarray,
        is_correct: np.ndarray,
        num_ground_truth: int | None = None,
        n_bins: int = 10,
    ) -> TemperatureScaler:
        """Fit T > 0 by minimizing validation negative log-likelihood."""
        confs = np.asarray(confidences, dtype=np.float64).ravel()
        targets = np.asarray(is_correct, dtype=np.float64).ravel()
        if confs.shape != targets.shape:
            raise ValueError("confidences and is_correct must have the same shape.")

        n_gt = int(num_ground_truth if num_ground_truth is not None else targets.sum())
        if confs.size < 2 or np.unique(targets).size < 2:
            self.temperature = 1.0
            if confs.size > 0:
                cal = compute_calibration_metrics(confs, targets, n_gt, n_bins=n_bins)
                nll = _binary_nll(confs, targets)
                self.nll_before = round(nll, 6)
                self.nll_after = round(nll, 6)
                self.ece_before = cal.ece
                self.ece_after = cal.ece
            return self

        logits = _probs_to_logits(confs)
        nll_before = _binary_nll(confs, targets)
        cal_before = compute_calibration_metrics(confs, targets, n_gt, n_bins=n_bins)

        result = minimize_scalar(
            lambda temp: _binary_nll(_logits_to_probs(logits / temp), targets),
            bounds=(0.05, 20.0),
            method="bounded",
        )
        best_temp = float(result.x) if result.success else 1.0
        calibrated = _logits_to_probs(logits / best_temp)
        nll_after = _binary_nll(calibrated, targets)

        # Keep T=1.0 if optimization could not improve validation NLL.
        if nll_after > nll_before:
            best_temp = 1.0
            calibrated = confs
            nll_after = nll_before

        cal_after = compute_calibration_metrics(calibrated, targets, n_gt, n_bins=n_bins)
        self.temperature = round(best_temp, 6)
        self.nll_before = round(nll_before, 6)
        self.nll_after = round(nll_after, 6)
        self.ece_before = cal_before.ece
        self.ece_after = cal_after.ece
        return self

    def transform(self, confidences: np.ndarray | list[float]) -> np.ndarray:
        """Apply fitted temperature scaling to raw [0, 1] confidence scores."""
        if self.temperature <= 0:
            raise ValueError(f"temperature must be positive, got {self.temperature!r}")
        confs = np.asarray(confidences, dtype=np.float64)
        if confs.size == 0:
            return confs.copy()
        logits = _probs_to_logits(confs)
        return _logits_to_probs(logits / self.temperature)

    def to_dict(self) -> dict[str, Any]:
        return {
            "temperature": self.temperature,
            "nll_before": self.nll_before,
            "nll_after": self.nll_after,
            "ece_before": self.ece_before,
            "ece_after": self.ece_after,
        }

    def save(self, path: Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: Path) -> TemperatureScaler:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**payload)
