"""Evaluation and uncertainty calibration metrics for RoadSense AI."""

from roadsense.evaluation.calibration import (
    CalibrationResult,
    compute_calibration_metrics,
    compute_iou_matrix,
    match_predictions_to_gt,
)
from roadsense.evaluation.temperature import (
    TemperatureScaler,
    compute_frame_uncertainty,
    compute_informative_frame_uncertainty,
)

__all__ = [
    "CalibrationResult",
    "TemperatureScaler",
    "compute_calibration_metrics",
    "compute_frame_uncertainty",
    "compute_informative_frame_uncertainty",
    "compute_iou_matrix",
    "match_predictions_to_gt",
]
