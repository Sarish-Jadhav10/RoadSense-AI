"""Detection model training and domain-shift evaluation for RoadSense AI."""

from roadsense.models.detector import (
    collect_split_predictions,
    evaluate_detector_across_domains,
    fit_temperature_calibration,
    train_baseline_detector,
)

__all__ = [
    "collect_split_predictions",
    "evaluate_detector_across_domains",
    "fit_temperature_calibration",
    "train_baseline_detector",
]
