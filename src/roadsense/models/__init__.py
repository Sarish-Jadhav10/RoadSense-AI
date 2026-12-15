"""Detection model training and domain-shift evaluation for RoadSense AI."""

from roadsense.models.detector import (
    evaluate_detector_across_domains,
    train_baseline_detector,
)

__all__ = [
    "evaluate_detector_across_domains",
    "train_baseline_detector",
]
