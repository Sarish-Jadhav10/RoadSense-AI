"""Image-space / embedding OOD detection and Evidently distribution drift reports."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

IMAGE_FEATURE_COLUMNS = (
    "brightness_mean",
    "brightness_std",
    "contrast_p95_p05",
    "r_mean",
    "g_mean",
    "b_mean",
    "saturation_mean",
    "edge_density",
    "laplacian_var",
)


def extract_image_stats(image_path: Path, thumb_size: tuple[int, int] = (160, 90)) -> dict[str, float]:
    """Extract compact, interpretable visual shift features from a road-scene image."""
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    resized = cv2.resize(bgr, thumb_size, interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV).astype(np.float32) / 255.0
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx * gx + gy * gy)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())

    p95, p05 = np.percentile(gray, [95, 5])
    return {
        "brightness_mean": float(gray.mean()),
        "brightness_std": float(gray.std()),
        "contrast_p95_p05": float(p95 - p05),
        "r_mean": float(rgb[:, :, 0].mean()),
        "g_mean": float(rgb[:, :, 1].mean()),
        "b_mean": float(rgb[:, :, 2].mean()),
        "saturation_mean": float(hsv[:, :, 1].mean()),
        "edge_density": float(grad_mag.mean()),
        "laplacian_var": lap_var,
    }


def extract_image_feature_table(image_paths: list[Path]) -> pd.DataFrame:
    """Compute IMAGE_FEATURE_COLUMNS for a list of image paths."""
    rows = []
    for path in image_paths:
        stats = extract_image_stats(path)
        stats["image_path"] = str(path)
        rows.append(stats)
    cols = ["image_path", *IMAGE_FEATURE_COLUMNS]
    return pd.DataFrame(rows, columns=cols)


@dataclass
class FeatureDistanceOOD:
    """Regularized Mahalanobis + k-NN feature-distance OOD detector."""

    k_neighbors: int = 5
    regularization: float = 1e-2
    threshold_quantile: float = 0.95
    mean_: np.ndarray | None = field(default=None, repr=False)
    std_: np.ndarray | None = field(default=None, repr=False)
    inv_cov_: np.ndarray | None = field(default=None, repr=False)
    ref_scaled_: np.ndarray | None = field(default=None, repr=False)
    threshold_: float = 0.0

    def fit(self, features: np.ndarray) -> FeatureDistanceOOD:
        """Fit reference statistics on in-distribution features (N, D)."""
        x = np.asarray(features, dtype=np.float64)
        if x.ndim != 2 or x.shape[0] < 2:
            raise ValueError(f"Expected 2D array with >=2 samples, got shape {x.shape}.")

        mean = x.mean(axis=0)
        std = x.std(axis=0)
        std = np.where(std < 1e-6, 1.0, std)
        scaled = (x - mean) / std

        cov = np.cov(scaled, rowvar=False)
        if cov.ndim == 0:
            cov = np.array([[float(cov)]], dtype=np.float64)
        reg_cov = cov + self.regularization * np.eye(scaled.shape[1], dtype=np.float64)
        inv_cov = np.linalg.pinv(reg_cov)

        self.mean_ = mean
        self.std_ = std
        self.inv_cov_ = inv_cov
        self.ref_scaled_ = scaled

        train_scores = self.score(x)
        self.threshold_ = float(np.quantile(train_scores, self.threshold_quantile))
        return self

    def score(self, features: np.ndarray) -> np.ndarray:
        """Return combined Mahalanobis + k-NN distance OOD score for each row."""
        if (
            self.mean_ is None
            or self.std_ is None
            or self.inv_cov_ is None
            or self.ref_scaled_ is None
        ):
            raise RuntimeError("FeatureDistanceOOD must be fitted before calling score().")

        x = np.asarray(features, dtype=np.float64)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        scaled = (x - self.mean_) / self.std_

        # Regularized Mahalanobis distance to in-distribution mean
        mahal = np.sqrt(np.maximum(0.0, np.sum((scaled @ self.inv_cov_) * scaled, axis=1)))

        # Mean Euclidean distance to k nearest reference samples
        diffs = scaled[:, None, :] - self.ref_scaled_[None, :, :]
        dists = np.sqrt(np.sum(diffs * diffs, axis=2))
        k = min(max(1, self.k_neighbors), self.ref_scaled_.shape[0])
        knn_dist = np.mean(np.partition(dists, k - 1, axis=1)[:, :k], axis=1)

        return 0.5 * mahal + 0.5 * knn_dist

    def predict_is_ood(self, features: np.ndarray) -> np.ndarray:
        """Return boolean mask where OOD score exceeds fitted in-distribution quantile."""
        return self.score(features) > self.threshold_


def run_evidently_drift_report(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    feature_columns: list[str] | tuple[str, ...] = IMAGE_FEATURE_COLUMNS,
    output_dir: Path | None = None,
    report_name: str = "drift_report",
    save_html: bool = False,
) -> dict[str, Any]:
    """Run Evidently DataDriftPreset comparing current_df against reference_df."""
    cols = [col for col in feature_columns if col in reference_df.columns and col in current_df.columns]
    if not cols:
        raise ValueError("No overlapping feature columns found between reference and current data.")

    ref = reference_df[cols].reset_index(drop=True)
    cur = current_df[cols].reset_index(drop=True)

    snapshot = Report([DataDriftPreset()]).run(current_data=cur, reference_data=ref)
    snap_dict = snapshot.dict()

    drifted_count = 0.0
    drifted_share = 0.0
    for metric in snap_dict.get("metrics", []):
        metric_name = str(metric.get("metric_name", ""))
        if metric_name.startswith("DriftedColumnsCount"):
            val = metric.get("value", {})
            drifted_count = float(val.get("count", 0.0))
            drifted_share = float(val.get("share", 0.0))
            break

    summary: dict[str, Any] = {
        "reference_rows": int(len(ref)),
        "current_rows": int(len(cur)),
        "num_features": len(cols),
        "drifted_columns_count": drifted_count,
        "drifted_columns_share": round(drifted_share, 6),
        "dataset_drift_detected": drifted_share >= 0.5,
    }

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        json_path = out_path / f"{report_name}.json"
        json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        summary["json_path"] = str(json_path)
        if save_html:
            html_path = out_path / f"{report_name}.html"
            snapshot.save_html(str(html_path))
            summary["html_path"] = str(html_path)

    return summary
