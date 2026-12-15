"""Tests for OOD feature-distance detection and Evidently drift reporting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from roadsense.diagnostics import (
    FeatureDistanceOOD,
    extract_image_feature_table,
    run_evidently_drift_report,
)


def _write_synthetic_road_images(root: Path, count: int, rgb: tuple[int, int, int], noise_seed: int) -> list[Path]:
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(noise_seed)
    paths = []
    for idx in range(count):
        arr = np.clip(
            np.full((90, 160, 3), rgb, dtype=np.int16)
            + rng.integers(-18, 19, size=(90, 160, 3)),
            0,
            255,
        ).astype(np.uint8)
        p = root / f"img_{idx:03d}.png"
        Image.fromarray(arr).save(p)
        paths.append(p)
    return paths


def test_feature_distance_ood_and_evidently_drift(tmp_path: Path) -> None:
    src_imgs = _write_synthetic_road_images(tmp_path / "source", count=12, rgb=(165, 175, 185), noise_seed=1)
    shift_imgs = _write_synthetic_road_images(tmp_path / "night", count=12, rgb=(18, 22, 35), noise_seed=2)

    src_df = extract_image_feature_table(src_imgs)
    shift_df = extract_image_feature_table(shift_imgs)
    feature_cols = [c for c in src_df.columns if c != "image_path"]

    ood = FeatureDistanceOOD(k_neighbors=3).fit(src_df[feature_cols].to_numpy())
    src_scores = ood.score(src_df[feature_cols].to_numpy())
    shift_scores = ood.score(shift_df[feature_cols].to_numpy())

    assert float(shift_scores.mean()) > float(src_scores.mean()) * 2.0
    assert ood.predict_is_ood(shift_df[feature_cols].to_numpy()).mean() >= 0.9

    drift_summary = run_evidently_drift_report(
        reference_df=src_df,
        current_df=shift_df,
        output_dir=tmp_path / "reports",
        report_name="source_vs_night",
    )
    assert drift_summary["drifted_columns_count"] >= 3.0
    assert drift_summary["dataset_drift_detected"] is True
    assert Path(drift_summary["json_path"]).is_file()
