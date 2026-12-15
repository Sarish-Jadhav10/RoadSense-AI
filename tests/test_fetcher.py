"""Tests for automated BDD100K subset fetching and FiftyOne->BDD conversion."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from roadsense.config import load_config
from roadsense.data import fetch_bdd100k_subset, parse_bdd100k_labels


def test_fetch_bdd100k_subset_parses_cleanly_with_pipeline(tmp_path: Path) -> None:
    fake_samples = {
        "samples": [
            {
                "filepath": "data/src_01.jpg",
                "metadata": {"width": 640, "height": 480},
                "weather": {"label": "clear"},
                "timeofday": {"label": "daytime"},
                "scene": {"label": "highway"},
                "detections": {
                    "detections": [
                        {"label": "car", "bounding_box": [0.1, 0.2, 0.3, 0.4]}
                    ]
                },
            },
            {
                "filepath": "data/rain_01.jpg",
                "metadata": {"width": 640, "height": 480},
                "weather": {"label": "rainy"},
                "timeofday": {"label": "daytime"},
                "scene": {"label": "city street"},
                "detections": {
                    "detections": [
                        {"label": "pedestrian", "bounding_box": [0.2, 0.3, 0.1, 0.2]}
                    ]
                },
            },
            {
                "filepath": "data/night_01.jpg",
                "metadata": {"width": 640, "height": 480},
                "weather": {"label": "foggy"},
                "timeofday": {"label": "night"},
                "scene": {"label": "city street"},
                "detections": {
                    "detections": [
                        {"label": "truck", "bounding_box": [0.4, 0.4, 0.2, 0.2]}
                    ]
                },
            },
        ]
    }

    def fake_downloader(url: str, dest: Path) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if url.endswith("samples.json"):
            dest.write_text(json.dumps(fake_samples), encoding="utf-8")
        else:
            Image.new("RGB", (640, 480), color=(80, 90, 100)).save(dest)
        return dest

    cfg = load_config(env="local")
    raw_dir = tmp_path / "raw"
    fetch_summary = fetch_bdd100k_subset(
        raw_dir=raw_dir,
        data_cfg=cfg["data"],
        source_count=5,
        al_pool_count=5,
        unseen_count=5,
        seed=42,
        downloader=fake_downloader,
    )
    assert fetch_summary["downloaded_images"] == 3
    assert fetch_summary["failed_downloads"] == 0
    assert Path(fetch_summary["labels_file"]).is_file()

    # Verify existing parse_bdd100k_labels ingests fetched files with zero issues.
    records, stats = parse_bdd100k_labels(raw_dir=raw_dir, classes=cfg["data"]["classes"])
    assert len(records) == 3
    assert stats["missing_images"] == 0
    assert all(len(rec.boxes) == 1 for rec in records)
