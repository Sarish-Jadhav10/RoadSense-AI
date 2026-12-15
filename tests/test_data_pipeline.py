"""Tests for BDD100K manifest parsing, sequence splitting, and YOLO export."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from PIL import Image

from roadsense.cli import main as cli_main
from roadsense.config import load_config
from roadsense.data import (
    assign_domains_and_splits,
    build_manifest,
    export_yolo_dataset,
    parse_bdd100k_labels,
    verify_no_sequence_leakage,
    write_split_artifacts,
)


def _create_image(path: Path, width: int = 1280, height: int = 720) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (width, height), color=(120, 120, 120)).save(path)


def _build_synthetic_bdd_fixture(raw_dir: Path) -> None:
    """Create synthetic BDD100K images + aggregated & per-image JSON labels."""
    img_root = raw_dir / "bdd100k" / "images" / "100k" / "train"
    # 6 source sequences (clear + daytime), 2 frames each via numeric suffix
    agg_records = []
    for seq_idx in range(1, 7):
        for frame_idx in (1, 2):
            name = f"srcseq{seq_idx:02d}-{frame_idx:04d}.jpg"
            _create_image(img_root / name)
            agg_records.append(
                {
                    "name": name,
                    "attributes": {
                        "weather": "clear",
                        "timeofday": "daytime",
                        "scene": "highway",
                    },
                    "labels": [
                        {
                            "category": "car",
                            "box2d": {"x1": 100.0, "y1": 200.0, "x2": 300.0, "y2": 400.0},
                        },
                        {
                            "category": "drivable area",
                            "poly2d": [],
                        },
                    ],
                }
            )

    # Mixed sequence: frame 1 is clear/daytime, frame 2 enters night -> whole seq must go unseen_shift
    for frame_idx, tod in ((1, "daytime"), (2, "night")):
        name = f"mixedseq-{frame_idx:04d}.jpg"
        _create_image(img_root / name)
        agg_records.append(
            {
                "name": name,
                "attributes": {"weather": "clear", "timeofday": tod, "scene": "city street"},
                "labels": [
                    {
                        "category": "pedestrian",
                        "box2d": {"x1": -10.0, "y1": 50.0, "x2": 90.0, "y2": 250.0},
                    }
                ],
            }
        )

    # AL pool sequence (rainy, daytime) via explicit videoName
    for frame_idx in (1, 2):
        name = f"rain_a_{frame_idx}.jpg"
        _create_image(img_root / name)
        agg_records.append(
            {
                "name": name,
                "videoName": "rain_clip_alpha",
                "attributes": {"weather": "rainy", "timeofday": "daytime", "scene": "city street"},
                "labels": [
                    {
                        "category": "traffic sign",
                        "box2d": {"x1": 500.0, "y1": 100.0, "x2": 560.0, "y2": 180.0},
                    }
                ],
            }
        )

    # Missing image record (must be counted cleanly without crashing)
    agg_records.append(
        {
            "name": "does_not_exist.jpg",
            "attributes": {"weather": "clear", "timeofday": "daytime"},
            "labels": [],
        }
    )

    labels_dir = raw_dir / "bdd100k" / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)
    (labels_dir / "det_train.json").write_text(json.dumps(agg_records), encoding="utf-8")

    # Per-image BDD100K format (foggy, daytime -> unseen_shift)
    fog_img = raw_dir / "bdd100k" / "images" / "100k" / "val" / "fog_clip_01.jpg"
    _create_image(fog_img)
    per_img_payload = {
        "name": "fog_clip_01.jpg",
        "attributes": {"weather": "foggy", "timeofday": "daytime", "scene": "residential"},
        "frames": [
            {
                "objects": [
                    {
                        "category": "truck",
                        "box2d": {"x1": 200.0, "y1": 100.0, "x2": 600.0, "y2": 500.0},
                    }
                ]
            }
        ],
    }
    (labels_dir / "fog_clip_01.json").write_text(
        json.dumps(per_img_payload), encoding="utf-8"
    )


def test_parse_split_and_leakage_protection(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    splits_dir = tmp_path / "splits"
    _build_synthetic_bdd_fixture(raw_dir)
    cfg = load_config(env="local")

    records, stats = parse_bdd100k_labels(raw_dir=raw_dir, classes=cfg["data"]["classes"])
    assert stats["missing_images"] == 1
    assert len(records) == 17  # 12 source + 2 mixed + 2 rain + 1 fog

    manifest_df = build_manifest(records)
    split_df = assign_domains_and_splits(manifest_df, cfg["data"], seed=42)
    verify_no_sequence_leakage(split_df)

    # Mixed sequence touching night must be promoted to unseen_shift in full.
    mixed_rows = split_df[split_df["sequence_id"] == "mixedseq"]
    assert set(mixed_rows["split"]) == {"unseen_shift"}

    # Rain clip grouped by explicit videoName goes to al_pool.
    rain_rows = split_df[split_df["sequence_id"] == "rain_clip_alpha"]
    assert set(rain_rows["split"]) == {"al_pool"}

    # Foggy frame (`fog_clip_01` -> sequence `fog_clip`) goes to unseen_shift.
    fog_rows = split_df[split_df["sequence_id"] == "fog_clip"]
    assert set(fog_rows["split"]) == {"unseen_shift"}

    # Source sequences split across train/val/test deterministically.
    summary = write_split_artifacts(split_df, splits_dir=splits_dir, parse_stats=stats)
    assert summary["splits"]["source_train"]["sequences"] == 4
    assert summary["splits"]["source_val"]["sequences"] == 1
    assert summary["splits"]["source_test"]["sequences"] == 1
    assert (splits_dir / "manifest.csv").is_file()
    assert (splits_dir / "splits_summary.json").is_file()

    # Re-running with same seed produces identical splits.
    split_df_2 = assign_domains_and_splits(manifest_df, cfg["data"], seed=42)
    assert split_df["split"].tolist() == split_df_2["split"].tolist()


def test_export_yolo_dataset_resolves_nested_images_dir(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "processed" / "yolo"
    _build_synthetic_bdd_fixture(raw_dir)
    cfg = load_config(env="local")

    records, _ = parse_bdd100k_labels(raw_dir=raw_dir, classes=cfg["data"]["classes"])
    manifest_df = build_manifest(records)
    split_df = assign_domains_and_splits(manifest_df, cfg["data"], seed=42)

    yaml_path = export_yolo_dataset(
        records=records,
        split_df=split_df,
        raw_dir=raw_dir,
        output_dir=out_dir,
        classes=cfg["data"]["classes"],
    )
    assert yaml_path.is_file()
    dataset_cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    assert dataset_cfg["names"][2] == "car"

    # Simulate Ultralytics img2label_paths (replace last '/images/' with '/labels/')
    train_lines = (out_dir / "source_train.txt").read_text(encoding="utf-8").strip().splitlines()
    assert len(train_lines) > 0
    for img_path_str in train_lines:
        assert Path(img_path_str).is_file()
        head, tail = img_path_str.rsplit("/images/", 1)
        expected_label = Path(f"{head}/labels/{tail}").with_suffix(".txt")
        assert expected_label.is_file()
        content = expected_label.read_text(encoding="utf-8").strip().splitlines()
        assert len(content) == 1
        cls_id, xc, yc, w, h = content[0].split()
        assert cls_id == "2"  # car
        for val in (float(xc), float(yc), float(w), float(h)):
            assert 0.0 <= val <= 1.0


def test_verify_no_sequence_leakage_catches_overlap() -> None:
    import pandas as pd

    bad_df = pd.DataFrame(
        [
            {"sequence_id": "seq1", "split": "source_train"},
            {"sequence_id": "seq1", "split": "source_val"},
        ]
    )
    with pytest.raises(AssertionError, match="Sequence leakage"):
        verify_no_sequence_leakage(bad_df)


def test_cli_prepare_splits_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    raw_dir = tmp_path / "raw"
    splits_dir = tmp_path / "splits"
    processed_dir = tmp_path / "processed"
    _build_synthetic_bdd_fixture(raw_dir)

    exit_code = cli_main(
        [
            "prepare-splits",
            "--env",
            "local",
            "--raw-dir",
            str(raw_dir),
            "--splits-dir",
            str(splits_dir),
            "--processed-dir",
            str(processed_dir),
            "--export-yolo",
        ]
    )
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["sequence_leakage_verified"] is True
    assert Path(payload["yolo_dataset_yaml"]).is_file()
