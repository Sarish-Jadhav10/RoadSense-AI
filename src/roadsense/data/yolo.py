"""Non-destructive YOLO dataset export from RoadSense split manifests."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pandas as pd
import yaml

from roadsense.data.bdd100k import FrameRecord
from roadsense.data.splitter import ALL_SPLITS


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _format_yolo_lines(record: FrameRecord) -> str:
    lines: list[str] = []
    for box in record.boxes:
        xc = ((box.x1 + box.x2) / 2.0) / record.width
        yc = ((box.y1 + box.y2) / 2.0) / record.height
        w = (box.x2 - box.x1) / record.width
        h = (box.y2 - box.y1) / record.height
        lines.append(f"{box.class_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
    return "\n".join(lines) + ("\n" if lines else "")


def _safe_yolo_rel_path(rel_path: Path) -> Path:
    """Avoid nested 'images'/'labels' directory names that confuse Ultralytics rsplit."""
    safe_parts = [
        f"_{part}" if part.lower() in ("images", "labels") else part
        for part in rel_path.parent.parts
    ]
    return Path(*safe_parts, rel_path.name)


def export_yolo_dataset(
    records: list[FrameRecord],
    split_df: pd.DataFrame,
    raw_dir: Path,
    output_dir: Path,
    classes: list[str] | tuple[str, ...],
) -> Path:
    """Materialize YOLO labels, image links/copies, split lists, and dataset.yaml.

    Writes exclusively under output_dir so raw_dir remains unmodified.
    """
    raw_root = Path(raw_dir)
    out_root = Path(output_dir)
    images_root = out_root / "images"
    labels_root = out_root / "labels"
    images_root.mkdir(parents=True, exist_ok=True)
    labels_root.mkdir(parents=True, exist_ok=True)

    record_by_rel = {rec.image_rel_path: rec for rec in records}
    active_df = split_df[split_df["split"].isin(ALL_SPLITS)].copy()
    yolo_rel_by_raw: dict[str, Path] = {}

    for rel_str in active_df["image_rel_path"]:
        rec = record_by_rel[rel_str]
        rel_path = Path(rel_str)
        yolo_rel = _safe_yolo_rel_path(rel_path)
        yolo_rel_by_raw[rel_str] = yolo_rel
        _link_or_copy(raw_root / rel_path, images_root / yolo_rel)
        label_dst = labels_root / yolo_rel.with_suffix(".txt")
        label_dst.parent.mkdir(parents=True, exist_ok=True)
        label_dst.write_text(_format_yolo_lines(rec), encoding="utf-8")

    yaml_splits: dict[str, str] = {}
    for split_name in ALL_SPLITS:
        subset = active_df[active_df["split"] == split_name].sort_values(
            ["sequence_id", "image_rel_path"]
        )
        list_file = out_root / f"{split_name}.txt"
        lines = [
            (images_root / yolo_rel_by_raw[rel_str]).resolve().as_posix()
            for rel_str in subset["image_rel_path"]
        ]
        list_file.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        if lines:
            yaml_splits[split_name] = list_file.name

    dataset_yaml: dict[str, object] = {
        "path": out_root.resolve().as_posix(),
        "names": {idx: name for idx, name in enumerate(classes)},
    }
    if "source_train" in yaml_splits:
        dataset_yaml["train"] = yaml_splits["source_train"]
    if "source_val" in yaml_splits:
        dataset_yaml["val"] = yaml_splits["source_val"]
    if "source_test" in yaml_splits:
        dataset_yaml["test"] = yaml_splits["source_test"]
    for extra in ("al_pool", "unseen_shift"):
        if extra in yaml_splits:
            dataset_yaml[extra] = yaml_splits[extra]

    yaml_path = out_root / "dataset.yaml"
    yaml_path.write_text(yaml.safe_dump(dataset_yaml, sort_keys=False), encoding="utf-8")
    return yaml_path
