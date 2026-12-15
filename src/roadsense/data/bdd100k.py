"""Robust BDD100K label parsing and auditable frame manifest builder."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
GENERIC_IMAGE_DIRS = frozenset({"images", "raw", "bdd100k", "100k", "train", "val", "test"})


@dataclass(frozen=True)
class BoundingBox:
    """Validated 2D object detection bounding box in pixel coordinates."""

    category: str
    class_id: int
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass(frozen=True)
class FrameRecord:
    """Single labeled frame normalized from BDD100K metadata."""

    frame_id: str
    sequence_id: str
    image_rel_path: str
    label_rel_path: str
    weather: str
    timeofday: str
    scene: str
    width: int
    height: int
    boxes: tuple[BoundingBox, ...] = field(default_factory=tuple)


def _normalize_tag(value: Any) -> str:
    if value is None:
        return "undefined"
    text = str(value).strip().lower()
    return text if text else "undefined"


def extract_sequence_id(record: dict[str, Any], image_rel_path: Path) -> str:
    """Determine a deterministic sequence identifier for a frame.

    Precedence:
      1. Explicit sequence/video field in JSON (`sequence_id`, `videoName`, `video_name`, `video_id`)
      2. Non-generic parent directory containing the image (e.g. `clips/seq_001/0001.jpg`)
      3. Prefix before `-` or `_` when the trailing token is a numeric frame index
      4. Image stem fallback (single-frame sequence)
    """
    for key in ("sequence_id", "videoName", "video_name", "video_id"):
        raw = record.get(key)
        if raw is not None and str(raw).strip():
            return str(raw).strip()

    parent_name = image_rel_path.parent.name
    if parent_name and parent_name.lower() not in GENERIC_IMAGE_DIRS:
        return parent_name

    stem = image_rel_path.stem
    for sep in ("-", "_"):
        if sep in stem:
            prefix, suffix = stem.rsplit(sep, 1)
            if prefix and suffix.isdigit():
                return prefix
    return stem


def _index_images(raw_dir: Path) -> dict[str, list[Path]]:
    """Index image files under raw_dir by basename and stem for O(1) lookup."""
    by_name: dict[str, list[Path]] = {}
    for path in sorted(raw_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            rel = path.relative_to(raw_dir)
            by_name.setdefault(path.name, []).append(rel)
            by_name.setdefault(path.stem, []).append(rel)
    return by_name


def _resolve_image_path(
    name: str, raw_dir: Path, image_index: dict[str, list[Path]]
) -> Path | None:
    candidate = Path(name)
    direct = raw_dir / candidate
    if direct.is_file():
        return candidate

    matches = image_index.get(candidate.name) or image_index.get(candidate.stem)
    if not matches:
        return None
    if len(matches) == 1:
        return matches[0]
    # Prefer path sharing the trailing parent segment when multiple splits share stems.
    target_parent = candidate.parent.name
    for match in matches:
        if target_parent and match.parent.name == target_parent:
            return match
    return sorted(matches)[0]


def _extract_raw_objects(record: dict[str, Any]) -> list[dict[str, Any]]:
    if isinstance(record.get("labels"), list):
        return [obj for obj in record["labels"] if isinstance(obj, dict)]
    frames = record.get("frames")
    if isinstance(frames, list) and frames and isinstance(frames[0], dict):
        objects = frames[0].get("objects")
        if isinstance(objects, list):
            return [obj for obj in objects if isinstance(obj, dict)]
    return []


def _parse_boxes(
    raw_objects: list[dict[str, Any]],
    class_to_id: dict[str, int],
    width: int,
    height: int,
) -> tuple[BoundingBox, ...]:
    parsed: list[BoundingBox] = []
    for obj in raw_objects:
        category = _normalize_tag(obj.get("category"))
        if category not in class_to_id:
            continue
        box = obj.get("box2d")
        if not isinstance(box, dict):
            continue
        try:
            x1 = max(0.0, min(float(width), float(box["x1"])))
            y1 = max(0.0, min(float(height), float(box["y1"])))
            x2 = max(0.0, min(float(width), float(box["x2"])))
            y2 = max(0.0, min(float(height), float(box["y2"])))
        except (KeyError, TypeError, ValueError):
            continue
        if x2 <= x1 or y2 <= y1:
            continue
        parsed.append(
            BoundingBox(
                category=category,
                class_id=class_to_id[category],
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
            )
        )
    return tuple(parsed)


def _iter_json_records(label_file: Path) -> list[dict[str, Any]]:
    with label_file.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        if "name" in payload or "frames" in payload or "labels" in payload:
            if "name" not in payload:
                payload = {**payload, "name": label_file.stem}
            return [payload]
        if isinstance(payload.get("items"), list):
            return [item for item in payload["items"] if isinstance(item, dict)]
    raise ValueError(f"Unsupported BDD100K label JSON structure in {label_file}")


def parse_bdd100k_labels(
    raw_dir: Path,
    classes: list[str] | tuple[str, ...],
    label_files: list[Path] | None = None,
) -> tuple[list[FrameRecord], dict[str, int]]:
    """Parse BDD100K JSON labels under raw_dir into validated FrameRecord objects."""
    raw_path = Path(raw_dir)
    if not raw_path.is_dir():
        raise FileNotFoundError(f"Raw dataset directory does not exist: {raw_path}")

    class_to_id = {cls.strip().lower(): idx for idx, cls in enumerate(classes)}
    discovered_labels = (
        sorted(label_files)
        if label_files is not None
        else sorted(
            p
            for p in raw_path.rglob("*.json")
            if not any(part.startswith((".", "_")) for part in p.relative_to(raw_path).parts)
        )
    )
    if not discovered_labels:
        raise FileNotFoundError(f"No JSON label files found under {raw_path}")

    image_index = _index_images(raw_path)
    records: list[FrameRecord] = []
    seen_frames: set[str] = set()
    stats = {
        "label_files": len(discovered_labels),
        "raw_records": 0,
        "missing_images": 0,
        "duplicate_frames_skipped": 0,
        "invalid_images": 0,
    }

    for label_file in discovered_labels:
        label_rel = label_file.relative_to(raw_path).as_posix()
        for raw_rec in _iter_json_records(label_file):
            stats["raw_records"] += 1
            raw_name = str(raw_rec.get("name") or "").strip()
            if not raw_name:
                stats["missing_images"] += 1
                continue

            img_rel = _resolve_image_path(raw_name, raw_path, image_index)
            if img_rel is None:
                stats["missing_images"] += 1
                continue

            img_rel_posix = img_rel.as_posix()
            if img_rel_posix in seen_frames:
                stats["duplicate_frames_skipped"] += 1
                continue

            try:
                with Image.open(raw_path / img_rel) as img:
                    width, height = img.size
            except Exception:
                stats["invalid_images"] += 1
                continue

            if width <= 0 or height <= 0:
                stats["invalid_images"] += 1
                continue

            attrs = raw_rec.get("attributes")
            if not isinstance(attrs, dict):
                attrs = {}

            boxes = _parse_boxes(_extract_raw_objects(raw_rec), class_to_id, width, height)
            seq_id = extract_sequence_id(raw_rec, img_rel)
            frame_id = img_rel.stem

            seen_frames.add(img_rel_posix)
            records.append(
                FrameRecord(
                    frame_id=frame_id,
                    sequence_id=seq_id,
                    image_rel_path=img_rel_posix,
                    label_rel_path=label_rel,
                    weather=_normalize_tag(attrs.get("weather")),
                    timeofday=_normalize_tag(attrs.get("timeofday")),
                    scene=_normalize_tag(attrs.get("scene")),
                    width=width,
                    height=height,
                    boxes=boxes,
                )
            )

    records.sort(key=lambda rec: (rec.sequence_id, rec.image_rel_path))
    return records, stats


def build_manifest(records: list[FrameRecord]) -> pd.DataFrame:
    """Convert parsed FrameRecord list into an auditable pandas DataFrame."""
    columns = [
        "frame_id",
        "sequence_id",
        "image_rel_path",
        "label_rel_path",
        "weather",
        "timeofday",
        "scene",
        "width",
        "height",
        "num_boxes",
        "categories",
    ]
    rows = [
        {
            "frame_id": rec.frame_id,
            "sequence_id": rec.sequence_id,
            "image_rel_path": rec.image_rel_path,
            "label_rel_path": rec.label_rel_path,
            "weather": rec.weather,
            "timeofday": rec.timeofday,
            "scene": rec.scene,
            "width": rec.width,
            "height": rec.height,
            "num_boxes": len(rec.boxes),
            "categories": "|".join(sorted({box.category for box in rec.boxes})),
        }
        for rec in records
    ]
    return pd.DataFrame(rows, columns=columns)
