"""Automated balanced BDD100K subset fetcher from public HuggingFace mirror."""

from __future__ import annotations

import json
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

import requests

from roadsense.data.splitter import classify_frame_domain

HF_BDD100K_BASE_URL = "https://huggingface.co/datasets/dgural/bdd100k/resolve/main"


def _download_file(
    url: str,
    dest: Path,
    timeout: int = 30,
    session: requests.Session | None = None,
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        return dest

    client = session or requests
    with client.get(url, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        tmp_dest = dest.with_suffix(dest.suffix + ".part")
        with tmp_dest.open("wb") as handle:
            for chunk in resp.iter_content(chunk_size=65536):
                if chunk:
                    handle.write(chunk)
        tmp_dest.replace(dest)
    return dest


def _extract_attr_label(sample: dict[str, Any], key: str) -> str:
    val = sample.get(key)
    if isinstance(val, dict):
        label = val.get("label")
        return str(label).strip().lower() if label else "undefined"
    if isinstance(val, str) and val.strip():
        return val.strip().lower()
    return "undefined"


def _convert_fiftyone_sample_to_bdd(sample: dict[str, Any], filename: str) -> dict[str, Any]:
    meta = sample.get("metadata") or {}
    width = int(meta.get("width") or 1280)
    height = int(meta.get("height") or 720)

    raw_dets = ((sample.get("detections") or {}).get("detections")) or []
    labels: list[dict[str, Any]] = []
    for det in raw_dets:
        if not isinstance(det, dict):
            continue
        bbox = det.get("bounding_box")
        category = det.get("label")
        if not category or not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            continue
        x_norm, y_norm, w_norm, h_norm = (float(v) for v in bbox)
        x1 = max(0.0, x_norm * width)
        y1 = max(0.0, y_norm * height)
        x2 = min(float(width), (x_norm + w_norm) * width)
        y2 = min(float(height), (y_norm + h_norm) * height)
        if x2 <= x1 or y2 <= y1:
            continue
        labels.append(
            {
                "category": str(category).strip().lower(),
                "box2d": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
            }
        )

    return {
        "name": filename,
        "attributes": {
            "weather": _extract_attr_label(sample, "weather"),
            "timeofday": _extract_attr_label(sample, "timeofday"),
            "scene": _extract_attr_label(sample, "scene"),
        },
        "labels": labels,
    }


def fetch_bdd100k_subset(
    raw_dir: Path,
    data_cfg: dict[str, Any],
    source_count: int = 600,
    al_pool_count: int = 400,
    unseen_count: int = 300,
    seed: int = 42,
    max_workers: int = 12,
    base_url: str = HF_BDD100K_BASE_URL,
    downloader: Callable[[str, Path], Path] | None = None,
) -> dict[str, Any]:
    """Download a balanced BDD100K subset into raw_dir/bdd100k/{images,labels}."""
    bdd_root = Path(raw_dir) / "bdd100k"
    cache_dir = Path(raw_dir) / ".hf_cache"
    images_dir = bdd_root / "images"
    labels_dir = bdd_root / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    samples_json_path = cache_dir / "samples.json"
    session = requests.Session()
    dl = downloader or (lambda url, dest: _download_file(url, dest, session=session))
    dl(f"{base_url.rstrip('/')}/samples.json", samples_json_path)

    payload = json.loads(samples_json_path.read_text(encoding="utf-8"))
    samples = payload.get("samples", payload) if isinstance(payload, dict) else payload
    if not isinstance(samples, list):
        raise ValueError(f"Unexpected samples.json structure in {samples_json_path}")

    buckets: dict[str, list[dict[str, Any]]] = {
        "source": [],
        "al_pool": [],
        "unseen_shift": [],
    }
    for sample in samples:
        if not isinstance(sample, dict) or not sample.get("filepath"):
            continue
        weather = _extract_attr_label(sample, "weather")
        tod = _extract_attr_label(sample, "timeofday")
        domain = classify_frame_domain(weather, tod, data_cfg)
        if domain in buckets:
            buckets[domain].append(sample)

    rng = random.Random(seed)
    targets = {
        "source": max(0, int(source_count)),
        "al_pool": max(0, int(al_pool_count)),
        "unseen_shift": max(0, int(unseen_count)),
    }

    chosen_samples: list[tuple[str, dict[str, Any]]] = []
    domain_selected_counts: dict[str, int] = {}
    for domain, target_n in targets.items():
        pool = sorted(buckets[domain], key=lambda s: str(s["filepath"]))
        rng.shuffle(pool)
        picked = pool[:target_n]
        domain_selected_counts[domain] = len(picked)
        chosen_samples.extend((domain, item) for item in picked)

    base_clean = base_url.rstrip("/")
    bdd_records: list[dict[str, Any]] = []
    download_jobs: list[tuple[str, Path, dict[str, Any]]] = []
    for _, sample in chosen_samples:
        rel_fp = str(sample["filepath"]).lstrip("/")
        filename = Path(rel_fp).name
        img_url = f"{base_clean}/{rel_fp}"
        img_dest = images_dir / filename
        download_jobs.append((img_url, img_dest, sample))

    failed = 0
    succeeded_records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as executor:
        future_map = {
            executor.submit(dl, url, dest): (dest.name, sample)
            for url, dest, sample in download_jobs
        }
        for future in as_completed(future_map):
            filename, sample = future_map[future]
            try:
                future.result()
                succeeded_records.append(_convert_fiftyone_sample_to_bdd(sample, filename))
            except Exception:
                failed += 1

    bdd_records = sorted(succeeded_records, key=lambda rec: rec["name"])
    labels_file = labels_dir / "det_subset.json"
    labels_file.write_text(json.dumps(bdd_records, indent=2), encoding="utf-8")

    return {
        "status": "fetched",
        "raw_bdd_dir": str(bdd_root),
        "labels_file": str(labels_file),
        "available_per_domain": {k: len(v) for k, v in buckets.items()},
        "requested_per_domain": targets,
        "selected_per_domain": domain_selected_counts,
        "downloaded_images": len(bdd_records),
        "failed_downloads": failed,
    }
