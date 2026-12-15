"""YOLOv8 baseline training, MLflow logging, and cross-domain calibration evaluation."""

from __future__ import annotations

import gc
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

import mlflow
import numpy as np
import torch
import yaml
from PIL import Image

from roadsense.evaluation.calibration import (
    compute_calibration_metrics,
    match_predictions_to_gt,
)
from roadsense.evaluation.temperature import TemperatureScaler
from roadsense.reproducibility import set_seed
from roadsense.runtime import ensure_output_dirs, get_runtime_info, resolve_device


def _default_yolo_factory(weights: str) -> Any:
    from ultralytics import YOLO

    return YOLO(weights)


def _normalize_mlflow_uri(uri_or_path: str) -> str:
    lowered = uri_or_path.strip().lower()
    if lowered.startswith("file://"):
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
        return uri_or_path
    if lowered.startswith(
        ("http://", "https://", "sqlite://", "postgresql://", "mysql://", "databricks")
    ):
        return uri_or_path

    target = Path(uri_or_path).expanduser().resolve()
    if target.suffix == ".db":
        target.parent.mkdir(parents=True, exist_ok=True)
        db_path = target
    else:
        target.mkdir(parents=True, exist_ok=True)
        db_path = target / "mlflow.db"
    return f"sqlite:///{db_path.as_posix()}"


def _resolve_dataset_yaml(cfg: dict[str, Any], dataset_yaml: Path | None = None) -> Path:
    candidate = (
        Path(dataset_yaml)
        if dataset_yaml is not None
        else Path(cfg["paths"]["processed_dir"]) / "yolo" / "dataset.yaml"
    )
    if not candidate.is_file():
        raise FileNotFoundError(
            f"YOLO dataset.yaml not found at {candidate}. "
            "Run 'roadsense prepare-splits --export-yolo' first."
        )
    return candidate


def _sanitize_metric_key(name: str) -> str:
    return (
        name.replace("metrics/", "")
        .replace("(B)", "")
        .replace("-", "_")
        .replace("/", "_")
        .strip("_")
    )


def _extract_ultralytics_metrics(results: Any) -> dict[str, float]:
    metrics: dict[str, float] = {}
    raw_dict = getattr(results, "results_dict", None)
    if isinstance(raw_dict, dict):
        for key, value in raw_dict.items():
            try:
                metrics[_sanitize_metric_key(str(key))] = round(float(value), 6)
            except (TypeError, ValueError):
                continue
    return metrics


def _resolve_split_image_list(dataset_yaml_path: Path, split_name: str) -> Path | None:
    data_cfg = yaml.safe_load(dataset_yaml_path.read_text(encoding="utf-8")) or {}
    root = Path(data_cfg.get("path", dataset_yaml_path.parent))

    yaml_key_map = {
        "source_train": ("source_train", "train"),
        "source_val": ("source_val", "val"),
        "source_test": ("source_test", "test"),
    }
    candidates = yaml_key_map.get(split_name, (split_name,))
    rel_entry = None
    for key in candidates:
        if key in data_cfg and data_cfg[key]:
            rel_entry = data_cfg[key]
            break

    if rel_entry is None:
        fallback = dataset_yaml_path.parent / f"{split_name}.txt"
        return fallback if fallback.is_file() else None

    entry_path = Path(str(rel_entry))
    resolved = entry_path if entry_path.is_absolute() else (root / entry_path)
    return resolved if resolved.is_file() else None


def _read_split_images(list_file: Path) -> list[Path]:
    lines = [line.strip() for line in list_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [Path(line) for line in lines]


def _write_split_eval_yaml(
    base_yaml_path: Path,
    split_name: str,
    split_list_path: Path,
    temp_dir: Path,
) -> Path:
    base_cfg = yaml.safe_load(base_yaml_path.read_text(encoding="utf-8")) or {}
    eval_cfg = {
        "path": str(Path(base_cfg.get("path", base_yaml_path.parent)).resolve().as_posix()),
        "names": base_cfg["names"],
        "train": str(split_list_path.resolve().as_posix()),
        "val": str(split_list_path.resolve().as_posix()),
    }
    out_yaml = temp_dir / f"{split_name}_eval.yaml"
    out_yaml.write_text(yaml.safe_dump(eval_cfg, sort_keys=False), encoding="utf-8")
    return out_yaml


def _load_yolo_gt_boxes(image_path: Path, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    posix = image_path.as_posix()
    if "/images/" in posix:
        head, tail = posix.rsplit("/images/", 1)
        label_path = Path(f"{head}/labels/{tail}").with_suffix(".txt")
    else:
        label_path = image_path.with_suffix(".txt")

    if not label_path.is_file():
        return np.empty((0, 4), dtype=np.float64), np.empty(0, dtype=np.int64)

    boxes: list[list[float]] = []
    classes: list[int] = []
    for raw_line in label_path.read_text(encoding="utf-8").splitlines():
        parts = raw_line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        xc, yc, bw, bh = (float(v) for v in parts[1:5])
        x1 = (xc - bw / 2.0) * width
        y1 = (yc - bh / 2.0) * height
        x2 = (xc + bw / 2.0) * width
        y2 = (yc + bh / 2.0) * height
        boxes.append([x1, y1, x2, y2])
        classes.append(cls_id)

    if not boxes:
        return np.empty((0, 4), dtype=np.float64), np.empty(0, dtype=np.int64)
    return np.asarray(boxes, dtype=np.float64), np.asarray(classes, dtype=np.int64)


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _release_cuda_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def collect_split_predictions(
    model: Any,
    image_paths: list[Path],
    imgsz: int,
    conf_threshold: float,
    iou_threshold: float,
    device: str,
    batch_size: int = 8,
    match_gt: bool = True,
) -> tuple[list[dict[str, Any]], float]:
    """Run chunked streamed inference over image_paths and optionally match GT boxes."""
    frame_outputs: list[dict[str, Any]] = []
    t_start = time.perf_counter()
    chunk_size = 128

    with torch.inference_mode():
        for start in range(0, len(image_paths), chunk_size):
            chunk_paths = image_paths[start : start + chunk_size]
            pred_stream = model.predict(
                source=[str(p) for p in chunk_paths],
                imgsz=imgsz,
                batch=batch_size,
                conf=conf_threshold,
                iou=iou_threshold,
                device=device,
                stream=True,
                verbose=False,
            )

            for img_path, pred_res in zip(chunk_paths, pred_stream):
                boxes_obj = getattr(pred_res, "boxes", None)
                if boxes_obj is None or len(boxes_obj) == 0:
                    p_boxes = np.empty((0, 4), dtype=np.float64)
                    p_cls = np.empty(0, dtype=np.int64)
                    p_conf = np.empty(0, dtype=np.float64)
                else:
                    p_boxes = _to_numpy(boxes_obj.xyxy)
                    p_cls = _to_numpy(boxes_obj.cls).astype(np.int64)
                    p_conf = _to_numpy(boxes_obj.conf).astype(np.float64)

                if match_gt:
                    orig_shape = getattr(pred_res, "orig_shape", None)
                    if orig_shape and len(orig_shape) >= 2:
                        img_h, img_w = int(orig_shape[0]), int(orig_shape[1])
                    else:
                        with Image.open(img_path) as im:
                            img_w, img_h = im.size
                    gt_boxes, gt_classes = _load_yolo_gt_boxes(img_path, width=img_w, height=img_h)
                    matched_confs, matched_ok = match_predictions_to_gt(
                        pred_boxes=p_boxes,
                        pred_classes=p_cls,
                        pred_scores=p_conf,
                        gt_boxes=gt_boxes,
                        gt_classes=gt_classes,
                        iou_threshold=iou_threshold,
                    )
                    num_gt = int(gt_boxes.shape[0])
                else:
                    matched_confs = np.clip(p_conf.ravel(), 0.0, 1.0)
                    matched_ok = np.empty(0, dtype=np.float64)
                    num_gt = 0

                frame_outputs.append(
                    {
                        "image_path": img_path,
                        "confidences": matched_confs,
                        "classes": p_cls,
                        "is_correct": matched_ok,
                        "num_gt": num_gt,
                    }
                )
            _release_cuda_memory()

    elapsed = max(1e-6, time.perf_counter() - t_start)
    return frame_outputs, elapsed


def train_baseline_detector(
    cfg: dict[str, Any],
    dataset_yaml: Path | None = None,
    weights: str | None = None,
    epochs: int | None = None,
    batch_size: int | None = None,
    lr0: float | None = None,
    optimizer: str | None = None,
    patience: int | None = None,
    warmup_epochs: float | None = None,
    run_name: str | None = None,
    model_factory: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    """Train the baseline detector on source_train/source_val and log to MLflow."""
    ensure_output_dirs(cfg)
    seed = int(cfg["project"]["seed"])
    set_seed(seed=seed, deterministic=bool(cfg["project"].get("deterministic", True)))

    yaml_path = _resolve_dataset_yaml(cfg, dataset_yaml=dataset_yaml)
    train_cfg = cfg.get("training", {})
    hw_cfg = cfg["hardware"]
    model_cfg = cfg["model"]

    device = resolve_device(str(hw_cfg.get("device", "auto")))
    resolved_weights = weights or f"{model_cfg['detector']}.pt"
    resolved_epochs = int(epochs if epochs is not None else train_cfg.get("epochs", 20))
    resolved_batch = int(batch_size if batch_size is not None else hw_cfg["batch_size"])
    resolved_imgsz = int(model_cfg["imgsz"])
    resolved_workers = int(hw_cfg.get("num_workers", 2))
    resolved_lr0 = float(lr0 if lr0 is not None else train_cfg.get("lr0", 0.01))
    resolved_optimizer = str(optimizer or train_cfg.get("optimizer", "auto"))
    resolved_patience = int(patience if patience is not None else train_cfg.get("patience", 5))
    resolved_warmup = float(warmup_epochs if warmup_epochs is not None else train_cfg.get("warmup_epochs", 3.0))
    resolved_run_name = run_name or str(train_cfg.get("run_name", "yolov8n-source"))
    checkpoints_dir = Path(cfg["paths"]["checkpoints_dir"]).resolve()

    tracking_uri = _normalize_mlflow_uri(str(cfg["paths"]["mlflow_tracking_uri"]))
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(str(train_cfg.get("experiment_name", "roadsense-baseline")))

    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    factory = model_factory or _default_yolo_factory
    t0 = time.perf_counter()
    model = factory(resolved_weights)
    try:
        results = model.train(
            data=str(yaml_path.resolve()),
            epochs=resolved_epochs,
            imgsz=resolved_imgsz,
            batch=resolved_batch,
            device=device,
            workers=resolved_workers,
            seed=seed,
            lr0=resolved_lr0,
            optimizer=resolved_optimizer,
            patience=resolved_patience,
            warmup_epochs=resolved_warmup,
            amp=bool(hw_cfg.get("amp", True)),
            project=str(checkpoints_dir),
            name=resolved_run_name,
            exist_ok=True,
        )
        duration_sec = round(time.perf_counter() - t0, 3)

        peak_vram_gb = 0.0
        if device == "cuda" and torch.cuda.is_available():
            peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 4)

        save_dir = Path(getattr(results, "save_dir", checkpoints_dir / resolved_run_name))
        best_pt = save_dir / "weights" / "best.pt"
        last_pt = save_dir / "weights" / "last.pt"
        final_weights = best_pt if best_pt.is_file() else (last_pt if last_pt.is_file() else None)

        metrics = _extract_ultralytics_metrics(results)
        metrics["train_duration_sec"] = duration_sec
        metrics["peak_vram_gb"] = peak_vram_gb
    finally:
        del model
        _release_cuda_memory()

    runtime_info = get_runtime_info(device)

    with mlflow.start_run(run_name=resolved_run_name) as run:
        mlflow.log_params(
            {
                "environment": cfg["environment"],
                "detector": model_cfg["detector"],
                "initial_weights": resolved_weights,
                "epochs": resolved_epochs,
                "batch_size": resolved_batch,
                "imgsz": resolved_imgsz,
                "seed": seed,
                "device": device,
                "gpu_name": runtime_info["gpus"][0]["name"] if runtime_info["gpus"] else "cpu",
            }
        )
        if metrics:
            mlflow.log_metrics(metrics)
        if final_weights is not None and final_weights.is_file():
            mlflow.log_artifact(str(final_weights), artifact_path="weights")
        mlflow_run_id = run.info.run_id

    return {
        "status": "trained",
        "environment": cfg["environment"],
        "device": device,
        "gpu_name": runtime_info["gpus"][0]["name"] if runtime_info["gpus"] else "cpu",
        "dataset_yaml": str(yaml_path),
        "weights_path": str(final_weights) if final_weights is not None else resolved_weights,
        "duration_sec": duration_sec,
        "peak_vram_gb": peak_vram_gb,
        "metrics": metrics,
        "mlflow_tracking_uri": tracking_uri,
        "mlflow_run_id": mlflow_run_id,
    }


def evaluate_detector_across_domains(
    cfg: dict[str, Any],
    weights_path: str | Path,
    dataset_yaml: Path | None = None,
    splits: list[str] | tuple[str, ...] | None = None,
    conf_threshold: float | None = None,
    iou_threshold: float | None = None,
    report_name: str = "baseline_shift_eval",
    model_factory: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    """Evaluate a detector checkpoint on source_test, al_pool, and unseen_shift."""
    dirs = ensure_output_dirs(cfg)
    seed = int(cfg["project"]["seed"])
    set_seed(seed=seed, deterministic=bool(cfg["project"].get("deterministic", True)))

    yaml_path = _resolve_dataset_yaml(cfg, dataset_yaml=dataset_yaml)
    eval_cfg = cfg.get("evaluation", {})
    hw_cfg = cfg["hardware"]
    model_cfg = cfg["model"]

    device = resolve_device(str(hw_cfg.get("device", "auto")))
    resolved_conf = float(
        conf_threshold if conf_threshold is not None else eval_cfg.get("conf_threshold", 0.25)
    )
    resolved_iou = float(
        iou_threshold if iou_threshold is not None else eval_cfg.get("iou_threshold", 0.50)
    )
    ece_bins = int(eval_cfg.get("ece_bins", 10))
    target_splits = list(
        splits if splits is not None else eval_cfg.get("eval_splits", ["source_test", "al_pool", "unseen_shift"])
    )
    imgsz = int(model_cfg["imgsz"])
    batch_size = int(hw_cfg["batch_size"])
    workers = int(hw_cfg.get("num_workers", 2))

    factory = model_factory or _default_yolo_factory
    model = factory(str(weights_path))
    runtime_info = get_runtime_info(device)
    gpu_label = runtime_info["gpus"][0]["name"] if runtime_info["gpus"] else "cpu"

    split_reports: dict[str, dict[str, Any]] = {}
    try:
        with tempfile.TemporaryDirectory() as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            for split_name in target_splits:
                list_file = _resolve_split_image_list(yaml_path, split_name)
                if list_file is None:
                    split_reports[split_name] = {"status": "skipped_missing", "num_images": 0}
                    continue
                image_paths = _read_split_images(list_file)
                if not image_paths:
                    split_reports[split_name] = {"status": "skipped_empty", "num_images": 0}
                    continue

                eval_yaml = _write_split_eval_yaml(yaml_path, split_name, list_file, tmp_dir)
                val_results = model.val(
                    data=str(eval_yaml),
                    split="val",
                    imgsz=imgsz,
                    batch=batch_size,
                    conf=resolved_conf,
                    iou=resolved_iou,
                    device=device,
                    workers=workers,
                    plots=False,
                    verbose=False,
                )
                det_metrics = _extract_ultralytics_metrics(val_results)
                del val_results
                _release_cuda_memory()

                frame_outputs, pred_elapsed = collect_split_predictions(
                    model=model,
                    image_paths=image_paths,
                    imgsz=imgsz,
                    conf_threshold=resolved_conf,
                    iou_threshold=resolved_iou,
                    device=device,
                    batch_size=batch_size,
                    match_gt=True,
                )
                all_confs = [
                    item["confidences"] for item in frame_outputs if item["confidences"].size > 0
                ]
                all_correct = [
                    item["is_correct"] for item in frame_outputs if item["is_correct"].size > 0
                ]
                total_gt = sum(int(item["num_gt"]) for item in frame_outputs)

                confs_cat = np.concatenate(all_confs) if all_confs else np.empty(0, dtype=np.float64)
                correct_cat = (
                    np.concatenate(all_correct) if all_correct else np.empty(0, dtype=np.float64)
                )
                cal_result = compute_calibration_metrics(
                    confidences=confs_cat,
                    is_correct=correct_cat,
                    num_ground_truth=total_gt,
                    n_bins=ece_bins,
                )

                ms_per_frame = round((pred_elapsed / len(image_paths)) * 1000.0, 3)
                fps = round(len(image_paths) / pred_elapsed, 3)

                split_reports[split_name] = {
                    "status": "evaluated",
                    "num_images": len(image_paths),
                    "device": device,
                    "gpu_name": gpu_label,
                    "ms_per_frame": ms_per_frame,
                    "fps": fps,
                    "detection_metrics": det_metrics,
                    "calibration": cal_result.to_dict(),
                }
    finally:
        del model
        _release_cuda_memory()

    shift_summary: dict[str, dict[str, float]] = {}
    src_report = split_reports.get("source_test", {})
    if src_report.get("status") == "evaluated":
        src_map50 = src_report["detection_metrics"].get("mAP50", 0.0)
        src_ece = src_report["calibration"]["ece"]
        for shift_name in ("al_pool", "unseen_shift"):
            rep = split_reports.get(shift_name, {})
            if rep.get("status") == "evaluated":
                shift_summary[shift_name] = {
                    "delta_mAP50": round(
                        rep["detection_metrics"].get("mAP50", 0.0) - src_map50, 6
                    ),
                    "delta_ece": round(rep["calibration"]["ece"] - src_ece, 6),
                }

    report = {
        "environment": cfg["environment"],
        "weights_path": str(weights_path),
        "dataset_yaml": str(yaml_path),
        "device": device,
        "gpu_name": gpu_label,
        "conf_threshold": resolved_conf,
        "iou_threshold": resolved_iou,
        "splits": split_reports,
        "shift_degradation_vs_source_test": shift_summary,
    }

    report_path = dirs["reports_dir"] / f"{report_name}.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    tracking_uri = _normalize_mlflow_uri(str(cfg["paths"]["mlflow_tracking_uri"]))
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(str(cfg.get("training", {}).get("experiment_name", "roadsense-baseline")))

    with mlflow.start_run(run_name=f"eval-{report_name}") as run:
        mlflow.log_params(
            {
                "environment": cfg["environment"],
                "weights_path": str(weights_path),
                "device": device,
                "gpu_name": gpu_label,
                "conf_threshold": resolved_conf,
                "iou_threshold": resolved_iou,
            }
        )
        flat_metrics: dict[str, float] = {}
        for split_name, rep in split_reports.items():
            if rep.get("status") != "evaluated":
                continue
            for k, v in rep["detection_metrics"].items():
                flat_metrics[f"{split_name}_{k}"] = float(v)
            cal = rep["calibration"]
            flat_metrics[f"{split_name}_ece"] = float(cal["ece"])
            flat_metrics[f"{split_name}_brier"] = float(cal["brier_score"])
            flat_metrics[f"{split_name}_avg_conf"] = float(cal["avg_confidence"])
            flat_metrics[f"{split_name}_ms_per_frame"] = float(rep["ms_per_frame"])
        if flat_metrics:
            mlflow.log_metrics(flat_metrics)
        mlflow.log_artifact(str(report_path), artifact_path="reports")
        report["mlflow_run_id"] = run.info.run_id
        report["report_path"] = str(report_path)

    return report


def fit_temperature_calibration(
    cfg: dict[str, Any],
    weights_path: str | Path,
    dataset_yaml: Path | None = None,
    split_name: str = "source_val",
    conf_threshold: float | None = None,
    iou_threshold: float | None = None,
    output_path: Path | None = None,
    model_factory: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    """Fit post-hoc TemperatureScaler on split_name predictions and persist JSON."""
    dirs = ensure_output_dirs(cfg)
    set_seed(
        seed=int(cfg["project"]["seed"]),
        deterministic=bool(cfg["project"].get("deterministic", True)),
    )

    yaml_path = _resolve_dataset_yaml(cfg, dataset_yaml=dataset_yaml)
    list_file = _resolve_split_image_list(yaml_path, split_name)
    if list_file is None:
        raise FileNotFoundError(f"Split {split_name!r} list not found in {yaml_path}.")
    image_paths = _read_split_images(list_file)
    if not image_paths:
        raise ValueError(f"Split {split_name!r} contains 0 images.")

    eval_cfg = cfg.get("evaluation", {})
    hw_cfg = cfg["hardware"]
    device = resolve_device(str(hw_cfg.get("device", "auto")))
    conf = float(conf_threshold if conf_threshold is not None else eval_cfg.get("conf_threshold", 0.25))
    iou = float(iou_threshold if iou_threshold is not None else eval_cfg.get("iou_threshold", 0.50))
    ece_bins = int(eval_cfg.get("ece_bins", 10))
    imgsz = int(cfg["model"]["imgsz"])

    factory = model_factory or _default_yolo_factory
    model = factory(str(weights_path))
    try:
        frame_outputs, _ = collect_split_predictions(
            model=model,
            image_paths=image_paths,
            imgsz=imgsz,
            conf_threshold=conf,
            iou_threshold=iou,
            device=device,
            batch_size=int(hw_cfg["batch_size"]),
            match_gt=True,
        )
    finally:
        del model
        _release_cuda_memory()

    all_confs = [item["confidences"] for item in frame_outputs if item["confidences"].size > 0]
    all_correct = [item["is_correct"] for item in frame_outputs if item["is_correct"].size > 0]
    confs_cat = np.concatenate(all_confs) if all_confs else np.empty(0, dtype=np.float64)
    correct_cat = np.concatenate(all_correct) if all_correct else np.empty(0, dtype=np.float64)
    total_gt = sum(int(item["num_gt"]) for item in frame_outputs)

    scaler = TemperatureScaler().fit(
        confidences=confs_cat,
        is_correct=correct_cat,
        num_ground_truth=total_gt,
        n_bins=ece_bins,
    )
    save_target = Path(output_path) if output_path is not None else (dirs["reports_dir"] / "temperature_scaler.json")
    scaler.save(save_target)

    result = scaler.to_dict()
    result["split_name"] = split_name
    result["num_images"] = len(image_paths)
    result["scaler_path"] = str(save_target)
    return result
