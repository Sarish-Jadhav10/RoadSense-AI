"""CLI entrypoints for RoadSense AI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from roadsense.config import load_config
from roadsense.data import (
    assign_domains_and_splits,
    build_manifest,
    export_yolo_dataset,
    parse_bdd100k_labels,
    write_split_artifacts,
)
from roadsense.models import evaluate_detector_across_domains, train_baseline_detector
from roadsense.reproducibility import set_seed
from roadsense.runtime import get_runtime_info


def build_parser() -> argparse.ArgumentParser:
    """Create the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(prog="roadsense", description="RoadSense AI CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    info_parser = subparsers.add_parser("info", help="Print resolved config and runtime info")
    info_parser.add_argument(
        "--env",
        choices=("local", "colab"),
        default=None,
        help="Override environment profile (defaults to auto-detection)",
    )

    splits_parser = subparsers.add_parser(
        "prepare-splits",
        help="Build auditable manifest and leakage-free sequence splits",
    )
    splits_parser.add_argument(
        "--env",
        choices=("local", "colab"),
        default=None,
        help="Override environment profile (defaults to auto-detection)",
    )
    splits_parser.add_argument(
        "--raw-dir",
        type=Path,
        default=None,
        help="Override raw dataset directory from config",
    )
    splits_parser.add_argument(
        "--splits-dir",
        type=Path,
        default=None,
        help="Override output directory for split manifests",
    )
    splits_parser.add_argument(
        "--export-yolo",
        action="store_true",
        help="Also materialize non-destructive YOLO dataset under processed_dir",
    )
    splits_parser.add_argument(
        "--processed-dir",
        type=Path,
        default=None,
        help="Override processed YOLO output directory from config",
    )

    train_parser = subparsers.add_parser(
        "train-baseline",
        help="Train Day-0 YOLOv8n baseline on source_train/source_val and log to MLflow",
    )
    train_parser.add_argument(
        "--env",
        choices=("local", "colab"),
        default=None,
        help="Override environment profile (defaults to auto-detection)",
    )
    train_parser.add_argument("--dataset-yaml", type=Path, default=None)
    train_parser.add_argument("--weights", type=str, default=None)
    train_parser.add_argument("--epochs", type=int, default=None)
    train_parser.add_argument("--batch-size", type=int, default=None)
    train_parser.add_argument("--run-name", type=str, default=None)

    eval_parser = subparsers.add_parser(
        "eval-baseline",
        help="Evaluate detector mAP and confidence calibration across domain splits",
    )
    eval_parser.add_argument(
        "--weights",
        type=Path,
        required=True,
        help="Path to model checkpoint (.pt)",
    )
    eval_parser.add_argument(
        "--env",
        choices=("local", "colab"),
        default=None,
        help="Override environment profile (defaults to auto-detection)",
    )
    eval_parser.add_argument("--dataset-yaml", type=Path, default=None)
    eval_parser.add_argument("--splits", nargs="+", default=None)
    eval_parser.add_argument("--conf", type=float, default=None)
    eval_parser.add_argument("--iou", type=float, default=None)
    eval_parser.add_argument("--report-name", type=str, default="baseline_shift_eval")
    return parser


def _run_info(env: str | None) -> int:
    cfg = load_config(env=env)
    set_seed(
        seed=cfg["project"]["seed"],
        deterministic=cfg["project"].get("deterministic", True),
    )
    payload = {
        "project": cfg["project"],
        "environment": cfg["environment"],
        "paths": cfg["paths"],
        "hardware": cfg["hardware"],
        "runtime": get_runtime_info(cfg["hardware"]["device"]),
    }
    print(json.dumps(payload, indent=2))
    return 0


def _run_prepare_splits(args: argparse.Namespace) -> int:
    cfg = load_config(env=args.env)
    seed = cfg["project"]["seed"]
    set_seed(seed=seed, deterministic=cfg["project"].get("deterministic", True))

    raw_dir = Path(args.raw_dir) if args.raw_dir is not None else Path(cfg["paths"]["raw_dir"])
    splits_dir = (
        Path(args.splits_dir) if args.splits_dir is not None else Path(cfg["paths"]["splits_dir"])
    )
    processed_dir = (
        Path(args.processed_dir)
        if args.processed_dir is not None
        else Path(cfg["paths"]["processed_dir"])
    )

    classes = cfg["data"]["classes"]
    records, parse_stats = parse_bdd100k_labels(raw_dir=raw_dir, classes=classes)
    manifest_df = build_manifest(records)
    split_df = assign_domains_and_splits(manifest_df, data_cfg=cfg["data"], seed=seed)
    summary = write_split_artifacts(split_df, splits_dir=splits_dir, parse_stats=parse_stats)

    if args.export_yolo:
        yolo_yaml = export_yolo_dataset(
            records=records,
            split_df=split_df,
            raw_dir=raw_dir,
            output_dir=processed_dir / "yolo",
            classes=classes,
        )
        summary["yolo_dataset_yaml"] = str(yolo_yaml)

    print(json.dumps(summary, indent=2))
    return 0


def _run_train_baseline(args: argparse.Namespace) -> int:
    cfg = load_config(env=args.env)
    summary = train_baseline_detector(
        cfg=cfg,
        dataset_yaml=args.dataset_yaml,
        weights=args.weights,
        epochs=args.epochs,
        batch_size=args.batch_size,
        run_name=args.run_name,
    )
    print(json.dumps(summary, indent=2))
    return 0


def _run_eval_baseline(args: argparse.Namespace) -> int:
    cfg = load_config(env=args.env)
    report = evaluate_detector_across_domains(
        cfg=cfg,
        weights_path=args.weights,
        dataset_yaml=args.dataset_yaml,
        splits=args.splits,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
        report_name=args.report_name,
    )
    print(json.dumps(report, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the RoadSense CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "info":
        return _run_info(args.env)
    if args.command == "prepare-splits":
        return _run_prepare_splits(args)
    if args.command == "train-baseline":
        return _run_train_baseline(args)
    if args.command == "eval-baseline":
        return _run_eval_baseline(args)

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
