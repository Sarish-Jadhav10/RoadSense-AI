"""End-to-end Active Learning retraining and multi-seed ablation runner."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Callable

import mlflow
import pandas as pd
import yaml

from roadsense.active_learning.pipeline import (
    run_al_selection_pipeline,
    run_drift_diagnostics,
)
from roadsense.active_learning.selector import AL_STRATEGIES
from roadsense.data.yolo import _safe_yolo_rel_path
from roadsense.models.detector import (
    _normalize_mlflow_uri,
    _resolve_dataset_yaml,
    _resolve_split_image_list,
    evaluate_detector_across_domains,
    fit_temperature_calibration,
    train_baseline_detector,
)
from roadsense.runtime import ensure_output_dirs


def _build_combined_yolo_yaml(
    base_yaml_path: Path,
    selected_rel_paths: list[str],
    out_dir: Path,
) -> Path:
    """Create a YOLO dataset.yaml combining source_train + selected AL frames."""
    out_dir.mkdir(parents=True, exist_ok=True)
    base_cfg = yaml.safe_load(base_yaml_path.read_text(encoding="utf-8")) or {}
    base_root = Path(base_cfg.get("path", base_yaml_path.parent))

    src_train_list = _resolve_split_image_list(base_yaml_path, "source_train")
    if src_train_list is None:
        raise FileNotFoundError(f"source_train list not found via {base_yaml_path}")

    existing_lines = [
        line.strip()
        for line in src_train_list.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    seen = set(existing_lines)
    combined_lines = list(existing_lines)

    images_root = base_root / "images"
    for rel_str in selected_rel_paths:
        yolo_rel = _safe_yolo_rel_path(Path(rel_str))
        candidate = (images_root / yolo_rel).resolve().as_posix()
        if candidate not in seen:
            seen.add(candidate)
            combined_lines.append(candidate)

    combined_train_txt = out_dir / "combined_train.txt"
    combined_train_txt.write_text(
        "\n".join(combined_lines) + ("\n" if combined_lines else ""),
        encoding="utf-8",
    )

    combined_yaml: dict[str, Any] = {
        "path": str(base_root.resolve().as_posix()),
        "names": base_cfg["names"],
        "train": str(combined_train_txt.resolve().as_posix()),
    }
    for key in ("val", "test", "source_val", "source_test", "al_pool", "unseen_shift"):
        if key in base_cfg and base_cfg[key]:
            entry = Path(str(base_cfg[key]))
            resolved = entry if entry.is_absolute() else (base_root / entry)
            combined_yaml[key] = str(resolved.resolve().as_posix())

    yaml_out = out_dir / "dataset.yaml"
    yaml_out.write_text(yaml.safe_dump(combined_yaml, sort_keys=False), encoding="utf-8")
    return yaml_out


def _extract_split_metrics(eval_report: dict[str, Any], split_name: str) -> dict[str, float]:
    rep = eval_report.get("splits", {}).get(split_name, {})
    if rep.get("status") != "evaluated":
        return {"mAP50": 0.0, "mAP50_95": 0.0, "ece": 0.0, "brier": 0.0}
    det = rep.get("detection_metrics", {})
    cal = rep.get("calibration", {})
    return {
        "mAP50": float(det.get("mAP50", 0.0)),
        "mAP50_95": float(det.get("mAP50_95", 0.0)),
        "ece": float(cal.get("ece", 0.0)),
        "brier": float(cal.get("brier_score", 0.0)),
    }


def run_al_experiment(
    cfg: dict[str, Any],
    dataset_yaml: Path | None = None,
    weights: str | None = None,
    baseline_epochs: int | None = None,
    retrain_epochs: int | None = None,
    budget_frames: int | None = None,
    seeds: list[int] | tuple[int, ...] | None = None,
    strategies: list[str] | tuple[str, ...] = AL_STRATEGIES,
    warm_start: bool | None = None,
    retrain_lr0: float | None = None,
    model_factory: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    """Run the full thesis loop across seeds and strategies:

    baseline -> shift eval -> calibration -> drift -> AL selection -> retrain -> unseen_shift eval.
    """
    dirs = ensure_output_dirs(cfg)
    yaml_path = _resolve_dataset_yaml(cfg, dataset_yaml=dataset_yaml)
    al_cfg = cfg.get("active_learning", {})
    seed_list = [int(s) for s in (seeds if seeds else [cfg["project"]["seed"]])]
    resolved_budget = int(
        budget_frames
        if budget_frames is not None
        else al_cfg.get("budget_frames", 250)
    )
    resolved_base_epochs = int(
        baseline_epochs
        if baseline_epochs is not None
        else cfg.get("training", {}).get("epochs", 20)
    )
    resolved_retrain_epochs = int(
        retrain_epochs if retrain_epochs is not None else resolved_base_epochs
    )
    use_warm_start = bool(
        al_cfg.get("warm_start", True) if warm_start is None else warm_start
    )
    resolved_retrain_lr0 = (
        float(retrain_lr0 if retrain_lr0 is not None else al_cfg.get("retrain_lr0", 0.0005))
        if use_warm_start
        else None
    )
    resolved_retrain_optimizer = (
        str(al_cfg.get("retrain_optimizer", "AdamW")) if use_warm_start else None
    )
    resolved_retrain_patience = (
        int(al_cfg.get("retrain_patience", 0)) if use_warm_start else None
    )
    resolved_retrain_warmup = 1.0 if use_warm_start else None
    init_weights = weights or f"{cfg['model']['detector']}.pt"

    drift_report = run_drift_diagnostics(cfg=cfg)

    rows: list[dict[str, Any]] = []
    for seed in seed_list:
        seed_cfg = copy.deepcopy(cfg)
        seed_cfg["project"]["seed"] = seed

        base_train = train_baseline_detector(
            cfg=seed_cfg,
            dataset_yaml=yaml_path,
            weights=init_weights,
            epochs=resolved_base_epochs,
            run_name=f"baseline-seed{seed}",
            model_factory=model_factory,
        )
        base_weights = base_train["weights_path"]

        base_eval = evaluate_detector_across_domains(
            cfg=seed_cfg,
            weights_path=base_weights,
            dataset_yaml=yaml_path,
            report_name=f"baseline_eval_seed{seed}",
            model_factory=model_factory,
        )
        base_src = _extract_split_metrics(base_eval, "source_test")
        base_unseen = _extract_split_metrics(base_eval, "unseen_shift")
        rows.append(
            {
                "seed": seed,
                "strategy": "baseline_no_al",
                "selected_frames": 0,
                "selected_sequences": 0,
                "source_test_mAP50": base_src["mAP50"],
                "unseen_shift_mAP50": base_unseen["mAP50"],
                "unseen_shift_mAP50_95": base_unseen["mAP50_95"],
                "unseen_shift_ece": base_unseen["ece"],
                "delta_unseen_mAP50_vs_baseline": 0.0,
                "delta_unseen_ece_vs_baseline": 0.0,
            }
        )

        cal_res = fit_temperature_calibration(
            cfg=seed_cfg,
            weights_path=base_weights,
            dataset_yaml=yaml_path,
            output_path=dirs["reports_dir"] / f"temperature_scaler_seed{seed}.json",
            model_factory=model_factory,
        )
        al_sel = run_al_selection_pipeline(
            cfg=seed_cfg,
            weights_path=base_weights,
            strategy="all",
            budget_frames=resolved_budget,
            temperature_path=Path(cal_res["scaler_path"]),
            output_dir=dirs["reports_dir"] / "active_learning" / f"seed_{seed}",
            model_factory=model_factory,
        )

        for strat in strategies:
            strat_res = al_sel["results"][strat]
            combined_dir = (
                Path(seed_cfg["paths"]["processed_dir"])
                / "yolo_al"
                / f"{strat}_seed{seed}"
            )
            combined_yaml = _build_combined_yolo_yaml(
                base_yaml_path=yaml_path,
                selected_rel_paths=strat_res["selected_image_rel_paths"],
                out_dir=combined_dir,
            )
            retrain = train_baseline_detector(
                cfg=seed_cfg,
                dataset_yaml=combined_yaml,
                weights=str(base_weights) if use_warm_start else init_weights,
                epochs=resolved_retrain_epochs,
                lr0=resolved_retrain_lr0,
                optimizer=resolved_retrain_optimizer,
                patience=resolved_retrain_patience,
                warmup_epochs=resolved_retrain_warmup,
                run_name=f"al-{strat}-seed{seed}",
                model_factory=model_factory,
            )
            retrain_eval = evaluate_detector_across_domains(
                cfg=seed_cfg,
                weights_path=retrain["weights_path"],
                dataset_yaml=combined_yaml,
                splits=("source_test", "unseen_shift"),
                report_name=f"al_eval_{strat}_seed{seed}",
                model_factory=model_factory,
            )
            src_m = _extract_split_metrics(retrain_eval, "source_test")
            unseen_m = _extract_split_metrics(retrain_eval, "unseen_shift")
            rows.append(
                {
                    "seed": seed,
                    "strategy": strat,
                    "selected_frames": int(strat_res["selected_frames"]),
                    "selected_sequences": int(strat_res["selected_sequences_count"]),
                    "source_test_mAP50": src_m["mAP50"],
                    "unseen_shift_mAP50": unseen_m["mAP50"],
                    "unseen_shift_mAP50_95": unseen_m["mAP50_95"],
                    "unseen_shift_ece": unseen_m["ece"],
                    "delta_unseen_mAP50_vs_baseline": round(
                        unseen_m["mAP50"] - base_unseen["mAP50"], 6
                    ),
                    "delta_unseen_ece_vs_baseline": round(
                        unseen_m["ece"] - base_unseen["ece"], 6
                    ),
                }
            )

    comp_df = pd.DataFrame(rows)
    csv_path = dirs["reports_dir"] / "ablation_comparison.csv"
    comp_df.to_csv(csv_path, index=False)

    agg_summary: dict[str, dict[str, float]] = {}
    for strat_name, group in comp_df.groupby("strategy", sort=False):
        agg_summary[str(strat_name)] = {
            "mean_unseen_mAP50": round(float(group["unseen_shift_mAP50"].mean()), 6),
            "std_unseen_mAP50": round(float(group["unseen_shift_mAP50"].std(ddof=0)), 6),
            "mean_unseen_ece": round(float(group["unseen_shift_ece"].mean()), 6),
            "mean_delta_mAP50_vs_baseline": round(
                float(group["delta_unseen_mAP50_vs_baseline"].mean()), 6
            ),
            "mean_source_test_mAP50": round(float(group["source_test_mAP50"].mean()), 6),
        }

    random_map50 = agg_summary.get("random", {}).get("mean_unseen_mAP50")
    if random_map50 is not None:
        for strat_name, stats in agg_summary.items():
            stats["delta_unseen_mAP50_vs_random"] = round(
                stats["mean_unseen_mAP50"] - random_map50, 6
            )

    summary = {
        "environment": cfg["environment"],
        "seeds": seed_list,
        "budget_frames": resolved_budget,
        "warm_start": use_warm_start,
        "retrain_lr0": resolved_retrain_lr0,
        "drift_summary_path": drift_report.get("summary_path"),
        "comparison_csv": str(csv_path),
        "aggregated_by_strategy": agg_summary,
        "runs": rows,
    }
    json_path = dirs["reports_dir"] / "ablation_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    summary["comparison_json"] = str(json_path)

    tracking_uri = _normalize_mlflow_uri(str(cfg["paths"]["mlflow_tracking_uri"]))
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(str(cfg.get("training", {}).get("experiment_name", "roadsense-baseline")))
    with mlflow.start_run(run_name="al-ablation-summary"):
        mlflow.log_params(
            {
                "seeds": str(seed_list),
                "budget_frames": resolved_budget,
                "warm_start": use_warm_start,
            }
        )
        for strat_name, stats in agg_summary.items():
            mlflow.log_metric(f"{strat_name}_unseen_mAP50", stats["mean_unseen_mAP50"])
            mlflow.log_metric(f"{strat_name}_unseen_ece", stats["mean_unseen_ece"])
        mlflow.log_artifact(str(csv_path), artifact_path="reports")
        mlflow.log_artifact(str(json_path), artifact_path="reports")

    return summary
