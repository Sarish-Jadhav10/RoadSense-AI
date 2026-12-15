"""End-to-end pipelines for shift/drift diagnostics and active learning selection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from roadsense.active_learning.selector import (
    AL_STRATEGIES,
    SequenceCandidate,
    select_al_sequences,
    write_al_selection_artifacts,
)
from roadsense.diagnostics.drift import (
    IMAGE_FEATURE_COLUMNS,
    FeatureDistanceOOD,
    extract_image_feature_table,
    run_evidently_drift_report,
)
from roadsense.evaluation.temperature import (
    TemperatureScaler,
    compute_informative_frame_uncertainty,
)
from roadsense.models.detector import (
    _default_yolo_factory,
    _release_cuda_memory,
    collect_split_predictions,
)
from roadsense.reproducibility import set_seed
from roadsense.runtime import ensure_output_dirs, resolve_device


def _load_manifest_and_raw_dir(
    cfg: dict[str, Any],
    manifest_path: Path | None = None,
    raw_dir: Path | None = None,
) -> tuple[pd.DataFrame, Path]:
    resolved_manifest = (
        Path(manifest_path)
        if manifest_path is not None
        else Path(cfg["paths"]["splits_dir"]) / "manifest.csv"
    )
    if not resolved_manifest.is_file():
        raise FileNotFoundError(
            f"Split manifest not found at {resolved_manifest}. "
            "Run 'roadsense prepare-splits' first."
        )
    resolved_raw = Path(raw_dir) if raw_dir is not None else Path(cfg["paths"]["raw_dir"])
    return pd.read_csv(resolved_manifest), resolved_raw


def _fit_source_ood_model(
    manifest_df: pd.DataFrame,
    raw_dir: Path,
    ref_splits: tuple[str, ...] = ("source_train", "source_val", "source_test"),
) -> tuple[FeatureDistanceOOD, pd.DataFrame]:
    ref_df = pd.DataFrame()
    for split_name in ref_splits:
        subset = manifest_df[manifest_df["split"] == split_name]
        if not subset.empty:
            ref_df = subset
            break
    if ref_df.empty:
        raise ValueError(f"None of reference splits {ref_splits} contain rows in manifest.")

    ref_paths = [raw_dir / rel for rel in ref_df["image_rel_path"]]
    ref_features = extract_image_feature_table(ref_paths)
    ood_model = FeatureDistanceOOD().fit(ref_features[list(IMAGE_FEATURE_COLUMNS)].to_numpy())
    return ood_model, ref_features


def run_drift_diagnostics(
    cfg: dict[str, Any],
    manifest_path: Path | None = None,
    raw_dir: Path | None = None,
    reference_split: str = "source_test",
    target_splits: list[str] | tuple[str, ...] = ("al_pool", "unseen_shift"),
    save_html: bool = False,
) -> dict[str, Any]:
    """Compute FeatureDistanceOOD scores and Evidently drift reports across shifted splits."""
    dirs = ensure_output_dirs(cfg)
    manifest_df, resolved_raw = _load_manifest_and_raw_dir(
        cfg, manifest_path=manifest_path, raw_dir=raw_dir
    )

    ood_model, train_features = _fit_source_ood_model(manifest_df, resolved_raw)
    ref_subset = manifest_df[manifest_df["split"] == reference_split]
    if ref_subset.empty:
        ref_features = train_features
    else:
        ref_features = extract_image_feature_table(
            [resolved_raw / rel for rel in ref_subset["image_rel_path"]]
        )

    results: dict[str, Any] = {
        "reference_split": reference_split if not ref_subset.empty else "source_train",
        "ood_threshold": round(ood_model.threshold_, 6),
        "targets": {},
    }

    for split_name in target_splits:
        subset = manifest_df[manifest_df["split"] == split_name]
        if subset.empty:
            results["targets"][split_name] = {"status": "skipped_empty"}
            continue
        cur_features = extract_image_feature_table(
            [resolved_raw / rel for rel in subset["image_rel_path"]]
        )
        feat_mat = cur_features[list(IMAGE_FEATURE_COLUMNS)].to_numpy()
        ood_scores = ood_model.score(feat_mat)
        ood_flags = ood_model.predict_is_ood(feat_mat)

        evidently_summary = run_evidently_drift_report(
            reference_df=ref_features,
            current_df=cur_features,
            output_dir=dirs["reports_dir"],
            report_name=f"evidently_{split_name}",
            save_html=save_html,
        )
        results["targets"][split_name] = {
            "status": "evaluated",
            "num_frames": int(len(subset)),
            "mean_ood_score": round(float(ood_scores.mean()), 6),
            "ood_flagged_rate": round(float(ood_flags.mean()), 6),
            "evidently_drift": evidently_summary,
        }

    summary_path = dirs["reports_dir"] / "drift_diagnostics_summary.json"
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    results["summary_path"] = str(summary_path)
    return results


def run_al_selection_pipeline(
    cfg: dict[str, Any],
    weights_path: str | Path,
    strategy: str = "reliability_guided",
    budget_frames: int | None = None,
    manifest_path: Path | None = None,
    raw_dir: Path | None = None,
    temperature_path: Path | None = None,
    output_dir: Path | None = None,
    model_factory: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    """Score al_pool sequences and run one or all 4 active-learning ablation strategies."""
    dirs = ensure_output_dirs(cfg)
    seed = int(cfg["project"]["seed"])
    set_seed(seed=seed, deterministic=bool(cfg["project"].get("deterministic", True)))

    manifest_df, resolved_raw = _load_manifest_and_raw_dir(
        cfg, manifest_path=manifest_path, raw_dir=raw_dir
    )
    al_df = manifest_df[manifest_df["split"] == "al_pool"].sort_values(
        ["sequence_id", "image_rel_path"]
    )
    if al_df.empty:
        raise ValueError("Manifest contains 0 rows in split 'al_pool'.")

    ood_model, _ = _fit_source_ood_model(manifest_df, resolved_raw)
    al_paths = [resolved_raw / rel for rel in al_df["image_rel_path"]]
    al_features = extract_image_feature_table(al_paths)
    feat_matrix = al_features[list(IMAGE_FEATURE_COLUMNS)].to_numpy()
    frame_ood_scores = ood_model.score(feat_matrix)

    scaler = TemperatureScaler(temperature=1.0)
    if temperature_path is not None:
        scaler = TemperatureScaler.load(Path(temperature_path))
    else:
        default_scaler_path = dirs["reports_dir"] / "temperature_scaler.json"
        if default_scaler_path.is_file():
            scaler = TemperatureScaler.load(default_scaler_path)

    eval_cfg = cfg.get("evaluation", {})
    al_cfg = cfg.get("active_learning", {})
    hw_cfg = cfg["hardware"]
    device = resolve_device(str(hw_cfg.get("device", "auto")))
    factory = model_factory or _default_yolo_factory
    model = factory(str(weights_path))
    try:
        frame_preds, _ = collect_split_predictions(
            model=model,
            image_paths=al_paths,
            imgsz=int(cfg["model"]["imgsz"]),
            conf_threshold=float(eval_cfg.get("conf_threshold", 0.25)),
            iou_threshold=float(eval_cfg.get("iou_threshold", 0.50)),
            device=device,
            batch_size=int(hw_cfg["batch_size"]),
            match_gt=False,
        )
    finally:
        del model
        _release_cuda_memory()

    empty_unc = float(al_cfg.get("empty_frame_uncertainty", 0.15))
    richness_ref = int(al_cfg.get("richness_ref_boxes", 8))
    frame_uncertainties: list[float] = []
    det_features_rows: list[list[float]] = []

    for pred in frame_preds:
        cal_confs = scaler.transform(pred["confidences"])
        frame_uncertainties.append(
            compute_informative_frame_uncertainty(
                cal_confs,
                empty_frame_score=empty_unc,
                richness_ref_boxes=richness_ref,
            )
        )
        n_dets = float(cal_confs.size)
        if cal_confs.size > 0:
            mean_c = float(cal_confs.mean())
            std_c = float(cal_confs.std())
        else:
            mean_c = 0.0
            std_c = 0.0

        cls_arr = np.asarray(pred.get("classes", []), dtype=np.int64).ravel()
        if cls_arr.size > 1:
            _, counts = np.unique(cls_arr, return_counts=True)
            probs = counts.astype(np.float64) / float(cls_arr.size)
            cls_ent = float(-np.sum(probs * np.log2(probs)))
        else:
            cls_ent = 0.0

        det_features_rows.append([float(np.log1p(n_dets)), mean_c, std_c, cls_ent])

    det_feat_matrix = np.asarray(det_features_rows, dtype=np.float64)
    combined_embeddings = np.hstack([feat_matrix, det_feat_matrix])

    enriched = al_df.reset_index(drop=True).copy()
    enriched["frame_uncertainty"] = frame_uncertainties
    enriched["frame_ood_score"] = frame_ood_scores

    candidates: list[SequenceCandidate] = []
    for seq_id, group in enriched.groupby("sequence_id", sort=True):
        idx = group.index.to_numpy()
        candidates.append(
            SequenceCandidate(
                sequence_id=str(seq_id),
                image_rel_paths=tuple(group["image_rel_path"].astype(str).tolist()),
                uncertainty=float(group["frame_uncertainty"].mean()),
                ood_score=float(group["frame_ood_score"].mean()),
                embedding=combined_embeddings[idx].mean(axis=0),
            )
        )

    resolved_budget = int(
        budget_frames if budget_frames is not None else al_cfg.get("budget_frames", 200)
    )
    weights_tuple = (
        float(al_cfg.get("uncertainty_weight", 0.45)),
        float(al_cfg.get("diversity_weight", 0.35)),
        float(al_cfg.get("ood_weight", 0.20)),
    )
    out_dir = Path(output_dir) if output_dir is not None else (dirs["reports_dir"] / "active_learning")

    strategies_to_run = list(AL_STRATEGIES) if strategy == "all" else [strategy]
    ablation_results: dict[str, Any] = {}
    for strat in strategies_to_run:
        res = select_al_sequences(
            candidates=candidates,
            strategy=strat,
            budget_frames=resolved_budget,
            seed=seed,
            weights=weights_tuple,
        )
        artifact_paths = write_al_selection_artifacts(res, output_dir=out_dir)
        ablation_results[strat] = {
            **res,
            "artifacts": {k: str(v) for k, v in artifact_paths.items()},
        }

    return {
        "environment": cfg["environment"],
        "temperature_used": scaler.temperature,
        "al_pool_sequences": len(candidates),
        "al_pool_frames": int(len(enriched)),
        "budget_frames": resolved_budget,
        "results": ablation_results,
    }
