"""Deterministic, leakage-free sequence splitting for RoadSense AI."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import pandas as pd

SOURCE_SPLITS = ("source_train", "source_val", "source_test")
ALL_SPLITS = ("source_train", "source_val", "source_test", "al_pool", "unseen_shift")
DOMAIN_PRECEDENCE = {
    "unseen_shift": 3,
    "al_pool": 2,
    "source": 1,
    "excluded": 0,
}


def _norm_set(values: list[str] | tuple[str, ...] | None) -> set[str]:
    if not values:
        return set()
    return {str(item).strip().lower() for item in values if str(item).strip()}


def classify_frame_domain(weather: str, timeofday: str, data_cfg: dict[str, Any]) -> str:
    """Assign a frame to 'unseen_shift', 'al_pool', 'source', or 'excluded'.

    Precedence protects held-out evaluation integrity:
      unseen_shift > al_pool > source > excluded
    """
    w = str(weather).strip().lower()
    t = str(timeofday).strip().lower()

    unseen = data_cfg.get("unseen_shift_conditions", {})
    if w in _norm_set(unseen.get("weather")) or t in _norm_set(unseen.get("timeofday")):
        return "unseen_shift"

    al_pool = data_cfg.get("al_pool_conditions", {})
    if w in _norm_set(al_pool.get("weather")) or t in _norm_set(al_pool.get("timeofday")):
        return "al_pool"

    source = data_cfg.get("source_conditions", {})
    src_weather = _norm_set(source.get("weather"))
    src_time = _norm_set(source.get("timeofday"))
    weather_ok = not src_weather or w in src_weather
    time_ok = not src_time or t in src_time
    if weather_ok and time_ok:
        return "source"

    return "excluded"


def _compute_split_counts(n_sequences: int, ratios: dict[str, float]) -> tuple[int, int, int]:
    train_r = float(ratios.get("train", 0.70))
    val_r = float(ratios.get("val", 0.15))
    test_r = float(ratios.get("test", 0.15))
    total = train_r + val_r + test_r
    if total <= 0 or abs(total - 1.0) > 1e-6:
        raise ValueError(f"split_ratios must sum to 1.0, got {ratios!r}")
    if train_r <= 0 or val_r < 0 or test_r < 0:
        raise ValueError(f"Invalid split_ratios values: {ratios!r}")

    if n_sequences == 0:
        return (0, 0, 0)
    if n_sequences == 1:
        return (1, 0, 0)
    if n_sequences == 2:
        return (1, 1, 0) if val_r >= test_r else (1, 0, 1)

    n_val = max(1, round(n_sequences * val_r)) if val_r > 0 else 0
    n_test = max(1, round(n_sequences * test_r)) if test_r > 0 else 0
    while n_val + n_test >= n_sequences:
        if n_test >= n_val and n_test > 0:
            n_test -= 1
        elif n_val > 0:
            n_val -= 1
    n_train = n_sequences - n_val - n_test
    return (n_train, n_val, n_test)


def assign_domains_and_splits(
    manifest_df: pd.DataFrame,
    data_cfg: dict[str, Any],
    seed: int = 42,
) -> pd.DataFrame:
    """Assign sequence-consistent domains and deterministic splits to a manifest."""
    if data_cfg.get("split_by") != "sequence":
        raise ValueError("data.split_by must be 'sequence' to prevent frame leakage.")

    df = manifest_df.copy()
    if df.empty:
        df["frame_domain"] = pd.Series(dtype="object")
        df["domain"] = pd.Series(dtype="object")
        df["split"] = pd.Series(dtype="object")
        return df

    df["frame_domain"] = [
        classify_frame_domain(w, t, data_cfg)
        for w, t in zip(df["weather"], df["timeofday"])
    ]

    # Promote each sequence to its strictest domain so a single clip never spans domains.
    seq_domains: dict[str, str] = {}
    for seq_id, group in df.groupby("sequence_id", sort=True):
        best_domain = max(
            group["frame_domain"],
            key=lambda dom: DOMAIN_PRECEDENCE[dom],
        )
        seq_domains[str(seq_id)] = best_domain

    df["domain"] = df["sequence_id"].astype(str).map(seq_domains)

    source_sequences = sorted(
        seq_id for seq_id, dom in seq_domains.items() if dom == "source"
    )
    rng = random.Random(seed)
    shuffled_source = list(source_sequences)
    rng.shuffle(shuffled_source)

    ratios = data_cfg.get("split_ratios", {"train": 0.70, "val": 0.15, "test": 0.15})
    n_train, n_val, _ = _compute_split_counts(len(shuffled_source), ratios)

    seq_to_split: dict[str, str] = {}
    for seq_id in shuffled_source[:n_train]:
        seq_to_split[seq_id] = "source_train"
    for seq_id in shuffled_source[n_train : n_train + n_val]:
        seq_to_split[seq_id] = "source_val"
    for seq_id in shuffled_source[n_train + n_val :]:
        seq_to_split[seq_id] = "source_test"

    for seq_id, dom in seq_domains.items():
        if dom == "al_pool":
            seq_to_split[seq_id] = "al_pool"
        elif dom == "unseen_shift":
            seq_to_split[seq_id] = "unseen_shift"
        elif dom == "excluded":
            seq_to_split[seq_id] = "excluded"

    df["split"] = df["sequence_id"].astype(str).map(seq_to_split)
    verify_no_sequence_leakage(df)
    return df


def verify_no_sequence_leakage(split_df: pd.DataFrame) -> None:
    """Raise AssertionError if any sequence_id appears in more than one split."""
    if split_df.empty:
        return
    seq_split_counts = split_df.groupby("sequence_id")["split"].nunique()
    leaking = seq_split_counts[seq_split_counts > 1]
    if not leaking.empty:
        raise AssertionError(
            f"Sequence leakage detected for sequence_ids: {list(leaking.index)}"
        )


def write_split_artifacts(
    split_df: pd.DataFrame,
    splits_dir: Path,
    parse_stats: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Write manifest CSV, per-split relative image lists, and splits_summary.json."""
    verify_no_sequence_leakage(split_df)
    out_dir = Path(splits_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = out_dir / "manifest.csv"
    split_df.to_csv(manifest_path, index=False)

    split_stats: dict[str, dict[str, int]] = {}
    for split_name in (*ALL_SPLITS, "excluded"):
        subset = split_df[split_df["split"] == split_name].sort_values(
            ["sequence_id", "image_rel_path"]
        )
        split_stats[split_name] = {
            "frames": int(len(subset)),
            "sequences": int(subset["sequence_id"].nunique()) if not subset.empty else 0,
            "boxes": int(subset["num_boxes"].sum()) if not subset.empty else 0,
        }
        if split_name in ALL_SPLITS:
            list_path = out_dir / f"{split_name}.txt"
            lines = subset["image_rel_path"].tolist()
            list_path.write_text(
                "\n".join(lines) + ("\n" if lines else ""),
                encoding="utf-8",
            )

    summary = {
        "total_frames": int(len(split_df)),
        "total_sequences": int(split_df["sequence_id"].nunique()) if not split_df.empty else 0,
        "sequence_leakage_verified": True,
        "splits": split_stats,
        "weather_counts": {
            str(k): int(v) for k, v in split_df["weather"].value_counts().items()
        }
        if not split_df.empty
        else {},
        "timeofday_counts": {
            str(k): int(v) for k, v in split_df["timeofday"].value_counts().items()
        }
        if not split_df.empty
        else {},
        "parse_stats": parse_stats or {},
    }
    summary_path = out_dir / "splits_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
