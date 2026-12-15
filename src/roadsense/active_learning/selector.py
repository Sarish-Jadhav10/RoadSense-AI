"""Sequence-level active learning selection across 4 thesis ablation strategies."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

AL_STRATEGIES = (
    "random",
    "uncertainty_only",
    "diversity_only",
    "reliability_guided",
)


@dataclass(frozen=True)
class SequenceCandidate:
    """Aggregated candidate sequence from al_pool ready for active selection."""

    sequence_id: str
    image_rel_paths: tuple[str, ...]
    uncertainty: float
    ood_score: float
    embedding: np.ndarray

    @property
    def frame_count(self) -> int:
        return len(self.image_rel_paths)


def _min_max_norm(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return arr
    lo = float(arr.min())
    hi = float(arr.max())
    if hi - lo < 1e-12:
        return np.full_like(arr, 0.5, dtype=np.float64)
    return (arr - lo) / (hi - lo)


def _standardize_embeddings(embeddings: np.ndarray) -> np.ndarray:
    x = np.asarray(embeddings, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] == 0:
        return x
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    return (x - mean) / std


def select_al_sequences(
    candidates: list[SequenceCandidate],
    strategy: str,
    budget_frames: int,
    seed: int = 42,
    weights: tuple[float, float, float] = (0.45, 0.35, 0.20),
    allow_first_overshoot: bool = True,
) -> dict[str, Any]:
    """Select candidate sequences up to budget_frames using the requested strategy.

    Strategies:
      - random: uniform random sequence order
      - uncertainty_only: highest calibrated uncertainty first
      - diversity_only: greedy k-center farthest-first traversal in embedding space
      - reliability_guided: weighted combination of uncertainty, diversity, and OOD score
    """
    if strategy not in AL_STRATEGIES:
        raise ValueError(f"Unsupported strategy {strategy!r}; expected one of {AL_STRATEGIES}.")
    if budget_frames <= 0:
        raise ValueError(f"budget_frames must be positive, got {budget_frames!r}.")

    ordered = sorted(candidates, key=lambda c: c.sequence_id)
    if not ordered:
        return {
            "strategy": strategy,
            "seed": seed,
            "budget_frames": budget_frames,
            "selected_frames": 0,
            "selected_sequences_count": 0,
            "selected_sequences": [],
            "selected_image_rel_paths": [],
        }

    w_unc, w_div, w_ood = weights
    w_sum = w_unc + w_div + w_ood
    if strategy == "reliability_guided" and w_sum <= 0:
        raise ValueError("Sum of reliability_guided weights must be positive.")

    n = len(ordered)
    unc_norm = _min_max_norm(np.array([c.uncertainty for c in ordered], dtype=np.float64))
    ood_norm = _min_max_norm(np.array([c.ood_score for c in ordered], dtype=np.float64))
    emb_scaled = _standardize_embeddings(np.vstack([c.embedding for c in ordered]))
    centroid = emb_scaled.mean(axis=0, keepdims=True)
    dist_to_centroid = np.sqrt(np.sum((emb_scaled - centroid) ** 2, axis=1))

    selected_indices: list[int] = []
    selected_records: list[dict[str, Any]] = []
    selected_frames = 0
    remaining = list(range(n))

    if strategy == "random":
        rng = random.Random(seed)
        rng.shuffle(remaining)
        for idx in remaining:
            cand = ordered[idx]
            if selected_frames + cand.frame_count <= budget_frames or (
                allow_first_overshoot and selected_frames == 0
            ):
                selected_indices.append(idx)
                selected_frames += cand.frame_count
                selected_records.append(
                    {
                        "sequence_id": cand.sequence_id,
                        "frame_count": cand.frame_count,
                        "uncertainty": round(cand.uncertainty, 6),
                        "ood_score": round(cand.ood_score, 6),
                        "acquisition_score": 1.0,
                    }
                )
    else:
        min_dist_to_selected = dist_to_centroid.copy()
        while remaining:
            feasible = [
                idx
                for idx in remaining
                if (selected_frames + ordered[idx].frame_count <= budget_frames)
                or (allow_first_overshoot and selected_frames == 0)
            ]
            if not feasible:
                break

            div_norm = _min_max_norm(min_dist_to_selected)
            best_idx = -1
            best_score = -1.0

            for idx in feasible:
                if strategy == "uncertainty_only":
                    score = float(unc_norm[idx])
                elif strategy == "diversity_only":
                    score = float(div_norm[idx])
                else:
                    score = (
                        w_unc * float(unc_norm[idx])
                        + w_div * float(div_norm[idx])
                        + w_ood * float(ood_norm[idx])
                    ) / w_sum

                if (
                    score > best_score + 1e-12
                    or (
                        abs(score - best_score) <= 1e-12
                        and (best_idx < 0 or ordered[idx].sequence_id < ordered[best_idx].sequence_id)
                    )
                ):
                    best_score = score
                    best_idx = idx

            chosen = ordered[best_idx]
            selected_indices.append(best_idx)
            selected_frames += chosen.frame_count
            selected_records.append(
                {
                    "sequence_id": chosen.sequence_id,
                    "frame_count": chosen.frame_count,
                    "uncertainty": round(chosen.uncertainty, 6),
                    "ood_score": round(chosen.ood_score, 6),
                    "acquisition_score": round(best_score, 6),
                }
            )
            remaining.remove(best_idx)

            # Update greedy k-center minimum distance after adding chosen sequence.
            dists_new = np.sqrt(np.sum((emb_scaled - emb_scaled[best_idx]) ** 2, axis=1))
            if len(selected_indices) == 1:
                min_dist_to_selected = dists_new
            else:
                min_dist_to_selected = np.minimum(min_dist_to_selected, dists_new)

    selected_paths: list[str] = []
    for idx in selected_indices:
        selected_paths.extend(ordered[idx].image_rel_paths)

    return {
        "strategy": strategy,
        "seed": seed,
        "budget_frames": budget_frames,
        "selected_frames": selected_frames,
        "selected_sequences_count": len(selected_indices),
        "selected_sequences": selected_records,
        "selected_image_rel_paths": selected_paths,
    }


def write_al_selection_artifacts(
    selection_result: dict[str, Any],
    output_dir: Path,
) -> dict[str, Path]:
    """Persist selection audit JSON and frame path list for human annotation/retraining."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    strategy = selection_result["strategy"]

    json_path = out_dir / f"al_selection_{strategy}.json"
    json_path.write_text(json.dumps(selection_result, indent=2), encoding="utf-8")

    frames_path = out_dir / f"al_frames_{strategy}.txt"
    lines = selection_result["selected_image_rel_paths"]
    frames_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return {"json": json_path, "frames_txt": frames_path}
