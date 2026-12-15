"""Tests for post-hoc temperature scaling and calibrated frame uncertainty."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from roadsense.evaluation import (
    TemperatureScaler,
    compute_frame_uncertainty,
    compute_informative_frame_uncertainty,
)


def test_temperature_scaler_reduces_overconfident_nll_and_ece(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    # Generate overconfident logits: true probability is sigmoid(z / 2.5), model outputs sigmoid(z)
    true_logits = rng.normal(0.0, 1.5, size=400)
    raw_probs = 1.0 / (1.0 + np.exp(-true_logits * 2.5))
    true_probs = 1.0 / (1.0 + np.exp(-true_logits))
    outcomes = (rng.random(400) < true_probs).astype(np.float64)

    scaler = TemperatureScaler().fit(raw_probs, outcomes, num_ground_truth=int(outcomes.sum()))
    assert scaler.temperature > 1.3
    assert scaler.nll_after is not None and scaler.nll_before is not None
    assert scaler.nll_after < scaler.nll_before
    assert scaler.ece_after is not None and scaler.ece_before is not None
    assert scaler.ece_after < scaler.ece_before

    # Save / load round-trip preserves exact scaling behavior
    saved = scaler.save(tmp_path / "temperature.json")
    loaded = TemperatureScaler.load(saved)
    assert np.allclose(scaler.transform(raw_probs[:10]), loaded.transform(raw_probs[:10]))


def test_temperature_scaler_handles_degenerate_inputs() -> None:
    scaler = TemperatureScaler().fit(np.array([0.9, 0.8]), np.array([1.0, 1.0]))
    assert scaler.temperature == 1.0
    assert np.allclose(scaler.transform(np.array([0.8])), [0.8])


def test_compute_frame_uncertainty_ranges() -> None:
    high_conf = compute_frame_uncertainty([0.98, 0.99])
    uncertain = compute_frame_uncertainty([0.50, 0.52])
    empty = compute_frame_uncertainty([])
    assert 0.0 <= high_conf < uncertain <= 1.0
    assert 0.0 < empty <= 1.0


def test_compute_informative_frame_uncertainty_penalizes_empty_and_rewards_rich_scenes() -> None:
    empty = compute_informative_frame_uncertainty([])
    single_ambig = compute_informative_frame_uncertainty([0.50])
    busy_ambig = compute_informative_frame_uncertainty([0.50] * 6 + [0.95] * 4)
    busy_easy = compute_informative_frame_uncertainty([0.98] * 10)
    assert empty < single_ambig < busy_ambig
    assert busy_easy < busy_ambig
