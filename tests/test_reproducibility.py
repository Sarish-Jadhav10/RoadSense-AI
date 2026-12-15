"""Tests for deterministic seeding utilities."""

from __future__ import annotations

import random

import numpy as np
import pytest
import torch

from roadsense.reproducibility import set_seed


def test_set_seed_produces_repeatable_outputs() -> None:
    set_seed(123, deterministic=True)
    py_a = [random.random() for _ in range(5)]
    np_a = np.random.rand(5)
    th_a = torch.rand(5)

    set_seed(123, deterministic=True)
    py_b = [random.random() for _ in range(5)]
    np_b = np.random.rand(5)
    th_b = torch.rand(5)

    assert py_a == py_b
    assert np.allclose(np_a, np_b)
    assert torch.equal(th_a, th_b)


def test_set_seed_rejects_negative_seed() -> None:
    with pytest.raises(ValueError, match="non-negative integer"):
        set_seed(-1)
