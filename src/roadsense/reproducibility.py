"""Deterministic seeding helpers for reproducible RoadSense AI experiments."""

from __future__ import annotations

import os
import random

import numpy as np


def set_seed(seed: int = 42, deterministic: bool = True) -> int:
    """Seed Python, NumPy, and PyTorch RNGs and configure deterministic CUDA ops."""
    if not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            # warn_only avoids hard failures on non-deterministic CUDA scatter/atomic ops.
            torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass

    return seed
