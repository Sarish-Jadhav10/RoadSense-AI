"""Hardware runtime inspection and device selection for RoadSense AI."""

from __future__ import annotations

import platform
import sys
from pathlib import Path
from typing import Any

from roadsense.config import detect_environment


def resolve_device(requested: str = "auto") -> str:
    """Resolve compute device string ('cuda' or 'cpu') from a user preference."""
    choice = requested.strip().lower()
    if choice not in ("auto", "cuda", "cpu"):
        raise ValueError(f"Unsupported device {requested!r}; expected 'auto', 'cuda', or 'cpu'.")

    if choice == "cpu":
        return "cpu"

    import torch

    cuda_ok = torch.cuda.is_available()
    if choice == "cuda" and not cuda_ok:
        raise RuntimeError("CUDA device explicitly requested, but torch.cuda.is_available() is False.")
    return "cuda" if cuda_ok else "cpu"


def get_runtime_info(device: str = "auto") -> dict[str, Any]:
    """Collect OS, Python, environment, PyTorch, and GPU metadata."""
    import torch

    resolved = resolve_device(device)
    info: dict[str, Any] = {
        "environment": detect_environment(),
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "resolved_device": resolved,
        "gpus": [],
    }

    if torch.cuda.is_available():
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            info["gpus"].append(
                {
                    "index": idx,
                    "name": props.name,
                    "vram_gb": round(props.total_memory / (1024**3), 2),
                    "compute_capability": f"{props.major}.{props.minor}",
                }
            )
    return info


def ensure_output_dirs(cfg: dict[str, Any]) -> dict[str, Path]:
    """Create local/configured output directories (splits, artifacts, checkpoints, reports)."""
    paths_cfg = cfg["paths"]
    created: dict[str, Path] = {}
    for key in ("splits_dir", "artifacts_dir", "checkpoints_dir", "reports_dir"):
        target = Path(paths_cfg[key])
        target.mkdir(parents=True, exist_ok=True)
        created[key] = target
    return created
