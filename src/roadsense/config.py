"""YAML configuration loading and environment resolution for RoadSense AI."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

REQUIRED_TOP_LEVEL_KEYS = ("project", "paths", "hardware", "data", "model")
SUPPORTED_ENVIRONMENTS = ("local", "colab")


def get_project_root() -> Path:
    """Return the repository root directory containing configs/ and src/."""
    return Path(__file__).resolve().parents[2]


def detect_environment() -> str:
    """Detect runtime environment ('colab' or 'local').

    Honors ROADSENSE_ENV when set; otherwise checks standard Colab markers.
    """
    explicit = os.environ.get("ROADSENSE_ENV", "").strip().lower()
    if explicit:
        if explicit not in SUPPORTED_ENVIRONMENTS:
            raise ValueError(
                f"Unsupported ROADSENSE_ENV={explicit!r}; "
                f"expected one of {SUPPORTED_ENVIRONMENTS}."
            )
        return explicit

    if "COLAB_RELEASE_TAG" in os.environ or "COLAB_GPU" in os.environ:
        return "colab"
    return "local"


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge override onto a copy of base without mutating inputs."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected mapping at root of {path}, got {type(loaded).__name__}")
    return loaded


def validate_config(cfg: dict[str, Any]) -> None:
    """Verify required sections and basic value invariants."""
    missing = [key for key in REQUIRED_TOP_LEVEL_KEYS if key not in cfg]
    if missing:
        raise ValueError(f"Missing required configuration sections: {missing}")

    batch_size = cfg["hardware"].get("batch_size", 0)
    if not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError(f"hardware.batch_size must be a positive integer, got {batch_size!r}")

    split_by = cfg["data"].get("split_by")
    if split_by != "sequence":
        raise ValueError(
            f"data.split_by must be 'sequence' to prevent frame leakage, got {split_by!r}"
        )


def load_config(
    env: str | None = None,
    configs_dir: Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load base.yaml merged with environment overrides and validate the result."""
    resolved_env = (env or detect_environment()).strip().lower()
    if resolved_env not in SUPPORTED_ENVIRONMENTS:
        raise ValueError(
            f"Unsupported environment {resolved_env!r}; "
            f"expected one of {SUPPORTED_ENVIRONMENTS}."
        )

    cfg_dir = Path(configs_dir) if configs_dir is not None else get_project_root() / "configs"
    base_cfg = _read_yaml(cfg_dir / "base.yaml")
    env_cfg = _read_yaml(cfg_dir / f"{resolved_env}.yaml")
    merged = deep_merge(base_cfg, env_cfg)

    if overrides:
        merged = deep_merge(merged, overrides)

    validate_config(merged)
    return merged
