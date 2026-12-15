"""Tests for RoadSense AI configuration loading and environment detection."""

from __future__ import annotations

import pytest

from roadsense.config import detect_environment, load_config, validate_config


def test_detect_environment_defaults_to_local(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ROADSENSE_ENV", raising=False)
    monkeypatch.delenv("COLAB_RELEASE_TAG", raising=False)
    monkeypatch.delenv("COLAB_GPU", raising=False)
    assert detect_environment() == "local"


def test_detect_environment_recognizes_colab_markers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ROADSENSE_ENV", raising=False)
    monkeypatch.setenv("COLAB_RELEASE_TAG", "release-test")
    assert detect_environment() == "colab"


def test_detect_environment_honors_explicit_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ROADSENSE_ENV", "colab")
    assert detect_environment() == "colab"

    monkeypatch.setenv("ROADSENSE_ENV", "invalid")
    with pytest.raises(ValueError, match="Unsupported ROADSENSE_ENV"):
        detect_environment()


def test_load_config_local_and_colab_profiles() -> None:
    local_cfg = load_config(env="local")
    assert local_cfg["environment"] == "local"
    assert local_cfg["paths"]["data_root"].startswith("D:/")
    assert local_cfg["hardware"]["batch_size"] == 2
    assert local_cfg["data"]["split_by"] == "sequence"

    colab_cfg = load_config(env="colab")
    assert colab_cfg["environment"] == "colab"
    assert colab_cfg["paths"]["data_root"].startswith("/content/drive/")
    assert colab_cfg["hardware"]["batch_size"] == 8
    assert colab_cfg["model"]["detector"] == "yolov8n"


def test_validate_config_rejects_frame_level_splitting() -> None:
    with pytest.raises(ValueError, match="sequence"):
        load_config(env="local", overrides={"data": {"split_by": "random_frame"}})

    cfg = load_config(env="local")
    cfg["data"]["split_by"] = "random_frame"
    with pytest.raises(ValueError, match="sequence"):
        validate_config(cfg)
