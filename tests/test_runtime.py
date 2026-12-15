"""Tests for runtime inspection, output directory setup, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from roadsense.cli import main as cli_main
from roadsense.config import load_config
from roadsense.runtime import ensure_output_dirs, get_runtime_info, resolve_device


def test_resolve_device_cpu_and_invalid() -> None:
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("auto") in ("cuda", "cpu")
    with pytest.raises(ValueError, match="Unsupported device"):
        resolve_device("tpu")


def test_get_runtime_info_has_expected_fields() -> None:
    info = get_runtime_info("auto")
    assert info["resolved_device"] in ("cuda", "cpu")
    assert isinstance(info["gpus"], list)
    assert "torch" in info


def test_ensure_output_dirs_creates_subdirectories(tmp_path: Path) -> None:
    cfg = load_config(
        env="local",
        overrides={
            "paths": {
                "splits_dir": str(tmp_path / "splits"),
                "artifacts_dir": str(tmp_path / "artifacts"),
                "checkpoints_dir": str(tmp_path / "artifacts" / "checkpoints"),
                "reports_dir": str(tmp_path / "artifacts" / "reports"),
            }
        },
    )
    created = ensure_output_dirs(cfg)
    assert len(created) == 4
    for path in created.values():
        assert path.is_dir()


def test_cli_info_prints_valid_json(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = cli_main(["info", "--env", "local"])
    assert exit_code == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["environment"] == "local"
    assert payload["project"]["name"] == "RoadSense AI"
