"""End-to-end test for full AL retraining and multi-seed ablation comparison."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from roadsense.active_learning import run_al_experiment
from roadsense.cli import main as cli_main
from roadsense.config import load_config
from roadsense.data import (
    assign_domains_and_splits,
    build_manifest,
    export_yolo_dataset,
    parse_bdd100k_labels,
    write_split_artifacts,
)


class _FakeExperimentYOLO:
    """Fake YOLO whose unseen_shift mAP depends on whether reliability_guided AL ran."""

    def __init__(self, weights: str) -> None:
        self.weights = weights

    def train(self, **kwargs):
        save_dir = Path(kwargs["project"]) / kwargs["name"]
        w_dir = save_dir / "weights"
        w_dir.mkdir(parents=True, exist_ok=True)
        (w_dir / "best.pt").write_text(f"{kwargs['name']}|from={Path(self.weights).name}|lr0={kwargs['lr0']}", encoding="utf-8")
        return SimpleNamespace(
            save_dir=save_dir,
            results_dict={"metrics/mAP50(B)": 0.80, "metrics/mAP50-95(B)": 0.50},
        )

    def val(self, **kwargs):
        data_name = Path(kwargs["data"]).name
        is_rel = "al-reliability_guided" in str(self.weights)
        if "unseen_shift" in data_name:
            map50 = 0.71 if is_rel else (0.58 if "al-" in str(self.weights) else 0.42)
            return SimpleNamespace(results_dict={"metrics/mAP50(B)": map50, "metrics/mAP50-95(B)": map50 * 0.6})
        return SimpleNamespace(results_dict={"metrics/mAP50(B)": 0.81, "metrics/mAP50-95(B)": 0.52})

    def predict(self, source, **kwargs):
        class _BoxObj:
            def __init__(self) -> None:
                self.xyxy = np.array([[20.0, 20.0, 60.0, 60.0]])
                self.cls = np.array([2])
                self.conf = np.array([0.82])

            def __len__(self) -> int:
                return 1

        for _ in source:
            yield SimpleNamespace(orig_shape=(90, 160), boxes=_BoxObj())


def _setup_project(tmp_path: Path) -> tuple[Path, dict]:
    raw_dir = tmp_path / "raw"
    img_dir = raw_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("src1-0001.jpg", "clear", "daytime", (170, 175, 180)),
        ("src2-0001.jpg", "clear", "daytime", (165, 170, 175)),
        ("src3-0001.jpg", "clear", "daytime", (160, 168, 174)),
        ("src4-0001.jpg", "clear", "daytime", (172, 176, 182)),
        ("rain1-0001.jpg", "rainy", "daytime", (90, 95, 110)),
        ("dusk1-0001.jpg", "overcast", "dawn/dusk", (60, 50, 75)),
        ("fog1-0001.jpg", "foggy", "night", (20, 22, 28)),
    ]
    records = []
    rng = np.random.default_rng(5)
    for name, weather, tod, rgb in specs:
        arr = np.clip(
            np.full((90, 160, 3), rgb, dtype=np.int16) + rng.integers(-10, 11, size=(90, 160, 3)),
            0,
            255,
        ).astype(np.uint8)
        Image.fromarray(arr).save(img_dir / name)
        records.append(
            {
                "name": name,
                "attributes": {"weather": weather, "timeofday": tod, "scene": "highway"},
                "labels": [
                    {"category": "car", "box2d": {"x1": 20.0, "y1": 20.0, "x2": 60.0, "y2": 60.0}}
                ],
            }
        )
    lbl_dir = raw_dir / "labels"
    lbl_dir.mkdir(parents=True, exist_ok=True)
    (lbl_dir / "det.json").write_text(json.dumps(records), encoding="utf-8")

    cfg = load_config(
        env="local",
        overrides={
            "paths": {
                "raw_dir": str(raw_dir),
                "splits_dir": str(tmp_path / "splits"),
                "processed_dir": str(tmp_path / "processed"),
                "artifacts_dir": str(tmp_path / "artifacts"),
                "checkpoints_dir": str(tmp_path / "artifacts" / "checkpoints"),
                "reports_dir": str(tmp_path / "artifacts" / "reports"),
                "mlflow_tracking_uri": str(tmp_path / "mlruns"),
            },
            "hardware": {"device": "cpu", "batch_size": 2, "num_workers": 0, "amp": False},
        },
    )
    parsed, stats = parse_bdd100k_labels(raw_dir=raw_dir, classes=cfg["data"]["classes"])
    manifest_df = build_manifest(parsed)
    split_df = assign_domains_and_splits(manifest_df, cfg["data"], seed=42)
    write_split_artifacts(split_df, splits_dir=Path(cfg["paths"]["splits_dir"]), parse_stats=stats)
    yaml_path = export_yolo_dataset(
        records=parsed,
        split_df=split_df,
        raw_dir=raw_dir,
        output_dir=Path(cfg["paths"]["processed_dir"]) / "yolo",
        classes=cfg["data"]["classes"],
    )
    return yaml_path, cfg


def test_run_al_experiment_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    yaml_path, cfg = _setup_project(tmp_path)
    summary = run_al_experiment(
        cfg=cfg,
        dataset_yaml=yaml_path,
        baseline_epochs=1,
        retrain_epochs=1,
        budget_frames=1,
        seeds=[42],
        model_factory=_FakeExperimentYOLO,
    )
    assert Path(summary["comparison_csv"]).is_file()
    assert Path(summary["comparison_json"]).is_file()
    assert summary["warm_start"] is True
    assert summary["retrain_lr0"] == 0.0005
    agg = summary["aggregated_by_strategy"]
    assert agg["reliability_guided"]["delta_unseen_mAP50_vs_random"] > 0.0

    monkeypatch.setattr("roadsense.models.detector._default_yolo_factory", _FakeExperimentYOLO)
    monkeypatch.setattr("roadsense.active_learning.pipeline._default_yolo_factory", _FakeExperimentYOLO)
    monkeypatch.setattr("roadsense.cli.load_config", lambda env=None: cfg)
    assert cli_main(["run-al-experiment", "--budget-frames", "1", "--baseline-epochs", "1", "--retrain-epochs", "1", "--seeds", "42"]) == 0
    cli_payload = json.loads(capsys.readouterr().out)
    assert "reliability_guided" in cli_payload["aggregated_by_strategy"]
