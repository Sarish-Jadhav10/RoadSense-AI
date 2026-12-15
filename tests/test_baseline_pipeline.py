"""End-to-end tests for Day-0 baseline training, MLflow logging, and domain evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from roadsense.cli import main as cli_main
from roadsense.config import load_config
from roadsense.data import (
    assign_domains_and_splits,
    build_manifest,
    export_yolo_dataset,
    parse_bdd100k_labels,
)
from roadsense.models.detector import (
    _normalize_mlflow_uri,
    evaluate_detector_across_domains,
    train_baseline_detector,
)


def _create_mini_yolo_dataset(tmp_path: Path) -> Path:
    raw_dir = tmp_path / "raw"
    img_dir = raw_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    records = []

    specs = [
        ("src1-0001.jpg", "clear", "daytime"),
        ("src2-0001.jpg", "clear", "daytime"),
        ("src3-0001.jpg", "clear", "daytime"),
        ("rain1-0001.jpg", "rainy", "daytime"),
        ("fog1-0001.jpg", "foggy", "night"),
    ]
    for name, weather, tod in specs:
        Image.new("RGB", (640, 480), color=(90, 90, 90)).save(img_dir / name)
        records.append(
            {
                "name": name,
                "attributes": {"weather": weather, "timeofday": tod, "scene": "highway"},
                "labels": [
                    {
                        "category": "car",
                        "box2d": {"x1": 100.0, "y1": 100.0, "x2": 220.0, "y2": 200.0},
                    }
                ],
            }
        )

    lbl_dir = raw_dir / "labels"
    lbl_dir.mkdir(parents=True, exist_ok=True)
    (lbl_dir / "det.json").write_text(json.dumps(records), encoding="utf-8")

    cfg = load_config(env="local")
    parsed, _ = parse_bdd100k_labels(raw_dir=raw_dir, classes=cfg["data"]["classes"])
    manifest_df = build_manifest(parsed)
    split_df = assign_domains_and_splits(manifest_df, cfg["data"], seed=42)
    return export_yolo_dataset(
        records=parsed,
        split_df=split_df,
        raw_dir=raw_dir,
        output_dir=tmp_path / "processed" / "yolo",
        classes=cfg["data"]["classes"],
    )


class _FakeBoxes:
    def __init__(self, xyxy: np.ndarray, cls_ids: np.ndarray, conf: np.ndarray) -> None:
        self.xyxy = xyxy
        self.cls = cls_ids
        self.conf = conf

    def __len__(self) -> int:
        return int(self.xyxy.shape[0])


class _FakeYOLO:
    """Lightweight deterministic stand-in for Ultralytics YOLO."""

    def __init__(self, weights: str) -> None:
        self.weights = weights

    def train(self, **kwargs):
        save_dir = Path(kwargs["project"]) / kwargs["name"]
        weights_dir = save_dir / "weights"
        weights_dir.mkdir(parents=True, exist_ok=True)
        (weights_dir / "best.pt").write_bytes(b"fake-yolo-checkpoint")
        return SimpleNamespace(
            save_dir=save_dir,
            results_dict={
                "metrics/mAP50(B)": 0.82,
                "metrics/mAP50-95(B)": 0.54,
                "metrics/precision(B)": 0.85,
                "metrics/recall(B)": 0.78,
            },
        )

    def val(self, **kwargs):
        data_yaml = Path(kwargs["data"]).name
        if "unseen_shift" in data_yaml:
            return SimpleNamespace(results_dict={"metrics/mAP50(B)": 0.41, "metrics/mAP50-95(B)": 0.22})
        if "al_pool" in data_yaml:
            return SimpleNamespace(results_dict={"metrics/mAP50(B)": 0.61, "metrics/mAP50-95(B)": 0.36})
        return SimpleNamespace(results_dict={"metrics/mAP50(B)": 0.81, "metrics/mAP50-95(B)": 0.53})

    def predict(self, source, **kwargs):
        for img_str in source:
            name = Path(img_str).name
            if name.startswith("fog"):
                # Overconfident false positive under unseen shift
                boxes = _FakeBoxes(
                    xyxy=np.array([[10.0, 10.0, 40.0, 40.0]]),
                    cls_ids=np.array([2]),
                    conf=np.array([0.92]),
                )
            else:
                # Accurate detection matching GT [100, 100, 220, 200]
                boxes = _FakeBoxes(
                    xyxy=np.array([[100.0, 100.0, 220.0, 200.0]]),
                    cls_ids=np.array([2]),
                    conf=np.array([0.90]),
                )
            yield SimpleNamespace(orig_shape=(480, 640), boxes=boxes)


def test_normalize_mlflow_uri_handles_local_and_remote(tmp_path: Path) -> None:
    local_uri = _normalize_mlflow_uri(str(tmp_path / "mlruns"))
    assert local_uri.startswith("sqlite:///")
    assert local_uri.endswith("/mlflow.db")
    assert _normalize_mlflow_uri("http://127.0.0.1:5000") == "http://127.0.0.1:5000"


def test_train_and_eval_baseline_pipeline(tmp_path: Path) -> None:
    dataset_yaml = _create_mini_yolo_dataset(tmp_path)
    cfg = load_config(
        env="local",
        overrides={
            "paths": {
                "splits_dir": str(tmp_path / "splits"),
                "artifacts_dir": str(tmp_path / "artifacts"),
                "checkpoints_dir": str(tmp_path / "artifacts" / "checkpoints"),
                "reports_dir": str(tmp_path / "artifacts" / "reports"),
                "mlflow_tracking_uri": str(tmp_path / "mlruns"),
            },
            "hardware": {"device": "cpu", "batch_size": 2, "num_workers": 0, "amp": False},
        },
    )

    train_out = train_baseline_detector(
        cfg=cfg,
        dataset_yaml=dataset_yaml,
        epochs=2,
        run_name="test-yolov8n",
        model_factory=_FakeYOLO,
    )
    assert train_out["status"] == "trained"
    assert Path(train_out["weights_path"]).is_file()
    assert train_out["metrics"]["mAP50"] == 0.82
    assert train_out["mlflow_run_id"]

    eval_out = evaluate_detector_across_domains(
        cfg=cfg,
        weights_path=train_out["weights_path"],
        dataset_yaml=dataset_yaml,
        model_factory=_FakeYOLO,
    )
    assert Path(eval_out["report_path"]).is_file()
    assert eval_out["splits"]["source_test"]["status"] == "evaluated"
    assert eval_out["splits"]["al_pool"]["status"] == "evaluated"
    assert eval_out["splits"]["unseen_shift"]["status"] == "evaluated"
    assert eval_out["splits"]["unseen_shift"]["calibration"]["ece"] > 0.8
    assert eval_out["shift_degradation_vs_source_test"]["unseen_shift"]["delta_mAP50"] < 0


def test_cli_train_and_eval_baseline_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    dataset_yaml = _create_mini_yolo_dataset(tmp_path)
    monkeypatch.setattr("roadsense.models.detector._default_yolo_factory", _FakeYOLO)

    cfg_override = {
        "paths": {
            "splits_dir": str(tmp_path / "splits"),
            "artifacts_dir": str(tmp_path / "artifacts"),
            "checkpoints_dir": str(tmp_path / "artifacts" / "checkpoints"),
            "reports_dir": str(tmp_path / "artifacts" / "reports"),
            "mlflow_tracking_uri": str(tmp_path / "mlruns"),
        },
        "hardware": {"device": "cpu", "batch_size": 2, "num_workers": 0, "amp": False},
    }
    monkeypatch.setattr("roadsense.cli.load_config", lambda env=None: load_config(env=env, overrides=cfg_override))

    rc1 = cli_main(["train-baseline", "--dataset-yaml", str(dataset_yaml), "--epochs", "1"])
    assert rc1 == 0
    train_payload = json.loads(capsys.readouterr().out)

    rc2 = cli_main(
        [
            "eval-baseline",
            "--weights",
            train_payload["weights_path"],
            "--dataset-yaml",
            str(dataset_yaml),
        ]
    )
    assert rc2 == 0
    eval_payload = json.loads(capsys.readouterr().out)
    assert eval_payload["splits"]["source_test"]["calibration"]["true_positives"] == 1
