"""Tests for 4-strategy sequence active learning, OOD integration, and CLI."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from roadsense.active_learning import (
    AL_STRATEGIES,
    SequenceCandidate,
    run_al_selection_pipeline,
    run_drift_diagnostics,
    select_al_sequences,
)
from roadsense.cli import main as cli_main
from roadsense.config import load_config
from roadsense.data import (
    assign_domains_and_splits,
    build_manifest,
    export_yolo_dataset,
    parse_bdd100k_labels,
    write_split_artifacts,
)


def test_select_al_sequences_respects_budget_and_strategies() -> None:
    candidates = [
        SequenceCandidate("seq_a", ("a1.jpg", "a2.jpg"), uncertainty=0.90, ood_score=1.2, embedding=np.array([0.0, 0.0])),
        SequenceCandidate("seq_b", ("b1.jpg", "b2.jpg"), uncertainty=0.88, ood_score=1.1, embedding=np.array([0.02, 0.01])),
        SequenceCandidate("seq_c", ("c1.jpg", "c2.jpg"), uncertainty=0.35, ood_score=3.5, embedding=np.array([5.0, 5.0])),
        SequenceCandidate("seq_d", ("d1.jpg", "d2.jpg"), uncertainty=0.72, ood_score=3.2, embedding=np.array([-5.0, 4.0])),
    ]

    for strat in AL_STRATEGIES:
        res = select_al_sequences(candidates, strategy=strat, budget_frames=4, seed=42)
        assert res["selected_frames"] == 4
        assert res["selected_sequences_count"] == 2
        assert len(res["selected_image_rel_paths"]) == 4

    unc_res = select_al_sequences(candidates, strategy="uncertainty_only", budget_frames=4)
    assert [s["sequence_id"] for s in unc_res["selected_sequences"]] == ["seq_a", "seq_b"]

    # reliability_guided should avoid picking near-duplicate seq_a + seq_b and diversify to seq_d
    rel_res = select_al_sequences(candidates, strategy="reliability_guided", budget_frames=4)
    chosen_ids = {s["sequence_id"] for s in rel_res["selected_sequences"]}
    assert "seq_d" in chosen_ids


def _build_full_synthetic_project(tmp_path: Path) -> tuple[Path, Path, Path, dict]:
    raw_dir = tmp_path / "raw"
    img_dir = raw_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    records = []

    specs = [
        ("src1-0001.jpg", "clear", "daytime", (170, 175, 180)),
        ("src2-0001.jpg", "clear", "daytime", (165, 170, 175)),
        ("src3-0001.jpg", "clear", "daytime", (160, 168, 174)),
        ("src4-0001.jpg", "clear", "daytime", (172, 176, 182)),
        ("rain1-0001.jpg", "rainy", "daytime", (90, 95, 110)),
        ("rain1-0002.jpg", "rainy", "daytime", (92, 96, 112)),
        ("dusk1-0001.jpg", "overcast", "dawn/dusk", (60, 50, 75)),
        ("dusk1-0002.jpg", "overcast", "dawn/dusk", (58, 48, 72)),
        ("fog1-0001.jpg", "foggy", "night", (20, 22, 28)),
    ]
    rng = np.random.default_rng(11)
    for name, weather, tod, rgb in specs:
        arr = np.clip(
            np.full((90, 160, 3), rgb, dtype=np.int16) + rng.integers(-12, 13, size=(90, 160, 3)),
            0,
            255,
        ).astype(np.uint8)
        Image.fromarray(arr).save(img_dir / name)
        records.append(
            {
                "name": name,
                "attributes": {"weather": weather, "timeofday": tod, "scene": "city street"},
                "labels": [
                    {
                        "category": "car",
                        "box2d": {"x1": 20.0, "y1": 20.0, "x2": 60.0, "y2": 60.0},
                    }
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
    weights_path = tmp_path / "best.pt"
    weights_path.write_bytes(b"fake-pt")
    return raw_dir, yaml_path, weights_path, cfg


class _FakeALBoxes:
    def __init__(self, xyxy: np.ndarray, cls_ids: np.ndarray, conf: np.ndarray) -> None:
        self.xyxy = xyxy
        self.cls = cls_ids
        self.conf = conf

    def __len__(self) -> int:
        return int(self.xyxy.shape[0])


class _FakeALYOLO:
    def __init__(self, weights: str) -> None:
        self.weights = weights

    def predict(self, source, **kwargs):
        for img_str in source:
            name = Path(img_str).name
            conf = 0.55 if name.startswith("dusk") else 0.90
            boxes = _FakeALBoxes(
                xyxy=np.array([[20.0, 20.0, 60.0, 60.0]]),
                cls_ids=np.array([2]),
                conf=np.array([conf]),
            )
            yield SimpleNamespace(orig_shape=(90, 160), boxes=boxes)


def test_drift_diagnostics_and_al_pipeline_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _, yaml_path, weights_path, cfg = _build_full_synthetic_project(tmp_path)

    drift_res = run_drift_diagnostics(cfg=cfg)
    assert drift_res["targets"]["al_pool"]["status"] == "evaluated"
    assert drift_res["targets"]["unseen_shift"]["status"] == "evaluated"
    assert Path(drift_res["summary_path"]).is_file()

    al_out = run_al_selection_pipeline(
        cfg=cfg,
        weights_path=weights_path,
        strategy="all",
        budget_frames=2,
        model_factory=_FakeALYOLO,
    )
    assert set(al_out["results"].keys()) == set(AL_STRATEGIES)
    for strat, res in al_out["results"].items():
        assert res["selected_frames"] == 2
        assert Path(res["artifacts"]["json"]).is_file()
        assert Path(res["artifacts"]["frames_txt"]).is_file()

    # Verify CLI wrappers calibrate, drift-report, and select-al
    monkeypatch.setattr("roadsense.models.detector._default_yolo_factory", _FakeALYOLO)
    monkeypatch.setattr("roadsense.active_learning.pipeline._default_yolo_factory", _FakeALYOLO)
    monkeypatch.setattr("roadsense.cli.load_config", lambda env=None: cfg)

    assert cli_main(["calibrate", "--weights", str(weights_path), "--dataset-yaml", str(yaml_path)]) == 0
    cal_payload = json.loads(capsys.readouterr().out)
    assert Path(cal_payload["scaler_path"]).is_file()

    assert cli_main(["drift-report"]) == 0
    drift_payload = json.loads(capsys.readouterr().out)
    assert Path(drift_payload["summary_path"]).is_file()

    assert cli_main(["select-al", "--weights", str(weights_path), "--strategy", "reliability_guided", "--budget-frames", "2"]) == 0
    al_payload = json.loads(capsys.readouterr().out)
    assert al_payload["results"]["reliability_guided"]["selected_frames"] == 2
