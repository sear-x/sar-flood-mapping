"""End-to-end runs on the synthetic dataset, on CPU, with a small randomly initialised U-Net."""

import json

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from sarflood.batch import batch_main
from sarflood.config import RunConfig
from sarflood.modeling import build_unet, load_checkpoint, predict_proba
from sarflood.report import build_report
from sarflood.train import run


def tiny_unet_config(**kw) -> RunConfig:
    base = dict(
        name="tiny",
        encoder="resnet18",
        encoder_weights=None,
        epochs=2,
        crops_per_chip=2,
        crop_size=32,
        batch_size=4,
        num_workers=0,
    )
    base.update(kw)
    return RunConfig(**base)


def test_unet_run_writes_metrics_and_checkpoint(synthetic_data, tmp_path):
    cfg = tiny_unet_config()
    m = run(cfg, tmp_path / "runs", keep_model=True, data_dir=synthetic_data)
    out = tmp_path / "runs" / "tiny__seed42"
    for f in ("metrics.json", "config.yaml", "per_chip.csv", "history.csv", "model.pt", "preds.npz"):
        assert (out / f).exists(), f
    assert set(m["splits"]) == {"valid", "test", "bolivia"}
    assert m["splits"]["test"]["n_chips"] == 3
    per_chip = pd.read_csv(out / "per_chip.csv")
    # 36 unlabelled pixels per chip never reach the counts.
    assert (per_chip[["tp", "fp", "fn", "tn"]].sum(axis=1) == 64 * 64 - 36).all()
    assert len(pd.read_csv(out / "history.csv")) == 2

    model, norm, meta = load_checkpoint(out / "model.pt")
    assert meta["channels"] == ["vv", "vh", "vv_minus_vh"] and len(norm.mean) == 3
    assert json.loads((out / "metrics.json").read_text())["run_id"] == "tiny__seed42"


@pytest.mark.parametrize("model", ["otsu_chip", "otsu_global", "vv_threshold_oracle"])
def test_baselines_score_well_on_easy_data(synthetic_data, tmp_path, model):
    m = run(RunConfig(name=model, model=model, channels=["vv"]), tmp_path, data_dir=synthetic_data)
    assert m["splits"]["test"]["overall"]["iou"] > 0.9


def test_predict_proba_tiling_matches_whole_image():
    torch.manual_seed(0)
    model = torch.nn.Conv2d(3, 1, kernel_size=1)  # per-pixel model: tiling must not change the output
    x = np.random.default_rng(0).normal(size=(3, 150, 97)).astype(np.float32)
    tiled = predict_proba(model, x, tile=64, overlap=16)
    whole = torch.sigmoid(model(torch.from_numpy(x)[None])).detach().numpy()[0, 0]
    assert tiled.shape == (150, 97)
    assert np.allclose(tiled, whole, atol=1e-5)


def test_unet_input_channels_follow_config():
    net = build_unet("resnet18", 5, encoder_weights=None)
    assert net(torch.zeros(1, 5, 64, 64)).shape == (1, 1, 64, 64)


def test_config_rejects_unknown_keys(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("name: x\nlearning_rat: 1\n")
    with pytest.raises(ValueError):
        RunConfig.from_yaml(p)


def test_batch_is_resumable_and_report_reads_results(synthetic_data, tmp_path, capsys):
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "otsu_chip.yaml").write_text(
        yaml.safe_dump({"name": "otsu_chip", "model": "otsu_chip", "channels": ["vv"]})
    )
    plan = tmp_path / "plan.yaml"
    plan.write_text(yaml.safe_dump([{"config": "otsu_chip", "seeds": [0, 1]}]))
    args = [
        "--plan",
        str(plan),
        "--configs-dir",
        str(configs),
        "--output-root",
        str(tmp_path / "runs"),
        "--data-dir",
        str(synthetic_data),
    ]
    batch_main(args)
    batch_main(args)
    log = capsys.readouterr().out
    assert log.count("skip otsu_chip__seed") == 2 and "BATCH DONE; all ok" in log
    report = build_report(tmp_path / "runs")
    assert "`otsu_chip` | 2 |" in report and "Bolivia" in report
