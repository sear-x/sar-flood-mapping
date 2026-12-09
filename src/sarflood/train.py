"""Run one experiment: train (or fit a baseline), pick the checkpoint on **valid**, score every split.

Everything a run produces goes in ``<output_root>/<name>__seed<seed>/``:

* ``config.yaml``    the exact configuration used
* ``metrics.json``   overall and per-chip-mean scores for valid, test and Bolivia; environment
* ``per_chip.csv``   one row per chip and split (counts, IoU, F1, precision, recall)
* ``history.csv``    training loss and valid IoU per epoch (U-Net only)
* ``model.pt``       best-on-valid weights (only when ``keep_model``)
* ``preds.npz``      packed test and Bolivia masks, for failure-case figures (only when ``keep_model``)

Test and Bolivia are scored once, after selection, and never influence any choice.
"""

from __future__ import annotations

import json
import math
import platform
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from sarflood.baselines import fit_global_threshold, oracle_threshold, otsu_threshold, predict_threshold
from sarflood.config import RunConfig
from sarflood.data.dataset import SplitArrays, TrainCrops, load_split, normalised_stack
from sarflood.data.features import Normaliser
from sarflood.data.sen1floods11 import default_data_dir
from sarflood.evaluate import evaluate_split
from sarflood.metrics import confusion, scores
from sarflood.modeling import build_unet, masked_loss, predict_proba, save_checkpoint

EVAL_SPLITS = ("valid", "test", "bolivia")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _environment() -> dict:
    import segmentation_models_pytorch as smp

    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "smp": smp.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def _autocast_dtype(choice: str) -> torch.dtype | None:
    """bf16 on Ampere or newer (L4, A100), fp16 with loss scaling on older GPUs (T4), fp32 on CPU."""
    if not torch.cuda.is_available() or choice == "fp32":
        return None
    native_bf16 = torch.cuda.get_device_capability()[0] >= 8
    if choice == "bf16" or (choice == "auto" and native_bf16):
        return torch.bfloat16
    return torch.float16


def _lr_lambda(warmup: int, total: int):
    def f(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(total - warmup, 1)
        return 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))

    return f


def _split_iou(probs: list[np.ndarray], labels: np.ndarray, threshold: float = 0.5) -> float:
    total = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for p, lab in zip(probs, labels, strict=True):
        for k, v in confusion(p >= threshold, lab).items():
            total[k] += v
    return scores(total)["iou"] or 0.0


def _predict_all(model, x: np.ndarray, device, dtype) -> list[np.ndarray]:
    out = []
    with torch.autocast("cuda", dtype=dtype, enabled=dtype is not None):
        for chip in x:
            out.append(predict_proba(model, chip, device=device, tile=512, overlap=0, batch_size=1))
    return out


def train_unet(cfg: RunConfig, data: dict[str, SplitArrays], out: Path, keep_model: bool):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = _autocast_dtype(cfg.precision)
    norm = Normaliser.fit(data["train"].raw)
    x = {s: normalised_stack(a, norm) for s, a in data.items()}

    train_ds = TrainCrops(x["train"], data["train"].labels, cfg.crop_size, cfg.crops_per_chip, cfg.seed)
    loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers if device.type == "cuda" else 0,
        drop_last=len(train_ds) >= cfg.batch_size,
        generator=torch.Generator().manual_seed(cfg.seed),
        persistent_workers=False,
    )
    model = build_unet(cfg.encoder, len(cfg.channels), cfg.encoder_weights).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    total_steps = cfg.epochs * len(loader)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda(cfg.warmup_epochs * len(loader), total_steps))

    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    history, best_iou, best_state, best_epoch = [], -1.0, None, -1
    for epoch in range(cfg.epochs):
        t0 = time.time()
        train_ds.set_epoch(epoch)
        model.train()
        losses = []
        for xb, yb in loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=dtype, enabled=dtype is not None):
                logits = model(xb)
            loss = masked_loss(logits, yb, cfg.dice_weight)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())
        val_iou = _split_iou(_predict_all(model, x["valid"], device, dtype), data["valid"].labels)
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": float(np.mean(losses)),
                "valid_iou": val_iou,
                "seconds": round(time.time() - t0, 1),
            }
        )
        if val_iou > best_iou:
            best_iou, best_epoch = val_iou, epoch + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(
            f"[{cfg.run_id}] epoch {epoch + 1}/{cfg.epochs} loss {np.mean(losses):.4f} "
            f"valid IoU {val_iou:.4f} (best {best_iou:.4f} @ {best_epoch})",
            flush=True,
        )

    model.load_state_dict(best_state)
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    if keep_model:
        save_checkpoint(
            out / "model.pt",
            model,
            {
                "encoder": cfg.encoder,
                "channels": cfg.channels,
                "normaliser": norm.to_dict(),
                "run_id": cfg.run_id,
                "best_epoch": best_epoch,
                "valid_iou": best_iou,
            },
        )
    probs = {s: _predict_all(model, x[s], device, dtype) for s in EVAL_SPLITS}
    predictors = {s: (lambda i, s=s: probs[s][i] >= 0.5) for s in EVAL_SPLITS}
    extra = {
        "normaliser": norm.to_dict(),
        "best_epoch": best_epoch,
        "best_valid_iou_during_training": best_iou,
    }
    return predictors, extra


def fit_baseline(cfg: RunConfig, data: dict[str, SplitArrays]):
    if cfg.model == "otsu_chip":

        def make(s):
            return lambda i: predict_threshold(data[s].vv_db[i], otsu_threshold(data[s].vv_db[i]))

        return {s: make(s) for s in EVAL_SPLITS}, {"threshold": "per chip"}
    if cfg.model == "vv_threshold_oracle":
        best = {s: oracle_threshold(data[s].vv_db, data[s].labels) for s in EVAL_SPLITS}
        preds = {s: (lambda i, s=s: predict_threshold(data[s].vv_db[i], best[s][0])) for s in EVAL_SPLITS}
        return preds, {
            "threshold_db_per_split": {s: t for s, (t, _) in best.items()},
            "warning": "thresholds chosen on each split's own labels: an upper bound, not a method",
        }
    t = fit_global_threshold(data["train"].vv_db, data["train"].labels)
    return {s: (lambda i, s=s: predict_threshold(data[s].vv_db[i], t)) for s in EVAL_SPLITS}, {
        "threshold_db": t
    }


def run(
    cfg: RunConfig, output_root: str | Path, keep_model: bool = False, data_dir: Path | None = None
) -> dict:
    started = time.time()
    set_seed(cfg.seed)
    data_dir = Path(data_dir or default_data_dir())
    out = Path(output_root) / cfg.run_id
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "config.yaml", "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg.to_dict(), fh, sort_keys=False)

    needed = ("train",) + EVAL_SPLITS
    data = {s: load_split(data_dir, s, cfg.channels, cfg.limit) for s in needed}
    print(f"[{cfg.run_id}] chips: " + ", ".join(f"{s} {len(data[s].chips)}" for s in needed), flush=True)

    if cfg.model == "unet":
        predictors, extra = train_unet(cfg, data, out, keep_model)
    else:
        predictors, extra = fit_baseline(cfg, data)

    results, all_rows, masks = {}, [], {}
    for s in EVAL_SPLITS:
        summary, rows, m = evaluate_split(data[s], predictors[s], s)
        results[s] = summary
        all_rows += rows
        if s != "valid":
            masks.update(m)
        print(
            f"[{cfg.run_id}] {s}: IoU {summary['overall']['iou']:.4f} F1 {summary['overall']['f1']:.4f}",
            flush=True,
        )
    pd.DataFrame(all_rows).to_csv(out / "per_chip.csv", index=False)
    if keep_model:
        np.savez_compressed(out / "preds.npz", **{k: np.packbits(v) for k, v in masks.items()})

    metrics = {
        "run_id": cfg.run_id,
        "model": cfg.model,
        "channels": cfg.channels,
        "seed": cfg.seed,
        "selection": "checkpoint with best overall water IoU on valid; test and bolivia scored once after",
        "splits": results,
        **extra,
        "environment": _environment(),
        "minutes": round((time.time() - started) / 60, 2),
    }
    with open(out / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    return metrics
