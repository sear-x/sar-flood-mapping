"""Figures for the report: failure cases and per-chip comparison against the Otsu baseline."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

from sarflood.baselines import otsu_threshold, predict_threshold  # noqa: E402
from sarflood.data.sen1floods11 import load_label, load_s1  # noqa: E402

# Error-map classes: 0 unlabelled, 1 true negative, 2 true positive, 3 false positive, 4 false negative.
ERROR_COLOURS = ListedColormap(["#bdbdbd", "#f7f7f7", "#2166ac", "#d6604d", "#f4a582"])
LABEL_COLOURS = ListedColormap(["#bdbdbd", "#f7f7f7", "#2166ac"])  # -1, 0, 1
NO_RADAR = "#e7c84a"  # VV panel: pixels with no radar data


def error_map(pred: np.ndarray, label: np.ndarray) -> np.ndarray:
    out = np.zeros(label.shape, dtype=np.uint8)
    valid = label >= 0
    t = label == 1
    out[valid & ~pred & ~t] = 1
    out[valid & pred & t] = 2
    out[valid & pred & ~t] = 3
    out[valid & ~pred & t] = 4
    return out


def load_preds(run_dir: Path, shape=(512, 512)) -> dict[str, np.ndarray]:
    packed = np.load(Path(run_dir) / "preds.npz")
    n = shape[0] * shape[1]
    return {k: np.unpackbits(packed[k])[:n].reshape(shape).astype(bool) for k in packed.files}


def failure_cases(
    run_dir: Path, data_dir: Path, out_path: Path, n: int = 6, min_water: float = 0.02
) -> list[str]:
    """Worst chips by U-Net IoU (among chips with real water), with the Otsu result beside them."""
    per_chip = pd.read_csv(Path(run_dir) / "per_chip.csv")
    preds = load_preds(run_dir)
    pool = per_chip[per_chip.split.isin(["test", "bolivia"]) & (per_chip.water_fraction >= min_water)]
    worst = pool.sort_values("iou").head(n)
    fig, axes = plt.subplots(len(worst), 4, figsize=(10, 2.5 * len(worst)), squeeze=False)
    for row, (_, r) in zip(axes, worst.iterrows(), strict=True):
        s1, label = load_s1(data_dir, r.chip), load_label(data_dir, r.chip)
        otsu = predict_threshold(s1[0], otsu_threshold(s1[0]))
        otsu_iou = _iou(otsu, label)
        grey = plt.get_cmap("gray").copy()
        grey.set_bad(NO_RADAR)
        row[0].imshow(np.clip(s1[0], -30, 0), cmap=grey)
        missing = float(np.isnan(s1[0]).mean())
        note = f", {missing:.0%} no radar" if missing > 0.005 else ""
        row[0].set_title(f"{r.chip} ({r.split})\nVV dB{note}", fontsize=8)
        row[1].imshow(label + 1, cmap=LABEL_COLOURS, vmin=0, vmax=2, interpolation="nearest")
        row[1].set_title(f"label: {r.water_fraction:.0%} water", fontsize=8)
        row[2].imshow(error_map(otsu, label), cmap=ERROR_COLOURS, vmin=0, vmax=4, interpolation="nearest")
        row[2].set_title(f"Otsu per chip, IoU {otsu_iou:.2f}", fontsize=8)
        row[3].imshow(
            error_map(preds[r.chip], label), cmap=ERROR_COLOURS, vmin=0, vmax=4, interpolation="nearest"
        )
        row[3].set_title(f"U-Net, IoU {r.iou:.2f}", fontsize=8)
        for ax in row:
            ax.set_xticks([])
            ax.set_yticks([])
    handles = [plt.Rectangle((0, 0), 1, 1, color=ERROR_COLOURS(i)) for i in range(5)]
    handles.append(plt.Rectangle((0, 0), 1, 1, color=NO_RADAR))
    fig.legend(
        handles,
        ["unlabelled", "correct dry", "correct water", "false water", "missed water", "no radar"],
        loc="lower center",
        ncol=6,
        fontsize=8,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=80)
    plt.close(fig)
    return list(worst.chip)


def _iou(pred: np.ndarray, label: np.ndarray) -> float:
    valid = label >= 0
    t = label == 1
    inter = np.count_nonzero(pred & t & valid)
    union = np.count_nonzero((pred | t) & valid)
    return inter / union if union else float("nan")


def per_chip_scatter(unet_csv: Path, otsu_csv: Path, out_path: Path) -> None:
    """Per-chip IoU of the U-Net against per-chip Otsu on test and Bolivia."""
    u = pd.read_csv(unet_csv)
    o = pd.read_csv(otsu_csv)
    m = u.merge(o, on=["split", "chip"], suffixes=("_unet", "_otsu"))
    m = m[m.split.isin(["test", "bolivia"])].dropna(subset=["iou_unet", "iou_otsu"])
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    for split, colour in (("test", "#2166ac"), ("bolivia", "#d6604d")):
        s = m[m.split == split]
        ax.scatter(s.iou_otsu, s.iou_unet, s=14, alpha=0.75, color=colour, label=f"{split} ({len(s)} chips)")
    ax.plot([0, 1], [0, 1], color="#888", lw=0.8, ls="--")
    ax.set_xlabel("Otsu per chip: IoU")
    ax.set_ylabel("U-Net: IoU")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("Per-chip water IoU (above the line = U-Net better)", fontsize=9)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
