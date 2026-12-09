"""Training-free baselines: Otsu thresholding of VV backscatter.

Calm open water reflects radar away from the sensor, so it is dark in VV. Otsu's method picks
the threshold that best splits a histogram into two classes:

* ``otsu_chip``:   a fresh threshold per chip (what operational quick-look maps often do). It
  breaks down when a chip has little or no water, because the histogram is then not bimodal.
* ``otsu_global``: one threshold from the pooled VV histogram of the training split, applied
  everywhere.
* ``vv_threshold_oracle``: not a usable method. For each split it picks the single VV threshold
  that maximises IoU *on that split's own labels*. It is the ceiling for any one-number
  threshold rule, and shows how much a learned model must add.
"""

from __future__ import annotations

import numpy as np
from skimage.filters import threshold_otsu

from sarflood.data.features import DB_RANGE


def otsu_threshold(values: np.ndarray) -> float | None:
    v = values[np.isfinite(values)]
    if v.size == 0 or v.min() == v.max():
        return None
    return float(threshold_otsu(np.clip(v, *DB_RANGE), nbins=256))


def predict_threshold(vv_db: np.ndarray, threshold: float | None) -> np.ndarray:
    """Water where VV is darker than the threshold; nothing if no threshold exists."""
    if threshold is None:
        return np.zeros(vv_db.shape, dtype=bool)
    return np.nan_to_num(vv_db, nan=np.inf) < threshold


def fit_global_threshold(vv_list: list[np.ndarray], labels: np.ndarray) -> float:
    """Otsu threshold on the pooled VV of labelled training pixels."""
    pooled = np.concatenate([vv[lab >= 0] for vv, lab in zip(vv_list, labels, strict=True)])
    t = otsu_threshold(pooled)
    if t is None:
        raise ValueError("training VV has no spread; cannot fit a threshold")
    return t


def oracle_threshold(vv_list: list[np.ndarray], labels: np.ndarray, grid=None) -> tuple[float, float]:
    """(threshold, IoU) of the best single VV threshold for these labels. Uses the labels: a ceiling only."""
    grid = np.arange(-30.0, -5.0, 0.25) if grid is None else grid
    vv = np.concatenate([v[lab >= 0] for v, lab in zip(vv_list, labels, strict=True)])
    water = np.concatenate([lab[lab >= 0] == 1 for lab in labels])
    vv = np.nan_to_num(vv, nan=np.inf)
    best = (float(grid[0]), -1.0)
    for t in grid:
        pred = vv < t
        tp = np.count_nonzero(pred & water)
        union = np.count_nonzero(pred | water)
        iou = tp / union if union else 0.0
        if iou > best[1]:
            best = (float(t), float(iou))
    return best
