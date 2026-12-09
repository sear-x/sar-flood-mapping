"""Water-segmentation scores that ignore unlabelled pixels.

Sen1Floods11 marks unlabelled pixels with -1. Those are excluded from every count here, both
for the loss (see ``sarflood.train``) and for the metrics, so neither rewards nor punishes
predictions where nobody drew a label.

Two summaries are reported per split:

* **overall**: scores from counts summed over every pixel in the split (the Sen1Floods11
  convention; big, water-rich chips weigh more)
* **per-chip mean**: scores computed per chip, then averaged. A chip's IoU is undefined when it
  has no labelled water and the model predicts none; such chips are left out of the mean and
  counted in ``n_chips_undefined``.
"""

from __future__ import annotations

import numpy as np

COUNT_KEYS = ("tp", "fp", "fn", "tn")


def confusion(pred: np.ndarray, label: np.ndarray) -> dict[str, int]:
    """Pixel counts for a binary water prediction against a label with -1 = no data."""
    valid = label >= 0
    p = pred.astype(bool) & valid
    t = (label == 1) & valid
    tp = int(np.count_nonzero(p & t))
    fp = int(np.count_nonzero(p & ~t & valid))
    fn = int(np.count_nonzero(~p & t))
    tn = int(np.count_nonzero(valid)) - tp - fp - fn
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def _ratio(num: float, den: float) -> float | None:
    return float(num / den) if den > 0 else None


def scores(c: dict[str, int]) -> dict[str, float | None]:
    tp, fp, fn, tn = (c[k] for k in COUNT_KEYS)
    return {
        "iou": _ratio(tp, tp + fp + fn),
        "f1": _ratio(2 * tp, 2 * tp + fp + fn),
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "accuracy": _ratio(tp + tn, tp + fp + fn + tn),
    }


def summarise(per_chip: list[dict]) -> dict:
    """Overall and per-chip-mean scores from rows holding tp/fp/fn/tn."""
    total = {k: sum(r[k] for r in per_chip) for k in COUNT_KEYS}
    overall = scores(total)
    rows = [scores(r) for r in per_chip]
    mean = {}
    for key in ("iou", "f1", "precision", "recall"):
        vals = [r[key] for r in rows if r[key] is not None]
        mean[key] = float(np.mean(vals)) if vals else None
    return {
        "overall": overall,
        "per_chip_mean": mean,
        "counts": total,
        "n_chips": len(per_chip),
        "n_chips_undefined": sum(r["iou"] is None for r in rows),
    }
