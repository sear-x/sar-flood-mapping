"""Score a predictor on a split, chip by chip."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from sarflood.data.dataset import SplitArrays
from sarflood.metrics import confusion, scores, summarise

# A predictor maps the index of a chip within the split to a boolean water mask.
Predictor = Callable[[int], np.ndarray]


def evaluate_split(arrays: SplitArrays, predict: Predictor, split: str) -> tuple[dict, list[dict], dict]:
    """Returns (summary, per-chip rows, predicted masks by chip id)."""
    rows, masks = [], {}
    for i, chip in enumerate(arrays.chips):
        pred = predict(i)
        label = arrays.labels[i]
        counts = confusion(pred, label)
        valid = label >= 0
        rows.append(
            {
                "split": split,
                "chip": chip,
                **counts,
                **{k: v for k, v in scores(counts).items() if k != "accuracy"},
                "water_fraction": float((label == 1).sum() / max(valid.sum(), 1)),
                "labelled_fraction": float(valid.mean()),
            }
        )
        masks[chip] = pred
    return summarise(rows), rows, masks
